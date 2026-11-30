"""Hybrid retrieval over every company's filings: BM25 (exact words) + dense embeddings (meaning), fused with RRF.

Documents live in data/docs/<SYMBOL>/ — PDFs from NSE (scripts/05_download_documents.py), SEC HTML for US-listed
companies (05b) and anything you add. The folder gives the company; the file name gives type and period:
    data/docs/TCS/concall_Q2FY27.pdf   data/docs/INFY/annual_report_FY26_20F.htm   data/docs/ITC/results_Q1FY27.pdf
Every chunk carries symbol, type and period, which become search filters and citations.
"""
import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from config import INDEX_WORKERS, CHUNK_OVERLAP, CHUNK_WORDS, DOC_DIR, EMBED_MODEL, INDEX_DIR

DOC_TYPES = ["annual_report", "results", "press_release", "presentation", "concall", "press_conference", "other"]
NAME_RE = re.compile(r"^(annual_report|press_release|press_conference|presentation|concall|results)[_-]?((?:q[1-4])?fy\d{2})?")
SECTION_RE = re.compile(r"^(item\s+\d+[a-z]?\.?\s.{2,90}|part\s+[ivx]+\b.{0,60})$", re.IGNORECASE)  # 20-F headings
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # recommended for bge models
RRF_K = 60
DOC_EXTS = (".pdf", ".htm", ".html")

STOPWORDS = set("""a an the and or of to in on for with by at from as is are was were be been being this that these
those it its what which who whom why how did does do has have had will would can could should may might our their
there here about into over than then so such not no yes i we you they he she them us your my me""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def parse_name(stem: str) -> tuple[str, str | None]:
    m = NAME_RE.match(stem.lower())
    if not m:
        return "other", None
    return m.group(1), (m.group(2) or "").upper() or None


def load_manifest(folder: Path) -> dict:
    p = folder / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ---------------- HTML → text ----------------
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "head", "title", "ix:header", "noscript"}
    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section", "article"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip_depth = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag == "td":
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)


def html_to_lines(raw: str) -> list[str]:
    ex = _TextExtractor()
    ex.feed(raw)
    text = "".join(ex.parts).replace("\xa0", " ")
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t|]+\|", " |", re.sub(r"[ \t]+", " ", line)).strip(" |")
        if line:
            lines.append(line)
    return lines


def _windows(words: list[str]):
    step = CHUNK_WORDS - CHUNK_OVERLAP
    for start in range(0, len(words), step):
        piece = words[start:start + CHUNK_WORDS]
        if start > 0 and len(piece) < 30:
            break
        yield " ".join(piece)
        if start + CHUNK_WORDS >= len(words):
            break


def _chunk(path: Path, text: str, loc: str, section: str | None, url: str | None, kind: str = "text") -> dict:
    from src import universe

    symbol = path.parent.name.upper()
    doc_type, period = parse_name(path.stem)
    name = universe.get(symbol)["short"]
    header = f"{name} ({symbol}) | {doc_type} {period or ''} | {path.name} {loc}" + (f" | {section}" if section else "")
    return {"symbol": symbol, "file": path.name, "doc_type": doc_type, "period": period, "loc": loc,
            "section": section, "url": url, "kind": kind, "text": text, "index_text": f"{header}\n{text}"}


def pdf_chunks(path: Path, url: str | None = None, opts: dict | None = None):
    """Chunks page by page, so every chunk has an exact page number. Besides plain text (kind 'text'), with `opts`:
    tables=True  → each table on a number-heavy page as a Markdown table   (kind 'table',  loc 'p.12 table 1')
    ocr=True     → pages with no text layer are OCR'd (Tesseract, else the vision model)   (kind 'ocr', 'p.5 OCR')
    vision=Vision → charts/slides described by an image-capable LLM, for VISION_DOC_TYPES (kind 'visual', 'p.7 visual')
    """
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz  # older PyMuPDF
    from src import multimodal as mm

    opts = opts or {}
    vision = opts.get("vision")
    doc_type, _ = parse_name(path.stem)
    use_vision = vision is not None and mm.wants_vision(doc_type)
    stats = opts.setdefault("stats", {"table": 0, "ocr": 0, "visual": 0})
    described = 0
    with fitz.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            raw = page.get_text("text")
            words = raw.split()
            kind, loc = "text", f"p.{pno}"
            if len(words) < 30 and opts.get("ocr") and page.get_images(full=False):
                ocr = mm.ocr_tesseract(page)                       # a scanned page: picture of text
                if (not ocr or len(ocr.split()) < 30) and use_vision:
                    ocr = vision.transcribe(page)
                if ocr and len(ocr.split()) >= 30:
                    words, kind, loc = ocr.split(), "ocr", f"p.{pno} OCR"
                    stats["ocr"] += 1
            if len(words) >= 30:                                   # cover pages, blank pages, pure images skipped
                for text in _windows(words):
                    yield _chunk(path, text, loc, None, url, kind)
            if opts.get("tables") and kind == "text" and mm.looks_numeric(raw):
                for k, md in enumerate(mm.page_tables(page), start=1):
                    stats["table"] += 1
                    yield _chunk(path, md, f"p.{pno} table {k}", None, url, "table")
            if use_vision and described < mm.VISION_MAX_PAGES and mm.has_visuals(page):
                described += 1
                desc = vision.describe(page, doc_type)
                if desc:
                    stats["visual"] += 1
                    yield _chunk(path, desc, f"p.{pno} visual", None, url, "visual")


def html_chunks(path: Path, url: str | None = None):
    """HTML has no pages, so chunks are numbered 'part N' and tagged with the latest 20-F 'Item …' heading."""
    lines = html_to_lines(path.read_text(encoding="utf-8", errors="ignore"))
    section, buf, buf_section, part = None, [], None, 0
    for line in lines:
        if len(line) < 120 and SECTION_RE.match(line):
            section = line
            if len(buf) < CHUNK_WORDS // 4:   # heading near the start of this chunk → it names the chunk
                buf_section = line
        if not buf:
            buf_section = section
        buf.extend(line.split())
        while len(buf) >= CHUNK_WORDS:        # a long paragraph may fill several chunks — emit them all
            part += 1
            yield _chunk(path, " ".join(buf[:CHUNK_WORDS]), f"part {part}", buf_section, url)
            buf = buf[CHUNK_WORDS - CHUNK_OVERLAP:]
            buf_section = section
    if len(buf) > CHUNK_OVERLAP or (part == 0 and len(buf) >= 10):
        part += 1
        yield _chunk(path, " ".join(buf), f"part {part}", buf_section, url)


def _extract_one(args):
    """Worker process: chunks and stats for one document (no new vision calls; cached descriptions are reused)."""
    path, url, tables, ocr, use_cache = args
    from src.multimodal import Vision

    opts = {"tables": tables, "ocr": ocr, "vision": Vision(enabled=False) if use_cache else None,
            "stats": {"table": 0, "ocr": 0, "visual": 0}}
    try:
        new = list(pdf_chunks(path, url, opts) if path.suffix.lower() == ".pdf" else html_chunks(path, url))
    except Exception as ex:
        return path, ex, opts["stats"]
    return path, new, opts["stats"]


def _parallel_extract(files, urls, tables, ocr, use_cache, workers) -> dict:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    out = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_extract_one, (p, urls[p], tables, ocr, use_cache)) for p in files]
        for done, fut in enumerate(as_completed(futs), 1):
            path, new, st = fut.result()
            out[path] = (new, st)
            print(f"  extracted {done}/{len(files)}: {path.parent.name}/{path.name}" + " " * 20, end="\r", flush=True)
    print()
    return out


def build_index(doc_dir: Path = DOC_DIR, embed: bool = True, tables: bool = True, ocr: bool = True,
                vision: bool = False, symbols: list[str] | None = None, force: bool = False) -> int:
    """Chunk every document and embed the chunks. tables/ocr/vision: see pdf_chunks (vision costs API calls)."""
    from src.multimodal import CACHE_PATH, Vision

    files = sorted(p for p in doc_dir.glob("*/*") if p.suffix.lower() in DOC_EXTS)
    if symbols:
        files = [p for p in files if p.parent.name.upper() in {s.upper() for s in symbols}]
    if not files:
        raise FileNotFoundError(f"No documents in {doc_dir}/<SYMBOL>/ — run scripts/05_download_documents.py first")
    jsonl_now = INDEX_DIR / "chunks.jsonl"
    if not symbols and not force and jsonl_now.exists():
        # Safety: a full rebuild replaces the whole index. Refuse if that would silently drop companies whose PDFs
        # are no longer in data/docs (e.g. deleted to save space, or a download that NSE blocked).
        indexed = {json.loads(line).get("symbol") for line in jsonl_now.open(encoding="utf-8")}
        with_docs = {p.parent.name.upper() for p in files}
        lost = sorted(indexed - with_docs)
        if lost:
            raise SystemExit(
                f"Stopped: a full rebuild would remove {len(lost)} companies that have no PDFs in data/docs "
                f"({', '.join(lost[:8])}{' …' if len(lost) > 8 else ''}).\n"
                f"Rebuild only the companies you have, e.g.: python scripts/06_build_index.py "
                f"{' '.join(sorted(with_docs)[:3])} …\nor add --force to rebuild with only these {len(with_docs)}.")
    # Without --vision, chart descriptions already in the cache are still reused (free); no new API calls are made.
    v = Vision(enabled=vision) if (vision or CACHE_PATH.exists()) else None
    if vision and not v.enabled:
        print("  ! --vision needs VISION_API_KEY (or LLM_API_KEY) in .env; only cached descriptions will be used")
    opts = {"tables": tables, "ocr": ocr, "vision": v, "stats": {"table": 0, "ocr": 0, "visual": 0}}
    chunks, per_symbol, manifests = [], {}, {}
    urls = {}
    for p in files:
        manifest = manifests.setdefault(p.parent.name.upper(), load_manifest(p.parent))
        urls[p] = manifest.get(p.name)
    workers = INDEX_WORKERS or max(1, (os.cpu_count() or 2) - 1)
    if not vision and workers > 1 and len(files) > 1:
        # No new vision calls → documents are independent: process them on several CPU cores at once.
        # (Cached chart descriptions are still read inside each worker; nothing is written to the cache.)
        print(f"  using {workers} CPU workers")
        results = _parallel_extract(files, urls, tables, ocr, CACHE_PATH.exists(), workers)
    else:
        results = None
    for n, p in enumerate(files, 1):
        sym = p.parent.name.upper()
        print(f"  [{n}/{len(files)}] {sym}/{p.name}", end="\r", flush=True)
        try:
            if results is not None:
                new, st = results[p]
                if isinstance(new, Exception):
                    raise new
                for k in opts["stats"]:
                    opts["stats"][k] += st.get(k, 0)
            else:
                new = list(pdf_chunks(p, urls[p], opts) if p.suffix.lower() == ".pdf" else html_chunks(p, urls[p]))
        except Exception as ex:                   # a damaged PDF shouldn't stop the whole index
            print(f"  ✗ {sym}/{p.name}: {ex}")
            continue
        chunks.extend(new)
        per_symbol[sym] = per_symbol.get(sym, 0) + len(new)
    print(" " * 80, end="\r")
    for sym, n in sorted(per_symbol.items()):
        print(f"  {sym}: {n} chunks")
    st = opts["stats"]
    print(f"  extra chunks: {st['table']} tables, {st['ocr']} OCR pages, {st['visual']} chart/slide descriptions"
          + (f" — {v.summary()}" if v and (v.calls or v.cached or v.errors) else ""))
    emb_path, jsonl = INDEX_DIR / "embeddings.npy", INDEX_DIR / "chunks.jsonl"
    keep, keep_emb = [], None
    if symbols and jsonl.exists():
        # Only some companies were rebuilt: keep every other company's chunks (and their vectors) unchanged.
        wanted = {s.upper() for s in symbols}
        old = [json.loads(line) for line in jsonl.open(encoding="utf-8")]
        rows = [i for i, c in enumerate(old) if c.get("symbol") not in wanted]
        keep = [old[i] for i in rows]
        if embed and emb_path.exists():
            old_emb = np.load(emb_path, mmap_mode="r")
            if old_emb.shape[0] == len(old):
                keep_emb = np.asarray(old_emb[rows])
        print(f"  kept {len(keep):,} chunks of other companies; rebuilt {len(chunks):,} for {', '.join(sorted(wanted))}")
    new_chunks = chunks
    chunks = keep + new_chunks
    for i, c in enumerate(chunks):
        c["id"] = i
    if embed:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBED_MODEL)
        todo = new_chunks if keep_emb is not None else chunks
        emb = model.encode([c["index_text"] for c in todo], batch_size=64,
                           normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
        if keep_emb is not None:
            emb = np.vstack([keep_emb.astype(np.float32), emb]) if len(keep_emb) else emb
        np.save(emb_path, emb)
    elif emb_path.exists():
        emb_path.unlink()
    with jsonl.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    db = INDEX_DIR / "chunks.db"
    if db.exists():                      # a stale SQLite copy would shadow the new index; 08_prepare_deploy remakes it
        db.unlink()
    return len(chunks)


CHUNK_FIELDS = ("symbol", "file", "doc_type", "period", "loc", "section", "url", "page", "kind", "text",
                "index_text")


def export_sqlite(jsonl_path: Path | None = None, db_path: Path | None = None) -> int:
    """Copy chunks.jsonl into chunks.db (row id = line number = row in embeddings.npy). The app then keeps only the
    small metadata columns in memory and reads passage text from disk — about 50 MB of RAM instead of ~1 GB."""
    import sqlite3

    jsonl_path, db_path = jsonl_path or INDEX_DIR / "chunks.jsonl", db_path or INDEX_DIR / "chunks.db"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.execute(f"create table chunks (id integer primary key, {', '.join(f + ' text' for f in CHUNK_FIELDS)})")
    n = 0
    with jsonl_path.open(encoding="utf-8") as f:
        batch = []
        for i, line in enumerate(f):
            c = json.loads(line)
            batch.append((i, *[None if c.get(k) is None else str(c.get(k)) for k in CHUNK_FIELDS]))
            if len(batch) == 5000:
                con.executemany(f"insert into chunks values ({','.join('?' * (len(CHUNK_FIELDS) + 1))})", batch)
                n += len(batch)
                batch = []
        if batch:
            con.executemany(f"insert into chunks values ({','.join('?' * (len(CHUNK_FIELDS) + 1))})", batch)
            n += len(batch)
    con.execute("create index idx_symbol on chunks(symbol)")
    con.commit()
    con.close()
    return n


class DocIndex:
    """Chunks for all companies; a BM25 index is built per company the first time that company is searched.

    Two storage formats: data/index/chunks.db (SQLite, used when deployed: only symbol/type/period stay in memory and
    passage text is read on demand) or data/index/chunks.jsonl (everything in memory; what 06_build_index.py writes).
    """

    def __init__(self):
        import sqlite3

        db, path = INDEX_DIR / "chunks.db", INDEX_DIR / "chunks.jsonl"
        if db.exists():
            self.con = sqlite3.connect(db, check_same_thread=False)
            rows = self.con.execute("select id, symbol, doc_type, period from chunks order by id").fetchall()
            self.chunks = None
        elif path.exists():
            self.con = None
            with path.open(encoding="utf-8") as f:
                self.chunks = [json.loads(line) for line in f]
            rows = [(i, c.get("symbol"), c.get("doc_type"), c.get("period")) for i, c in enumerate(self.chunks)]
        else:
            raise FileNotFoundError("No document index — run scripts/06_build_index.py")
        self.n = len(rows)
        self.doc_type = np.array([r[2] or "" for r in rows], dtype=object)
        self.period = np.array([(r[3] or "") for r in rows], dtype=object)
        self.by_symbol: dict[str, np.ndarray] = {}
        for r in rows:
            self.by_symbol.setdefault(r[1] or "", []).append(r[0])
        self.by_symbol = {k: np.array(v) for k, v in self.by_symbol.items()}
        emb_path = INDEX_DIR / "embeddings.npy"
        self.emb = np.load(emb_path, mmap_mode="r") if emb_path.exists() else None
        self._bm25: dict[str, tuple] = {}
        self._model = None

    def _rows(self, ids, fields) -> list[dict]:
        """Fields of the given chunk ids, in the same order as ids."""
        ids = [int(i) for i in ids]
        if self.chunks is not None:
            return [{f: self.chunks[i].get(f) for f in fields} for i in ids]
        got = {}
        for start in range(0, len(ids), 900):                      # SQLite caps the number of ? per query
            part = ids[start:start + 900]
            q = f"select id, {', '.join(fields)} from chunks where id in ({','.join('?' * len(part))})"
            for row in self.con.execute(q, part):
                got[row[0]] = dict(zip(fields, row[1:]))
        return [got[i] for i in ids]

    def symbols(self) -> list[str]:
        return sorted(self.by_symbol)

    def _bm25_for(self, key: str, ids: np.ndarray):
        if key not in self._bm25:
            # BM25+ rather than classic BM25 (Okapi): Okapi's IDF, ln((N − n + 0.5)/(n + 0.5)), turns negative when a
            # word is in more than half of the chunks — common for a company with only a few documents — which
            # pushes the passages that DO contain the word to the bottom. BM25+ uses ln((N + 1)/n) > 0 and adds a
            # small floor δ per matched term, so matching a query word always helps.
            from rank_bm25 import BM25Plus

            texts = [r["index_text"] for r in self._rows(ids, ("index_text",))]
            self._bm25[key] = (BM25Plus([tokenize(t) for t in texts]), ids)
        return self._bm25[key]

    def _encode(self, query: str) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(EMBED_MODEL)
        return self._model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]

    def search(self, query: str, symbol: str | None = None, k: int = 6, doc_type: str | None = None,
               period: str | None = None) -> list[dict]:
        if symbol:
            base = self.by_symbol.get(symbol.upper())
            if base is None:
                return []
            key = symbol.upper()
        else:
            base, key = np.arange(self.n), "*"
        bm25, ids = self._bm25_for(key, base)
        mask = np.ones(len(ids), dtype=bool)
        if doc_type and doc_type in DOC_TYPES:
            mask &= self.doc_type[ids] == doc_type
        if period:
            mask &= self.period[ids] == period.upper()
        if not mask.any():           # filter matched nothing (e.g. that quarter isn't downloaded) → search all of them
            mask[:] = True
        pos = np.where(mask)[0]
        scores = bm25.get_scores(tokenize(query))
        rankings = [ids[pos[np.argsort(-scores[pos])[:50]]]]
        if self.emb is not None:
            try:
                cand = ids[pos]
                dense = np.asarray(self.emb[cand]) @ self._encode(query)
                rankings.append(cand[np.argsort(-dense)[:50]])
            except Exception as ex:  # model download failed etc. → BM25 only
                print(f"dense search unavailable: {ex}")
        fused: dict[int, float] = {}
        for ranking in rankings:     # Reciprocal Rank Fusion: score(d) = Σ 1 / (k + rank)
            for rank, i in enumerate(ranking, start=1):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        keys = ("symbol", "file", "doc_type", "period", "loc", "section", "url", "text", "page")
        out = []
        for i, hit in zip(top, self._rows(top, keys)):
            page = hit.pop("page")
            if not hit["loc"]:
                hit["loc"] = f"p.{page}" if page else "part ?"
            out.append({**hit, "score": round(fused[i], 4)})
        return out
