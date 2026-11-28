"""Hybrid retrieval over every company's filings: BM25 (exact words) + dense embeddings (meaning), fused with RRF.

Documents live in data/docs/<SYMBOL>/ — PDFs from NSE (scripts/05_download_documents.py), SEC HTML for US-listed
companies (05b) and anything you add. The folder gives the company; the file name gives type and period:
    data/docs/TCS/concall_Q2FY27.pdf   data/docs/INFY/annual_report_FY26_20F.htm   data/docs/ITC/results_Q1FY27.pdf
Every chunk carries symbol, type and period, which become search filters and citations.
"""
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from config import CHUNK_OVERLAP, CHUNK_WORDS, DOC_DIR, EMBED_MODEL, INDEX_DIR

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


def _chunk(path: Path, text: str, loc: str, section: str | None, url: str | None) -> dict:
    from src import universe

    symbol = path.parent.name.upper()
    doc_type, period = parse_name(path.stem)
    name = universe.get(symbol)["short"]
    header = f"{name} ({symbol}) | {doc_type} {period or ''} | {path.name} {loc}" + (f" | {section}" if section else "")
    return {"symbol": symbol, "file": path.name, "doc_type": doc_type, "period": period, "loc": loc,
            "section": section, "url": url, "text": text, "index_text": f"{header}\n{text}"}


def pdf_chunks(path: Path, url: str | None = None):
    """~CHUNK_WORDS-word chunks page by page, so every chunk has an exact page number."""
    import fitz  # PyMuPDF

    with fitz.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            words = page.get_text("text").split()
            if len(words) < 30:            # cover pages, blank pages, pure images
                continue
            for text in _windows(words):
                yield _chunk(path, text, f"p.{pno}", None, url)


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


def build_index(doc_dir: Path = DOC_DIR, embed: bool = True) -> int:
    files = sorted(p for p in doc_dir.glob("*/*") if p.suffix.lower() in DOC_EXTS)
    if not files:
        raise FileNotFoundError(f"No documents in {doc_dir}/<SYMBOL>/ — run scripts/05_download_documents.py first")
    chunks, per_symbol, manifests = [], {}, {}
    for p in files:
        sym = p.parent.name.upper()
        manifest = manifests.setdefault(sym, load_manifest(p.parent))
        maker = pdf_chunks if p.suffix.lower() == ".pdf" else html_chunks
        try:
            new = list(maker(p, manifest.get(p.name)))
        except Exception as ex:                   # a damaged PDF shouldn't stop the whole index
            print(f"  ✗ {sym}/{p.name}: {ex}")
            continue
        chunks.extend(new)
        per_symbol[sym] = per_symbol.get(sym, 0) + len(new)
    for sym, n in sorted(per_symbol.items()):
        print(f"  {sym}: {n} chunks")
    for i, c in enumerate(chunks):
        c["id"] = i
    with (INDEX_DIR / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    emb_path = INDEX_DIR / "embeddings.npy"
    if embed:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBED_MODEL)
        emb = model.encode([c["index_text"] for c in chunks], batch_size=64,
                           normalize_embeddings=True, show_progress_bar=True)
        np.save(emb_path, emb.astype(np.float32))
    elif emb_path.exists():
        emb_path.unlink()
    return len(chunks)


CHUNK_FIELDS = ("symbol", "file", "doc_type", "period", "loc", "section", "url", "page", "text", "index_text")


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
