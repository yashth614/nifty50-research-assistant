"""Step 4 — recent news for every company from RSS (no API key). Run daily to build a history.

Run:  python scripts/04_fetch_news.py            (all companies, ~2 min)
      python scripts/04_fetch_news.py INFY TCS   (only these)

Each company gets a Google News search on its name; the general market feeds (ET, Moneycontrol, Mint) are
matched against every company's aliases. Table news(symbol, published, title, summary, link, source).
"""
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import universe  # noqa: E402
from src.db import read_sql, table_exists, write_df  # noqa: E402

GENERAL_FEEDS = {
    "Economic Times – Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "Economic Times – Stocks": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "Moneycontrol – Latest": "https://www.moneycontrol.com/rss/latestnews.xml",
    "Mint – Markets": "https://www.livemint.com/rss/markets",
}


def strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip()


def alias_regex(aliases: list[str]) -> re.Pattern:
    return re.compile("|".join(rf"(?<![A-Za-z]){re.escape(a)}(?![A-Za-z])" for a in aliases if len(a) >= 2))


def entries(url: str):
    import feedparser

    for e in feedparser.parse(url).entries:
        yield {"published": e.get("published") or e.get("updated") or "", "title": strip_html(e.get("title", "")),
               "summary": strip_html(e.get("summary", ""))[:600], "link": e.get("link", "")}


def main():
    comp = universe.companies()
    if comp.empty:
        sys.exit("Run scripts/00_universe.py first.")
    wanted = [a.upper() for a in sys.argv[1:]]
    if wanted:
        comp = comp[comp["symbol"].isin(wanted)]
    rx = {r.symbol: alias_regex(universe.get(r.symbol)["aliases"]) for r in comp.itertuples()}
    rows = []
    general = []
    for name, url in GENERAL_FEEDS.items():
        try:
            general += [dict(e, source=name) for e in entries(url)]
        except Exception as ex:
            print(f"{name}: failed ({ex})")
    for i, r in enumerate(comp.itertuples(), 1):
        al = universe.get(r.symbol)["aliases"]
        q = " OR ".join(f'"{a}"' for a in al[:3]) + " share OR stock OR results"
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
        n = 0
        try:
            for e in entries(url):
                if rx[r.symbol].search(f"{e['title']} {e['summary']}"):
                    rows.append(dict(e, symbol=r.symbol, source="Google News"))
                    n += 1
        except Exception as ex:
            print(f"  {r.symbol}: Google News failed ({ex})")
        m = 0
        for e in general:
            if rx[r.symbol].search(f"{e['title']} {e['summary']}"):
                rows.append(dict(e, symbol=r.symbol))
                m += 1
        print(f"[{i}/{len(comp)}] {r.symbol}: {n} Google News + {m} market-feed items")
        time.sleep(0.5)
    new = pd.DataFrame(rows, columns=["symbol", "published", "title", "summary", "link", "source"])
    new["published"] = pd.to_datetime(new["published"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d %H:%M")
    old = read_sql("select * from news") if table_exists("news") else new.iloc[0:0]
    news = pd.concat([old, new], ignore_index=True)
    news = news.drop_duplicates(["symbol", "link"]).drop_duplicates(["symbol", "title"]).sort_values("published", ascending=False)
    write_df(news, "news")
    print(f"\nnews: {len(news):,} items for {news['symbol'].nunique()} companies ({len(new)} fetched this run)")


if __name__ == "__main__":
    main()
