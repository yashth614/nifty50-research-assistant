"""A small NSE website client. NSE's JSON endpoints need the cookies its home page sets, so we visit it first,
send browser-like headers, slow down between calls and retry once with fresh cookies if a call fails."""
import time

NSE = "https://www.nseindia.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": f"{NSE}/companies-listing/corporate-filings-announcements",
}


class NSEClient:
    def __init__(self, pause: float = 1.2):
        import requests

        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self.pause = pause
        self._warm()

    def _warm(self):
        for url in (NSE, f"{NSE}/companies-listing/corporate-filings-announcements"):
            try:
                self.s.get(url, timeout=20)
            except Exception:
                pass

    def json(self, path: str, params: dict | None = None):
        url = path if path.startswith("http") else f"{NSE}{path}"
        for attempt in range(2):
            try:
                r = self.s.get(url, params=params, timeout=30)
                time.sleep(self.pause)
                if r.ok and r.text.strip()[:1] in "[{":
                    return r.json()
            except Exception:
                pass
            self._warm()                          # cookies expired or blocked → refresh once
        return None

    def download(self, url: str) -> bytes | None:
        for attempt in range(2):
            try:
                r = self.s.get(url, timeout=120)
                time.sleep(self.pause)
                if r.ok and len(r.content) > 1000:
                    return r.content
            except Exception:
                pass
            self._warm()
        return None
