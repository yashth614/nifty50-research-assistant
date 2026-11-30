#!/bin/zsh
# Download and index, one company at a time, every company whose documents are not yet indexed with tables/OCR.
# Pauses between companies so NSE does not block the downloads; a company NSE refuses is skipped and can be retried
# later by running this script again. Keeps the Mac awake while it runs.
#
# Run from the project folder, in the conda env:   zsh scripts/09_index_remaining.sh
# Optional: PAUSE=120 zsh scripts/09_index_remaining.sh   (seconds between companies; default 60)
#           VISION=1  zsh scripts/09_index_remaining.sh   (also describe charts — costs API calls)

cd "${0:A:h}/.." || exit 1
PAUSE=${PAUSE:-60}
FLAG=""
[ "$VISION" = "1" ] && FLAG="--vision"

TODO=$(python - <<'EOF'
import json
from pathlib import Path
from src import universe
done = set()
p = Path("data/index/chunks.jsonl")
if p.exists():
    for line in p.open(encoding="utf-8"):
        c = json.loads(line)
        if c.get("kind") in ("table", "ocr", "visual"):
            done.add(c["symbol"])
print(" ".join(s for s in universe.symbols() if s not in done))
EOF
)
echo "Companies still to index with tables/OCR: ${TODO:-none}"
[ -z "$TODO" ] && exit 0

caffeinate -i -w $$ &          # keep the Mac awake until this script ends

for s in ${=TODO}; do
  echo "\n=== $s ==="
  if ! ls data/docs/$s/*.pdf >/dev/null 2>&1; then
    python scripts/05_download_documents.py $s
  fi
  if ls data/docs/$s/*.pdf >/dev/null 2>&1; then
    python scripts/06_build_index.py $FLAG $s && rm -f data/docs/$s/*.pdf
  else
    echo "  no PDFs for $s — NSE may be blocking downloads; run this script again later"
  fi
  sleep $PAUSE
done
echo "\nDone. Next: python scripts/08_prepare_deploy.py --upload ythakkar229/nifty50-research-data"
