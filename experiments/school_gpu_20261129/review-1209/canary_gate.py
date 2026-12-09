"""Hold the full run when the canary receiver skips its thinking too often (cue v1 skipped it 7/7)."""
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = [json.load(gzip.open(p, 'rt')) for p in (ROOT/'results').glob('*.json.gz')]
sent = [r for r in rows if r['delivered']]
zero = [r for r in sent
        if 'receiver:zero_additional_thought' in ((r.get('receiver_raw') or {}).get('observations') or [])]
print(json.dumps(dict(rows=len(rows), delivered=len(sent), zero_thought=len(zero),
                      zero_cells=[[r['provider'], r['method'], r['level']] for r in zero])))
sys.exit(1 if len(rows) != 14 or len(zero) > 3 else 0)
