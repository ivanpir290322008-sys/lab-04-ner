"""Apply predicted spans to synthetic JSONL records."""
import argparse
import json
from pathlib import Path

from core import mask

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('corpus', type=Path)
parser.add_argument('predictions', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
rows = {r['id']: r for r in map(json.loads, args.corpus.read_text(encoding='utf-8').splitlines())}
predictions = json.loads(args.predictions.read_text(encoding='utf-8'))['predictions']
masked = []
for prediction in predictions:
    row = rows[prediction['id']]
    masked.append(dict(id=row['id'], before=row['text'], after=mask(row['text'], prediction['entities'])))
args.output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in masked), encoding='utf-8')

