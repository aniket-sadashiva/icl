"""Write a compact CSV of recorded IID milestone errors; no model execution."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
fields = ['experiment', 'step', 'context', 'mean', 'ci90_low', 'ci90_high', 'prompts', 'paper_approximate_error']
with (root / 'results/summary.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for experiment in ['linear_seed0', 'linear_input_default_seed0']:
        for step in [10000, 50000, 100000, 250000, 500000]:
            path = root / 'results' / experiment / 'evaluations' / f'step_{step}' / 'iid.json'
            report = json.loads(path.read_text())
            for row in report['rows']:
                if row['context'] in (0, 10, 20, 40):
                    writer.writerow({'experiment': experiment, 'step': step, 'context': row['context'],
                        **row['estimators']['transformer'],
                        'paper_approximate_error': {20: .02, 40: .0006}.get(row['context'], '')})
