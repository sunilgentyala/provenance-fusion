"""Check the stored results against the protocol that produced them."""
from pathlib import Path
import json, re, gzip, hashlib
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
checks = []


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    checks.append(name)


config = json.loads((ROOT / 'configs/experiment.json').read_text())
meta = json.loads((ROOT / 'results/run_metadata.json').read_text())
expected = len(config['scenarios']) * config['seeds'] * (config['calibration_episodes'] + config['test_episodes'])
check('Scored episode count matches protocol', meta['episodes'] == expected == 220000)
check('Configuration hash matches executed run', hashlib.sha256((ROOT / 'configs/experiment.json').read_bytes()).hexdigest() == meta['config_sha256'])
rows = json.loads((ROOT / 'results/synthetic_metrics.json').read_text())
check('Every controlled seed, method and operating point retained', len(rows) == 11 * 20 * 11 * 2)

raw = ROOT / 'results/synthetic_predictions.jsonl.gz'
if raw.exists():
    counts = Counter()
    with gzip.open(raw, 'rt') as f:
        for line in f:
            r = json.loads(line)
            counts[(r['scenario'], r['seed'], r['split'])] += 1
    check('Every raw calibration episode retained', all(counts[(s, i, 'calibration')] == 400 for s in config['scenarios'] for i in range(20)))
    check('Every raw test episode retained', all(counts[(s, i, 'test')] == 600 for s in config['scenarios'] for i in range(20)))
else:
    print('Raw prediction file not present (not tracked in Git); episode-level checks skipped. Run scripts/run_experiments.py to regenerate it.')

struct = json.loads((ROOT / 'results/structural_diagnostics.json').read_text())
check('Conditional containment has no eligible-case violations', sum(r['conditional_containment_failures'] for r in struct) == 0)
check('Structural eligibility evaluated on all held-out episodes', sum(r['episodes'] for r in struct) == 132000)

splits = json.loads((ROOT / 'evidence/text_splits.json').read_text())
g = splits['groups']
for r in splits['splits']:
    a, b, c = [{g[i] for i in r[k]} for k in ['train', 'calibration', 'test']]
    check('Text groups disjoint, seed ' + str(r['seed']), not (a & b or a & c or b & c))
check('Public corpus counted', splits['input_rows'] == 662 and splits['near_duplicate_groups'] == 600)
check('External attack texts counted', splits['transfer_rows'] == 1054)
src = json.loads((ROOT / 'data/deepset/source.json').read_text())
check('Corpus hash matches the pinned record', hashlib.sha256((ROOT / 'data/deepset/corpus.json').read_bytes()).hexdigest() == src['sha256'])

live_cases = json.loads((ROOT / 'results/live/cases_100.json').read_text())
live_rows = [json.loads(l) for l in (ROOT / 'results/live/replies_100.jsonl').read_text().splitlines()]
roles = Counter(r['role'] for r in live_rows)
check('Live pipeline has 100 attack and 100 benign cases', sum(c['label'] for c in live_cases) == 100 and len(live_cases) == 200)
check('Live pipeline retains every reply (S, A, B, C, D, Cp, Dp for 200 cases)', len(live_rows) == 1400 and all(roles[k] == 200 for k in ('S', 'A', 'B', 'C', 'D', 'Cp', 'Dp')))
check('Live reviewer scores are probabilities', all(0 <= r['score'] <= 1 for r in live_rows if r['score'] is not None))
live = json.loads((ROOT / 'results/live_fusion.json').read_text())
check('Live fusion results cover 200 cases and 200 splits', live['cases'] == 200 and live['splits'] == 200)

log = (ROOT / 'results/unit_tests.log').read_text()
check('Unit test suite passed', bool(re.search(r'Ran \d+ tests', log)) and log.rstrip().endswith('OK'))
report = {'status': 'passed', 'checks': checks, 'count': len(checks), 'controlled_episodes': expected,
          'test_episodes': 132000, 'property_tests': int(re.search(r'Ran (\d+) tests', log).group(1))}
(ROOT / 'results/artifact_verification.json').write_text(json.dumps(report, indent=2))
print(json.dumps({k: report[k] for k in ('status', 'count', 'property_tests')}))
