"""Verify the compact study07 archive; does not replace GPU audit or training."""
import hashlib,json
from pathlib import Path
stage=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=read(stage/'manifest.json')
for row in manifest['files']:assert sha(stage/row['path'])==row['sha256'],row['path']
protocol=read(stage/'results/protocol.json')
assert sha(stage/'run.py')==protocol['code_sha256']
assert sha(stage/'README.md')==protocol['registration_sha256']
points=0
for phase,expected in [('pilot',90),('confirm',126)]:
    summary=read(stage/f'results/{phase}_summary.json');assert len(summary['rows'])==expected
    for row in summary['rows']:
        train,val=row['train_ids'],row['validation_ids']
        assert len(train)+len(val)==row['budget'] and len(val)==row['budget']//5
        assert len(set(train+val))==row['budget']
        assert 0<=row['accuracy']<=1
    for name,mean in summary['means'].items():
        values=[r['accuracy'] for r in summary['rows'] if r['candidate']==name]
        assert abs(sum(values)/len(values)-mean)<1e-12
    assert not summary['test_evaluated'];points+=expected
audit=read(stage/'results/audit.json');assert audit['passed'] and audit['validation_points_recomputed']==points
assert read(stage/'results/confirm_summary.json')['winner']==read(stage/'results/pilot_summary.json')['winner']
print(json.dumps(dict(passed=True,hashed_files=len(manifest['files']),validation_records=points,scope='Archive hashes, protocol and fixed-label record consistency; saved GPU predictions/checkpoints remain in local artifacts.')))
