"""Recompute the submitted scores from the exported image rows, without loading the models."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
out = root/'local'
results = json.loads((out/'results.json').read_text())
lr = json.loads((out/'regression.json').read_text())
thresholds = json.loads((out/'locked_thresholds.json').read_text())


def read(name):
    with (out/name).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def rankings(rows):
    # Half credit for a tie. AP is the precision weighted by recall increments at distinct scores.
    pos = [v for label,v in rows if label]
    neg = [v for label,v in rows if not label]
    auc = sum((p>n)+.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))
    counts=defaultdict(list)
    for label,v in rows:
        counts[v].append(label)
    n = tp = 0
    ap = 0.
    for score in sorted(counts,reverse=True):
        group=counts[score]
        tp+=sum(group)
        n+=len(group)
        ap+=sum(group)*tp/n/len(pos)
    return auc,ap


for split,expected in [('val',191),('test',381),('external',645)]:
    cases=read(f'{split}_measurements.csv')
    assert len(cases)==expected
    branches={}
    for tag in ('plain','U-A','U-B','U-C'):
        rows=read(f'{split}_{tag}_images.csv')
        branches[tag]=rows
        assert [r['image_id'] for r in rows]==[r['image_id'] for r in cases]
        grouped=defaultdict(list)
        for r in rows:
            key=r['image_id'] if split=='external' else r['patient_id']
            grouped[key].append((int(r['label']),float(r['probability'])))
        evaluation=[]
        for group in grouped.values():
            assert len({y for y,_ in group})==1
            evaluation.append((group[0][0],sum(p for _,p in group)/len(group)))
        assert len(evaluation)=={'val':107,'test':213,'external':645}[split]
        auc,ap=rankings(evaluation)
        s=results[split][tag]
        assert abs(auc-s['auroc'])<1e-9 and abs(ap-s['ap'])<1e-9
        for label,pred,k in [(1,True,'tp'),(0,False,'tn'),(0,True,'fp'),(1,False,'fn')]:
            assert sum(y==label and (p>=thresholds[tag])==pred for y,p in evaluation)==s[k]
    for row,a,b in zip(cases,branches['U-A'],branches['U-B']):
        logit=lr['intercept']+sum((float(row[key])-u)/v*c for key,u,v,c in
                                 zip(lr['names'],lr['mean'],lr['scale'],lr['coef']))
        assert math.isclose(logit,float(row['local_logit']),abs_tol=1e-8)
        assert abs(float(a['logit'])+.5*logit-float(b['logit']))<1e-8
    print(split,expected,'images, all four metrics sets and the 14-term decomposition verified')
for name,sha in [('plain/best.pth',results['plain_sha256']),('gated/best.pth',results['encoder_sha256']),('local/decoder.pth',results['decoder_sha256'])]:
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
print('Checkpoint fingerprints verified.')
