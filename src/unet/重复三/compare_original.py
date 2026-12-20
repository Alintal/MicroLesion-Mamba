"""Pair the three new configurations with archived seed27 predictions on identical patients."""
from pathlib import Path
import sys
import math
import numpy as np

job = Path(__file__).resolve().parent
root = job.parent
sys.path.insert(0,str(root/'ch4-evidence.Yyjx3H55/morph'))
from utils.io import read_csv, write_csv, write_json, sha256_file
from utils.metrics import aggregate_patients, metrics_from_rows, paired_bootstrap_difference

original_file = root/'fusion-weight-20261126-v2/seed27/test_logits.csv'
original = read_csv(original_file)
result = {}
for tag, local in [('U-A',None),('U-B','z_L_14'),('U-C','z_L_CNN')]:
    new_images = read_csv(job/'local'/f'test_{tag}_images.csv')
    index = lambda rows: {(r['image_id'],r['patient_id'],int(r['label'])) for r in rows}
    assert len(original)==len(new_images)==len(index(original))==381 and index(original)==index(new_images)
    scores = []
    for row in original:
        z=float(row['z_A'])+(.5*float(row[local]) if local else 0.)
        scores.append(dict(patient_id=row['patient_id'],label=int(row['label']),probability=1/(1+math.exp(-z))))
    source_pt = aggregate_patients(scores)
    new_pt = read_csv(job/'local'/f'test_{tag}_patients.csv')
    a, u = [metrics_from_rows(rows) for rows in (source_pt,new_pt)]
    result[tag] = dict(archive_auroc=a['auroc'], unet_auroc=u['auroc'], archive_ap=a['ap'],unet_ap=u['ap'],
                       delta_ap=u['ap']-a['ap'], paired_unet_minus_archive=paired_bootstrap_difference(source_pt,new_pt))
write_json(job/'local'/'cross_architecture.json',dict(source_sha256=sha256_file(original_file),comparisons=result))
