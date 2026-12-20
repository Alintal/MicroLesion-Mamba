from pathlib import Path
import os, json, zipfile
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score
V=Path(os.getenv('CH5_VALIDATION','src/validation1214'))
W=Path(os.getenv('CH5_COMPARE','src/compare1218'))
G=W/'04_跨数据集验证与归因'
def rd(p):
    return pd.read_csv(p,encoding='utf-8-sig',float_precision='round_trip')
q1,q2=json.loads((V/'extern24/frozen/lock.json').read_text(encoding='utf-8-sig'))['cuts']
