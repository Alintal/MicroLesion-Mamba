"""由训练集的标注统计计算患者等权中位数，只输出计数与界值。"""
import argparse, csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

def median(rows):
    count = Counter(row['patient_id'] for row in rows)
    if not count or '' in count or len({r['image_id'] for r in rows})!=len(rows):
        raise ValueError('空数据、缺少患者 ID 或重复图像')
    if not all(0 <= float(r['occupancy']) <= 1 for r in rows):
        raise ValueError('occupancy 需为 0 到 1 的面积比例')
    weight = Fraction(0)
    for row in sorted(rows, key=lambda r:float(r['occupancy'])):
        weight += Fraction(1, len(count)*count[row['patient_id']])
        if weight >= Fraction(1, 2):
            return float(row['occupancy'])

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('manifest',type=Path)
    args=ap.parse_args()
    with args.manifest.open(encoding='utf-8-sig',newline='') as f:
        records=list(csv.DictReader(f))
    q=median(records)
    print('images',len(records),'patients',len({r['patient_id'] for r in records}))
    print('cutoff',repr(q),'included',sum(float(r['occupancy'])<=q for r in records))
