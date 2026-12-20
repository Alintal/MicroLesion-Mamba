"""独立来源公开数据准备。只向推理程序导出图像键和原始图像。病理标签、参考掩膜仅供事后分析。"""
from pathlib import Path
import csv,os,zipfile,hashlib,io,re,json
from PIL import Image
import numpy as np
from openpyxl import load_workbook
H=Path(__file__).parent.resolve()
inp=H/'incoming';images=inp/'images';images.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def tab(path,data):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
book=load_workbook(inp/'tcia.xlsx',read_only=True,data_only=True)
sheet=list(book.active.values);labels=[dict(zip(sheet[0],r)) for r in sheet[1:]]
assert len(labels)==len({r['CaseID'] for r in labels})==256
with zipfile.ZipFile(inp/'tcia.zip') as z:
    assert z.testzip() is None
    filenames={Path(k).name:k for k in z.namelist() if not k.endswith('/')}
    archive=[];clean=[];counts={}
    for row in labels:
        name=row['Image_filename'];category=row['Classification'].lower()
        assert category in ('benign','malignant','normal')
        if category=='normal':continue
        assert re.fullmatch(r'case\d+\.png',name)
        raw=z.read(filenames[name]);img=Image.open(io.BytesIO(raw))
        (images/name).write_bytes(raw)
        t=row['Mask_tumor_filename']
        assert t in filenames,t
        truth=Image.open(io.BytesIO(z.read(filenames[t])))
        assert img.size==truth.size
        m=np.asarray(truth.convert('L'))>0
        assert 0<m.mean()<1
        counts[(img.mode,truth.mode)]=counts.get((img.mode,truth.mode),0)+1
        clean.append(dict(image_id=name,file_sha256=sha(raw)))
        archive.append(dict(image_id=name,label=int(category=='malignant'),occupancy=float(m.mean()),mask_id=t,mask_sha256=sha(z.read(filenames[t]))))
    assert len(archive)==252
    tab(inp/'labels_offline.csv',archive);tab(inp/'candidates.csv',clean)
    print('cases',len(labels),len(clean),'color modes',counts)
