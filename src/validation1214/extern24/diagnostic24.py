"""结果揭晓后的定位核查。只读已冻结掩膜，不使用人工区域改变任何预测。"""
from evaluate24 import *
from PIL import Image
import zipfile,io
from scipy.io import loadmat
from collections import defaultdict
post=H/'diagnostic';post.mkdir(exist_ok=True)
def coverage(mask,w,h):
    # 真值在原坐标上以面积方式投影至实际输入图对应的256网格。对RF原图先修正纵横比。
    scale=256/max(h,w);nw=max(1,round(w*scale));nh=max(1,round(h*scale))
    v=np.asarray(Image.fromarray(mask.astype(np.float32)).resize((nw,nh),Image.Resampling.BOX))
    a=np.zeros((256,256));i=(256-nh)//2;j=(256-nw)//2
    a[i:i+nh,j:j+nw]=v
    return a.reshape(64,4,64,4).mean((1,3))
def projections(obj):
    data=loadmat(str(H/'source/OASBUD.mat'),struct_as_record=True)['data'][0]
    m=[]
    with zipfile.ZipFile(H/'source/uclm.zip') as z:
        pref=next(w for w in z.namelist() if w.endswith('INFO.csv'))[:-8]
        for r in obj:
            n=r['image_id'];w,height=Image.open(I/'images'/n).size
            if r['group']=='missing':
                m.append(np.full((64,64),np.nan));continue
            if r['dataset']=='UCLM':
                src=Image.open(io.BytesIO(z.read(pref+'masks/'+n[2:])))
                assert src.size==(w,height)
                mask=np.asarray(src.convert('L'))>0
            else:
                entry=data[int(n[2:5])-1];mask=entry['roi'+r['view']]>0
            assert abs(mask.mean()-float(r['occupancy']))<1e-10
            m.append(coverage(mask,w,height))
    return np.stack(m)
def main():
    obj,z,th=locked()
    truth=projections(obj)
    stats=[];agg=[]
    for s in SEEDS:
        with np.load(D/f'raw_{s}.npz') as rf:
            for key in ['O','R','A3']:
                m=rf[key+'_M'].astype(float);q=rf[key+'_Q'].astype(float)
                assert m.shape==truth.shape==q.shape and np.all(m.sum((1,2))>0)
                dice=2*(truth*m).sum((1,2))/(truth+m).sum((1,2))
                hit=(q*truth).sum((1,2))/q.sum((1,2)).clip(min=1e-12)
                for i,r in enumerate(obj):
                    if r['group']=='missing': continue
                    stats.append(dict(image_id=r['image_id'],source=r['dataset'],cls=int(r['label']),group=r['group'],pure=r['pure'],seed=s,model=key,dice=dice[i],mass=hit[i],no_overlap=int(dice[i]==0),one_cell=int(m[i].sum()==1)))
    tab(post/'per_view_overlap.csv',stats)
    for src in ['UCLM','OASBUD']:
        for grp in ['all','low','mid','high','pure_low','other_low']:
            for lab in ['all',0,1]:
                for model in ['O','R','A3']:
                    sel=[r for r in stats if r['source']==src and r['model']==model and (lab=='all' or r['cls']==lab) and (r['group']==grp or grp=='all' or (r['group']=='low' and src=='UCLM' and ((grp=='pure_low' and r['pure']=='1') or (grp=='other_low' and r['pure']=='0'))))]
                    if not sel:continue
                    res=dict(source=src,group=grp,cls=lab,model=model,n=len(sel)//3,**{j:np.mean([v[j] for v in sel]) for j in ['dice','mass','no_overlap','one_cell']})
                    agg.append(res)
                    if model=='O' and (grp in ['low','high'] or lab=='all'):print(src,grp,lab,res['n'],*[round(res[k],4) for k in ('dice','mass','no_overlap','one_cell')])
    tab(post/'overlap.csv',agg)
if __name__=='__main__':main()
