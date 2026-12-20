"""复核已有三队列最低组。只读旧预测。人工轮廓仅用于评分定位敏感性诊断。"""
from run24 import *
from diagnostic24 import coverage,clusters,matrix,post,io,Image,zipfile
from sklearn.metrics import average_precision_score
import hashlib
R18=Path(os.environ.get('STUDY18',H.parent/'18_冻结融合外部独立复核'))
raw=Path(os.environ.get('T16DATA',H.parents[1]/'ch5-verifiable'))
def prepare():
    prep=ImagePreprocessor(PreprocessConfig(**js(ARC/'features'/'weight_17.json')['prep']))
    obj=[];im=[];ma=[]
    def add(src,row,path,mask,occ,cl,name,chk,old):
        assert sha(path)==chk and abs(mask.mean()-float(occ))<1e-8
        w,h=Image.open(path).size;assert mask.shape==(h,w)
        im.append(prep(path)[0].numpy())
        ma.append(coverage(mask,w,h))
        obj.append(dict(source=src,image=name,cluster=cl,label=int(row['label']),area=float(occ),image_sha=chk,mask_sha=hashlib.sha256(mask.tobytes()).hexdigest(),**old))
    for src,k,folder in [('BRA','test','busbra'),('BUSI','external','busi-source')]:
        aux=rows(ORIG/'reference'/('auxiliary_masks.csv' if k=='external' else 'test_auxiliary_masks.csv'))
        masks={r['image_id']:r for r in aux}
        scores={s:rows(B/'results'/str(s)/(k+'_predictions.csv')) for s in SEEDS}
        for i,r in enumerate(ref(k)):
            if scores[17][i]['group']!='low':continue
            name=r['image_id']
            assert all(scores[s][i]['image']==name and scores[s][i]['label']==r['label'] for s in SEEDS)
            paths=masks[name]['mask_paths'].split(';')
            mask=np.logical_or.reduce([np.asarray(Image.open(raw/folder/t.strip()).convert('L'))>0 for t in paths if t.strip()])
            prev={f'pred_{s}':float(scores[s][i]['p_Ring_half']) for s in SEEDS}
            add(src,r,raw/folder/name,mask,masks[name]['occupancy'],r['patient_id'] if k=='test' else name,name,r['file_sha256'],prev)
    a={r['image_id']:r for r in rows(R18/'incoming/labels_offline.csv')}
    sha_in={r['image_id']:r['file_sha256'] for r in rows(R18/'frozen/inputs.csv')}
    p={s:{r['image_id']:float(r['O_ring']) for r in rows(R18/f'frozen/pred_{s}.csv')} for s in SEEDS}
    with zipfile.ZipFile(R18/'incoming/tcia.zip') as z:
        names={Path(k).name:k for k in z.namelist() if not k.endswith('/')}
        for r in rows(R18/'evaluation/case_groups.csv'):
            if r['group']!='low':continue
            fn=r['image'];b=a[fn];assert r['label']==b['label']
            binmask=z.read(names[b['mask_id']]);assert hashlib.sha256(binmask).hexdigest()==b['mask_sha256']
            m=np.asarray(Image.open(io.BytesIO(binmask)).convert('L'))>0
            add('Br',r,R18/'incoming/images'/fn,m,b['occupancy'],fn,fn,sha_in[fn],{f'pred_{s}':p[s][fn] for s in SEEDS})
    assert len(obj)==424
    tab(post/'previous_input.csv',obj)
    return obj,np.stack(im),np.stack(ma)
@torch.no_grad()
def run():
    obj,arr,truth=prepare()
    print('inputs validated',len(obj),flush=True)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda':
        with torch.enable_grad():scan16.validate()
        scan16.activate(True)
    pair=[];vals={};err=[]
    for s in SEEDS:
        model=Freeze(s,dev)
        logits=defaultdict(list)
        for i in range(0,len(arr),6):
            x=torch.from_numpy(arr[i:i+6]).unsqueeze(1).expand(-1,3,-1,-1).contiguous().to(dev)
            gray,v=image_fields(x); model.memo.clear()
            z=model.nets['A3'](x).flatten(); memo=model.memo
            q=model.loc.locate(memo['u2'],memo['u3'],memo['g3'],gray).sigmoid()
            t=torch.as_tensor(truth[i:i+6],device=dev,dtype=torch.float32).unsqueeze(1)
            logits['a'].append(z.cpu().numpy())
            for key,r in [('orig',q),('swap',t)]:
                m=model.loc.binary_mask(r,v)
                pooled,ring,_,_=spatial(r*v if key=='orig' else r,memo['A32'],v)
                logits[key+'f'].append(model.loc.score(model.loc.from_mask(m,gray,v)).flatten().cpu().numpy())
                logits[key+'r'].append(predict(torch.cat((pooled,pooled-ring),1).cpu().numpy().astype('d'),model.heads['O']['ring']))
                if key=='orig':
                    cov=2*(t*m).sum((1,2,3))/(t+m).sum((1,2,3))
                    logits['dice'].append(cov.cpu().numpy())
        u={k:np.concatenate(t).astype('d') for k,t in logits.items()}
        for idx,row in enumerate(obj):
            pair.append(dict(row,seed=s,**{j:k[idx] for j,k in u.items()}))
        for name,f,r in [('pred','origf','origr'),('only14','swapf','origr'),('onlyregion','origf','swapr'),('both','swapf','swapr')]:
            vals[s,name]=expit(u['a']+.5*u[f]+.5*u[r])
        prev=np.array([q[f'pred_{s}'] for q in obj])
        e=max(abs(vals[s,'pred']-prev));print('replay largest probability error',s,e,flush=True);err.append(e)
        assert e<1e-4
        vals[s,'pred']=prev
        del model
    tab(post/'previous_components.csv',pair)
    effect=[];diag=[]
    for src in ['BRA','BUSI','Br']:
        idx=np.array([item['source']==src for item in obj])
        y=np.array([r['label'] for r in obj])[idx];cid=np.array([r['cluster'] for r in obj])[idx]
        calc,*_=clusters(y,cid)
        for cls in [0,1]:
            ds=[item['dice'] for item in pair if item['source']==src and item['label']==cls]
            diag.append(dict(source=src,cls=cls,n=len(ds)//3,dice=np.mean(ds),no_overlap=np.mean(np.array(ds)==0)))
        base=[matrix(y,vals[s,'pred'][idx]) for s in SEEDS]
        for name in ['pred','only14','onlyregion','both']:
            mat=[matrix(y,vals[s,name][idx]) for s in SEEDS]
            ap=[average_precision_score(y,vals[s,name][idx]) for s in SEEDS]
            v=np.array(mat)-np.array(base);avg=v.mean(0)
            r=dict(source=src,group='low',method=name,n=len(y),positive=int(y.sum()),AUROC=np.mean(mat),AP=np.mean(ap),delta=avg.mean(),**calc(avg),**{f'auc_{s}':mat[i].mean() for i,s in enumerate(SEEDS)},**{f'delta_{s}':v[i].mean() for i,s in enumerate(SEEDS)})
            effect.append(r)
            print(src,name,*[round(float(r[k]),4) for k in ['AUROC','AP','delta','lo','hi']])
    tab(post/'previous_region_effect.csv',effect);tab(post/'previous_overlap.csv',diag)
    save(post/'previous_audit.json',dict(previous=err,file=sha(Path(__file__)),plan=sha(post/'previous_plan.txt')))
if __name__=='__main__':run()
