"""推理临时共享门值，仅用既有开关，保持全部参数不变。"""
from extract25 import *
from run24 import spatial
from paired25 import *
J=ROOT25/'gate_replay';J.mkdir(exist_ok=True)
@torch.no_grad()
def replay(model,s,k,ids,xall):
    net=model.nets['A3']; blocks=[net.modules_by_stage[str(i)] for i in [2,3]]
    assert all(b.fusion=='gated' for b in blocks)
    before=[(p._version,p.requires_grad) for p in net.parameters()]
    assert all(not r for _,r in before)
    h=model.heads['O']['ring'];out=defaultdict(list);qdiff=[];dmask=[]
    for i in range(0,len(ids),6):
        x=torch.from_numpy(xall[i:i+6].copy()).unsqueeze(1).expand(-1,3,-1,-1).contiguous().to(next(net.parameters()).device)
        gray,v=image_fields(x);baseline=None
        for mode in ['gated','shared']:
            try:
                for block in blocks:block.fusion=mode
                m=model.memo;m.clear()
                za=net(x).flatten()
                loc=model.loc
                q=loc.locate(m['u2'],m['u3'],m['g3'],gray).sigmoid()
                mask=loc.binary_mask(q,v)
                z14=loc.score(loc.from_mask(mask,gray,v)).flatten()
                a,b,_,_=spatial(q*v,m['A32'],v)
                zdeep=predict(torch.cat((a.double(),a.double()-b.double()),1).cpu().numpy(),h)
                base=za.cpu().numpy().astype('d')
                local=.5*(z14.cpu().numpy().astype('d')+zdeep)
                if mode=='gated':
                    baseline=local;oldq=q*v;oldm=mask
                else:
                    qdiff.append(((q*v-oldq).abs().sum((1,2,3))/v.sum((1,2,3))).cpu().numpy())
                    dmask.append((mask!=oldm).flatten(1).any(1).cpu().numpy())
                out[mode+'_global'].append(expit(base))
                out[mode+'_hold'].append(expit(base+baseline))
                out[mode+'_full'].append(expit(base+local))
            finally:
                for block in blocks:block.fusion='gated'
    assert before==[(p._version,p.requires_grad) for p in net.parameters()]
    z={k:np.concatenate(v) for k,v in out.items()}
    assert np.array_equal(z['gated_full'],z['gated_hold'])
    with np.load(E/f'{s}_{k}_scores.npz') as f:
        assert list(f['ids'])==ids
        diff=np.abs(f['O.2.Post.fused']-z['gated_full'])
        if diff.max()>1e-4:assert s==27 and k=='external' and list(np.flatnonzero(diff>1e-4))==[613]
    np.savez_compressed(J/f'{s}_{k}.npz',ids=ids,Q_mean_change=np.concatenate(qdiff),changed_mask=np.concatenate(dmask),**z)
    print(s,k,len(ids),float(diff.max()),time.ctime(),flush=True)
    return float(diff.max())
def infer():
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda':save(J/'kernel.json',scan16.validate());scan16.activate(True)
    inputs={k:inputs25(k) for k in SITES};audit={}
    print('loaded',dev,time.ctime(),flush=True)
    for s in SEEDS:
        model=Freeze(s,dev)
        for k,(ids,a,fp) in inputs.items():
            assert fp==js(Z/f'{s}_{k}.json')['input']
            audit[f'{s}_{k}']=replay(model,s,k,ids,a)
        del model
    save(J/'seal.json',dict(script=sha(Path(__file__)),plan=sha(ROOT25/'switch25.txt'),parity=audit,files={p.name:sha(p) for p in J.glob('*.npz')}))
def analyze():
    audit=js(J/'seal.json')
    assert sha(ROOT25/'switch25.txt')==audit['plan'] and sha(Path(__file__))==audit['script']
    for f,h in audit['files'].items():assert sha(J/f)==h
    metrics1=[]; paired=[]
    for k in SITES:
        ids,cid,y,area,src=cohorts(k)
        rep={}
        for s in SEEDS:
            with np.load(J/f'{s}_{k}.npz') as f:
                assert list(ids)==list(f['ids'])
                rep[s]={u:f[u] for u in f.files if u!='ids'}
        for c in sorted(set(src)):
            for g,yy,cl,select in masks(c,y,cid,area,src):
                w=bootmask(yy,cl)
                for mode in ['global','hold','full']:
                    delta=[]
                    for s in SEEDS:
                        # 内部干预保留各原模型的阈值
                        if mode=='global':cut=js(OUT/str(s)/'lock.json')['threshold']['A3']
                        else:cut=js(U/f'{s}.json')['thresholds']['O.2.Post.fused']
                        ab=[]
                        for intervention in ['gated','shared']:
                            p=select(rep[s][intervention+'_'+mode])
                            value=binary_metrics(yy,p,cut);b=both(yy,p,w)
                            assert np.allclose(b[0],[value['auroc'],value['ap']],atol=1e-10,rtol=0)
                            ab.append(b)
                            metrics1.append(dict(source=c,scope=g,mode=mode,intervention=intervention,seed=s,**value))
                        delta.append(ab[0]-ab[1])
                    mean=np.mean(delta,0)
                    pair=dict(source=c,scope=g,mode=mode,valid=len(mean)-1)
                    for j,v in enumerate(['auroc','ap']):
                        lo,hi=np.quantile(mean[1:,j],[.025,.975])
                        pair.update({v:mean[0,j],v+'_win':int(sum(a[0,j]>1e-10 for a in delta)),v+'_lo':lo,v+'_hi':hi,**{v+'_'+str(s):a[0,j] for s,a in zip(SEEDS,delta)}})
                    if g=='low':print(c,mode,np.round(mean[0],4),pair['auroc_win'],pair['ap_win'])
                    paired.append(pair)
    tab(J/'metrics.csv',metrics1);tab(J/'paired.csv',paired)
    print('PASS',len(metrics1),len(paired))
if __name__=='__main__':
    if not (J/'seal.json').exists():infer()
    analyze()
