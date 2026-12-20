"""复查旧 CPU 结果和 CUDA 重放的微小差异是否发生在掩膜硬阈值附近。只诊断，不改任何旧结果。"""
from extract25 import *
@torch.no_grad()
def chunk(model,arr,dev):
    x=torch.from_numpy(arr.copy()).unsqueeze(1).expand(-1,3,-1,-1).contiguous().to(dev)
    v=model.memo;v.clear();model.nets['A3'](x)
    gray,valid=image_fields(x)
    loc=model.loc
    q=loc.locate(v['u2'],v['u3'],v['g3'],gray).sigmoid()
    m=loc.binary_mask(q,valid)
    z=loc.score(loc.from_mask(m,gray,valid)).flatten()
    return [t.cpu().numpy() for t in [z,m,F.avg_pool2d(q,3,1,1)]]
if __name__=='__main__':
    torch.set_num_threads(3);torch.backends.cudnn.allow_tf32=False
    scan16.activate(True)
    ids,a=inputs25('external')[:2]
    net=Freeze(27,'cuda')
    with old(27,'external') as d:zz=d['zl']
    err=[]
    for j in range(0,len(a),6):
        t=chunk(net,a[j:j+6],'cuda')[0]
        err.extend(list(abs(t-zz[j:j+6])))
    diff=np.where(np.array(err)>1e-3)[0]
    print('number of discrepant views',len(diff),max(err))
    assert len(diff)<25
    host=Freeze(27,'cpu');res=[]
    for i in diff:
        start=int(i//4)*4
        scan16.activate(True)
        a6=[k[i%6] for k in chunk(net,a[int(i//6)*6:int(i//6)*6+6],'cuda')]
        a4=[k[i%4] for k in chunk(net,a[start:start+4],'cuda')]
        scan16.activate(False)
        cpu=[k[i%4] for k in chunk(host,a[start:start+4],'cpu')]
        xy=np.where(cpu[1]!=a6[1])
        info=dict(index=int(i),saved=float(zz[i]),cpu=float(cpu[0]),cuda6=float(a6[0]),cuda4=float(a4[0]),cells=int(len(xy[0])),cpu_prob=cpu[2][xy].tolist(),cuda_prob=a6[2][xy].tolist())
        res.append(info)
        print(info)
    save(HOME25/'edge25.json',res)
