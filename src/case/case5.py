from pathlib import Path
file=Path(__file__).with_name('fill5.py').read_text(encoding='utf8')
exec(file.split('allx=[]')[0])
s=17
exec('if True:\n'+file.split('for s in [17,7,27]:\n root=')[0][:0]+' root='+file.split('for s in [17,7,27]:\n root=')[1].split(' res=[]')[0])
indices=[224]
X=np.load(V/'aux16/cache/test_image.npy',mmap_mode='r')
ids=np.load(W/'qc/17_test/qc.npz')['images']
locs={r['image_id']:r for r in rows(D/'busbra/test_auxiliary_masks.csv')}
memo={}
def capture(k):
 def hook(m,x,y):memo[k]=y
 return hook
for k in [2,3]:
 block=model.modules_by_stage[str(k)]
 block.spatial_norm.register_forward_hook(capture('u'+str(k)))
 if k==3:block.spatial_mamba.register_forward_hook(capture('g3'))
x=torch.from_numpy(X[indices].copy())[:,None].expand(-1,3,-1,-1).contiguous()
gray,valid=image_fields(x)
with torch.no_grad():
 n=model.backbone
 h=n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x)))))
 f2,a2=model.modules_by_stage['2'](n.layer2(h),return_aux=True)
 f3,a3=model.modules_by_stage['3'](n.layer3(f2),return_aux=True)
 prob=loc.locate(memo['u2'],memo['u3'],memo['g3'],gray).sigmoid()
 mask=loc.binary_mask(prob,valid);q=F.avg_pool2d(prob,3,1,1)
 fs=loc.from_mask(mask,gray,valid)
 wt=(fs-loc.feature_mean)/loc.feature_scale.clamp_min(1e-6)
 contrib=wt*loc.coefficient
 score=loc.score(fs)
 ll,ring,_,_=spatial(prob*valid,f2,valid)
 r=infer(torch.cat([ll,ll-ring],1).numpy().astype('d'))
for z,j in enumerate(indices):
 k=ids[j];rr=locs[k]
 m=np.logical_or.reduce([np.array(Image.open(D/'busbra'/b.strip()).convert('L'))>0 for b in rr['mask_paths'].split(';') if b.strip()])
 t=coverage(m,m.shape[1],m.shape[0])
 p=rows(V/'fusion17/results/17/test_predictions.csv')[j]
 assert k==p['image'];assert abs(float(p['z14'])-float(score[z]))<1e-4 and abs(float(p['r'])-r[z])<1e-4
 print(k,rr['occupancy'],p['label'],{a:round(float(p[a]),7) for a in ('p_A3','p_B4','p_Ring_half','z14','r')},'a',np.log(float(p['p_A3'])/(1-float(p['p_A3']))))
 print('features',fs[z].numpy().round(5),'std',wt[z].numpy().round(5),'coef',loc.coefficient.numpy().round(6),'contrib',contrib[z].numpy().round(6),contrib[z].sum().item(),loc.intercept.item())
 fields={}
 for tag,aux,sz in [('g2',a2,32),('g3',a3,16)]:
  g=aux['g'][z].numpy().reshape(sz,sz)
  y=t.reshape(sz,64//sz,sz,64//sz).mean((1,3))
  v=valid[z,0].numpy().reshape(sz,64//sz,sz,64//sz).mean((1,3))
  print(tag,g.min(),g.max(),(g*y).sum()/y.sum(),(g*(v-y)).sum()/(v-y).sum())
  fields[tag]=g
 print('dice',2*(t*mask[z,0].numpy()).sum()/(t+mask[z,0].numpy()).sum())
 np.savez(f'case{j}.npz',**fields,q=q[z,0].numpy(),pred=mask[z,0].numpy(),truth=t)
