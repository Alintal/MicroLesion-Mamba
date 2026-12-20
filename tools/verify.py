"""离线复算论文各表，仅读取汇总级实验记录。"""
from pathlib import Path
import csv, statistics, argparse
root=Path(__file__).resolve().parents[1]
y=root/'records'
def load(p):
 with p.open(encoding='utf-8-sig',newline='')as fp:return list(csv.DictReader(fp))
parser=argparse.ArgumentParser()
parser.add_argument('--table',choices=['5-1','5-3','5-4','5-5','5-6','5-6a','5-6b','5-7','5-8'])
parser.add_argument('--recomputed',type=Path,help='逐图复算结果目录')
parser.add_argument('--detail',action='store_true')
args=parser.parse_args()
inputs=args.recomputed or y
data=[r for r in load(inputs/'data.csv') if r['gr']=='q50']
samples={r['dataset']:r for r in load(inputs/'samples.csv') if r['gr']=='q50'}
timing=load(y/'timing.csv')
avg=statistics.mean
def time(k):
 a=[float(r['ms']) for r in timing if r['method']==k and r['ok']=='1']
 if len(a)!=120:raise ValueError(k)
 return avg(a)
def table(t):
 with (y/'tables'/(t+'.csv')).open(encoding='utf-8-sig',newline='') as fp:return list(csv.reader(fp))
out=[]
detail=[]
def check(t,label,col,expect,got,n,tag):
 calc=f'{got:.{n}f}'
 out.append([t,label,col,expect,calc,tag,'一致' if float(expect.strip('×'))==float(calc) else '不同'])
def compute(t,tab,model,ds,label,keys):
 sets={}
 for name in ds:
  rs=[r for r in data if (r['tab'],r['model'],r['dataset'])==(tab,model,name)]
  if sorted(r['重复实验'] for r in rs)!=sorted(['重复一'] if tab=='ConvNeur-M1' else ['重复一','重复二','重复三']):raise ValueError((tab,model,name))
  sets[name]=[avg(float(r[k]) for r in rs) for k in keys]
  for r in rs:detail.append([t,label,tab,model,name,r['重复实验'],*[r[k] for k in ['ap','auc','sen','spe','f1']]])
 return [avg(group) for group in zip(*sets.values())]
for ds,ben,mal,n,pc in table('5-1')[2:]:
 x=samples[ds];N=int(x['N']);P=int(x['pos'])
 for k,a,v,d in [('良性',ben,N-P,0),('恶性',mal,P,0),('总计',n,N,0),('比例%',pc,100*P/N,2)]:check('5-1',ds,k,a,v,d,'samples.csv / q50')
for t in ['5-3','5-8']:
 for row in table(t)[1:]:
  if t=='5-3':
   if row[0]:ds=row[0]
   tab='53';m=row[1];code='O_ring' if m=='Oring' else m
  else:
   if len(row)==1:tab,ds=row[0].split();continue
   m=row[0];code='plain' if m=='R' else m
  label=ds+' '+m if t=='5-3' else tab+' '+ds+' '+m
  keys=['auc','ap','sen','spe','f1']
  for k,x,a in zip(keys,compute(t,tab,code,[ds],label,keys),row[-5:]):
   pct=k in keys[2:]
   check(t,label,k,a,x*100 if pct else x,2 if pct else 4,tab+'/'+code)
mapping={'5-4':('54','CBAM CA A1 AFF A3'),'5-5':('55','R S2 S3 S4 S24 S34 C1 A0 A2 Gshare A3'),'5-6a':('56','H14 Nine A3'),'5-6b':('56','H14 In10 InPeri19 Contour Box'),'5-7':('58','B4 SUA-Net ABMIL BAA-LEL Oring')}
for t,(tab,codes) in mapping.items():
 rows=table(t)[1:]
 if len(rows)!=len(codes.split()):raise ValueError(t)
 for row,m in zip(rows,codes.split()):
  label=row[1] if t=='5-5' else row[0]
  idx=1 if t in ['5-4','5-7']else 2
  origin='54' if t=='5-6a' and m=='A3' else tab
  ap,auc=compute(t,origin,m,['BUS-BRA','BUSI'],label,['ap','auc'])
  for k,v,a in zip(['AP','AUROC'],[ap,auc],row[idx:idx+2]):check(t,label,k,a,v,4,origin+'/'+m)
  if t=='5-4' and m=='A3':a3=ap
  if t.startswith('5-6') and m!='A3':
   check(t,label,'ms',row[4],time(m),2,'首测/'+m)
   if t=='5-6a':check(t,label,'AP 增量',row[5],ap-a3,4,'56/'+m+' − 54/A3')
   else:check(t,label,'耗时倍数',row[5],time(m)/time('H14'),2,'首测/'+m+' ÷ H14')

def main():
    part=[r for r in out if not args.table or r[0].startswith(args.table)]
    if not part: raise ValueError('未选中表')
    for t in sorted(set(r[0]for r in part)):
        subset=[r for r in part if r[0]==t]
        print(t, sum(r[-1]=='一致'for r in subset),'/',len(subset))
        for row in subset:
            if args.detail or row[-1]!='一致': print('  ',*row)
    print('Total:',len(part))
    if any(r[-1]!='一致'for r in part): raise SystemExit(1)
if __name__=='__main__': main()
