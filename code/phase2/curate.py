import csv,collections,math,shutil,sys
import pymupdf as fitz
from PIL import Image
def load(p):return list(csv.DictReader(open(p)))
def get(p):return json.loads(Path(p).read_bytes())
d=Path('phase2')
raw=d/'audit3';art=d/'evidence3'
x=load(raw/'errors.csv')
index=collections.defaultdict(dict)
for r in x:
 index[r['study'],r['case'],r['metric'],r['window']][int(r['Re'])]=np.array([float(r['E'+str(i)]) for i in range(1,13)])
def independent(a,R):
 y=np.log(np.where(a>=1e-11,a,np.nan));slopes=[np.polyfit(np.arange(5),y[:,i:i+5].T,1)[0] for i in [0,7]]
 v=list(np.diff(y,axis=1).T[:4])+slopes
 c=[[(R[i],R[i+1]) for i in range(len(R)-1) if b[i]<=0<b[i+1]] for b in v]
 first=sorted(u[0] for u in c[:4] if u)
 last=sorted(u[-1] for u in c[:4] if u)
 return dict(T12=c[0][:1],first=first[:1],all=last[-1:] if len(last)==4 and all(z[-1]>0 for z in v[:4]) else [],gamma5=c[4][:1],tail=c[5][:1])
aligned=load(art/'aligned_errors.csv')
for r in aligned:index['aligned',r['case'],'mean',r['window']][int(r['Re'])]=np.array([float(r['E'+str(i)]) for i in range(1,13)])
n=0
for item in load(art/'aligned_thresholds.csv'):
 g=index['aligned',item['case'],'mean',item['window']];R=sorted(g)
 if item['kind']=='finite':
  assert independent(np.stack([g[r] for r in R]),R)[item['criterion']]==[(float(item['lo']),float(item['hi']))]
  n+=1
q=load(raw/'criteria.csv')
pairs=[]
for s,h0,h1,window in [('mesh','P','D','8192'),('mesh','W','D','8192'),('scale3','scaleP','scaleD','elapsed'),('scale3','scaleW','scaleD','elapsed')]:
 for a,b,name in [('P',h0,'P' if h0.endswith('P') else 'W'),('D',h1,'D')]:
  if a=='D' and h0.endswith('W'):continue
  b0=index['base64',name,'mean','elapsed'];b1=index[s,b,'mean',window]
  R=sorted(set(b0)&set(b1))
  for label,z in [('reference',b0),('refinement',b1)]:
   pairs.append(dict(group=s,case=name,role=label,grid=R,brackets=independent(np.stack([z[r] for r in R]),R)))
atomic(folder/'matched_grids.json',serial(pairs))
# include all-step slope traces as compact independent source for timing
z={}
for row in load(art/'timing.csv'):
 k=row['case']+'_'+row['Re']
 a=np.load(d/'drive3'/(k+'.npz'))['errors'][:,7:]
 L=[]
 for v in (a,np.maximum.accumulate(a,0)):
  t=np.log(np.maximum(v,1e-300))@np.arange(-2,3)/10;t[v.min(1)<1e-11]=np.nan;L.append(t)
 for l,col in zip(L,['instant','cumulative']):
  ids=np.flatnonzero(l>0)
  assert (len(ids)==0 and row[col]=='') or (ids[0]+1)/4096==float(row[col])
 z[k]=np.stack(L)
np.savez_compressed(folder/'slopes.npz',**z)
# Compact records for reproducing plots and tables
for tag0 in ['horizon','mesh','aligned3','drive3','scale3']:
 d0=d/tag0;docs={p.name:get(p) for p in d0.glob('*.json') if p.stem[0].isupper() or '_' in p.stem}
 if tag0 in ('drive3','scale3'):docs={k:v for k,v in docs.items() if 'parameters' in v}
 print(tag0,len(docs))
 with zipfile.ZipFile(folder/'records.zip','a',8) as out:out.writestr(tag0+'.json',serial(docs))
for name in ['strength','horizons','development','regions']:
 pdf=fitz.open(art/(name+'.pdf'));assert len(pdf)==1 and pdf[0].get_text()
 im=Image.open(art/(name+'.png'));im.thumbnail((630,310));im.save(folder/(name+'.png'))
for p in (d/'jobcopies').glob('*.pdf'):
 pdf=fitz.open(p);found=0
 for page in pdf:
  for a in page.search_for('Pradyumna P Tadas'):
   found+=1
   if found==1:page.get_pixmap(clip=fitz.Rect(0,a.y0-8,page.rect.width,a.y1+8),matrix=fitz.Matrix(1.35,1.35)).save(folder/(p.name[:5]+'.png'))
 assert found>=1
print('aligned finite audited',n)

