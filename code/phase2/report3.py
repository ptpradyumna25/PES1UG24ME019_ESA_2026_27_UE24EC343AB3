import csv,collections,math,ast,shutil
from metrics import summarise,primary,shift
def read(p):return json.loads(Path(p).read_bytes())
def dump(name,d):atomic(folder/(name+'.json'),serial(d))
def load(p):return list(csv.DictReader(open(p)))
def savecsv(name,d):
 with (folder/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,list(d[0]));w.writeheader();w.writerows(d)
d=Path('phase2/audit3')
A=Path('phase2/aligned3')
assert (A/'success.txt').exists()
ag=read(A/'summary.json')
rows=[];th=[];sh=[]
base=load(d/'errors.csv')
for w in read(A/'P10.json')['windows']:
 grid=sorted(int(p.stem[1:]) for p in A.glob('P*.json'));assert len(grid)==44
 got={}
 for h in 'PWD':
  E=[read(A/f'{h}{r}.json')['results'][w] for r in grid]
  for r,e in zip(grid,E):rows.append(dict(case=h,Re=r,window=w,**{f'E{j+1}':x for j,x in enumerate(e)}))
  t=summarise(grid,E)[0]
  for k in primary:
   assert t[k]==ag[h+w][k]
   got[h,k]=t[k]
  if w=='T':continue
  if h!='D':continue
  name='slow' if w.startswith('slow') else 'fast'
  delayed=w.endswith('post') or w.endswith('end')
  rec={int(x['Re']):[float(x['E'+str(i)]) for i in range(1,13)] for x in base if x['study']=='drive3' and x['metric']=='mean' and x['case']==name and x['window']==('post' if delayed else 'elapsed')}
  common=sorted(set(grid)&set(rec));assert len(common)>=41
  aa=summarise(common,[E[grid.index(r)] for r in common])[0];bb=summarise(common,[rec[r] for r in common])[0]
  for k in primary:
   a,b=aa[k],bb[k]
   sh.append(dict(window=w,n=len(common),criterion=k,impulse=[a['lo'],a['hi']],ramp=[b['lo'],b['hi']],change=shift(a,b),marginal=a['marginal'] or b['marginal']))
 for h in 'PWD':
  for k in primary:
   a=got[h,k];th.append(dict(window=w,case=h,criterion=k,kind=a['kind'],lo=a['lo'],hi=a['hi'],marginal=a['marginal'],crossings=a['crossings'],gaps=a['gaps'],vsP=shift(got['P',k],a) if h!='P' else None,vsW=shift(got['W',k],a) if h=='D' else None))
savecsv('aligned_errors',rows);savecsv('aligned_thresholds',th);savecsv('aligned_shifts',sh)
def stats(rows,keys):return {k:[min(float(x[k]) for x in rows),max(float(x[k]) for x in rows)] for k in keys}
precision=load(d/'precision.csv')
regions=load(d/'regions.csv')
con=stats(precision,['max_rel','direct','term','partial','condition','tail_delta','log12_delta','margin_min'])
design=load(d/'design.csv')
dyn=stats(design,['mass_fraction','max_momentum_residual','max_density','max_speed','min_norm','rss'])
assert all(x['flags']=='[]' and x['agreement']=='True' for x in precision)
orig=load('data/thresholds.csv');fails=[];n=0
# Reconstruct historical finite brackets independently on exactly their retained prefix.
saved=collections.defaultdict(dict)
for x in load('data/error_by_order.csv'):
 for key in ([x['study'],'combined'] if x['study'] in ('primary','refine') else [x['study']]):
  saved[key,x['flow'],x['bc']].setdefault(int(float(x['Re'])),[]).append(x)
def indep(e,r):
 y=np.log(np.where(e>=1.e-11,e,np.nan))
 vec=[y[:,j+1]-y[:,j] for j in range(4)]+[np.polyfit(np.arange(5),y[:,i:i+5].T,1)[0] for i in (0,7)]
 def up(x):return [(r[i],r[i+1]) for i in range(len(r)-1) if x[i]<=0<x[i+1]]
 c=[up(v) for v in vec]
 return dict(T12=c[0][:1],first=sorted([a[0] for a in c[:4] if a])[:1],all=sorted([a[-1] for a in c[:4] if a])[-1:],gamma5=c[4][:1],tail=c[5][:1])
for x in orig:
 if x['criterion'] not in primary or x['kind']!='finite':continue
 key=x['group'],x['flow'],x['bc'];rs=ast.literal_eval(x['coverage'])
 data0=saved[key];r=sorted(a for a in data0 if rs[0]<=a<=rs[1]);e=np.array([[float(v[x['aggregation']]) for v in data0[i]] for i in r])
 pairs=indep(e,r)[x['criterion']]
 if pairs!=[(float(x['lo']),float(x['hi']))]:fails.append([x,pairs])
 n+=1
# Check every baseline finite shift using the two actual intervals
index={(x['group'],x['flow'],x['aggregation'],x['criterion'],x['bc']):x for x in orig}
m=0
for x in load('data/threshold_shifts.csv'):
 if not x['Re_lower'] or not x['Re_upper']:continue
 b,a=[index[x['group'],x['flow'],x['aggregation'],x['criterion'],h] for h in x['contrast'].split('-')]
 for k,j,field in [('lo','hi','lower'),('hi','lo','upper')]:
  v=float(b[k])-float(a[j])
  assert abs(v-float(x['Re_'+field]))<1e-11 and abs(100*v/float(a[j])-float(x['pct_'+field]))<1e-10
 m+=1
# Matched-mode shape diagnostics
shape={}
for name in ['mix_05','smooth','shift']:
 n0=64
 if name=='shift':
  x,y=np.meshgrid(2*np.pi*(np.arange(n0)+.5)/n0-np.pi,2*np.pi*(np.arange(n0)+.5)/n0-np.pi,indexing='ij')
  u=np.sin(x)*np.cos(y)+.5*np.sin(2*x)*np.cos(2*y);v=-np.cos(x)*np.sin(y)-.5*np.cos(2*x)*np.sin(2*y)
  norm=np.hypot(u,v).max();u/=norm;v/=norm
 else:
  _,u,v=M.moments(initial(name,n0,1/64));u*=64;v*=64
 spec0=abs(np.fft.fft2(u))**2+abs(np.fft.fft2(v))**2
 a=np.fft.fftfreq(n0)*n0;ks=a[:,None]**2+a[None,:]**2
 shape[name]=dict(mean_energy=float((u*u+v*v).mean()/2),rms=float(np.sqrt((u*u+v*v).mean())),harmonics={str(int(k)):float(spec0[ks==k].sum()/spec0.sum()) for k in np.unique(ks) if spec0[ks==k].sum()/spec0.sum()>1e-9})
# all-step first temporal sign change at matched cases and sampled regional lead
events=[]
for label in ['P','W','D','a25','a50','a75','fast','slow','corner']:
 for r in [33,34,100,177]:
  a=np.load(f'phase2/drive3/{label}_{r}.npz');F=a['zones'];e=a['errors'];assert len(e)>=4096
  def first(x,t):
   j=np.flatnonzero(x)
   return float(t[j[0]]/4096) if len(j) else None
  def test(z):return (z[:,7:].min(1)>=1e-11)&(np.log(np.maximum(z[:,7:],1e-300))@np.arange(-2,3)>0)
  t=np.arange(1,len(e)+1);s=a['at']
  share=F[:,1,0,11,0]/F[:,1,:,11,0].sum(1)
  events.append(dict(case=label,Re=r,instant=first(test(e),t),cumulative=first(test(np.maximum.accumulate(e,0)),t),concentration=first((share>2*224/4096)&(e[s-1,11]>=1e-11),s),coeff_peak=float(s[np.argmax(F[:,1,0,11,1])]/4096),lid_share_T=share[15],lid_term_T=F[15,1,0,11,1]/224))
savecsv('timing',events)
dump('checks',dict(condition=con,diagnostics=dyn,baseline_threshold_checks=n,exceptions=fails,shift_checks=m,shape=shape))
print(n,m,len(fails),con)
exec(Path('phase2/graphics.py').read_text())

