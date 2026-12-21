import csv,itertools,collections,math
from metrics import summarise,primary,shift
def read(p):return json.loads(Path(p).read_bytes())
def table(name,rows):
 with (folder/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def load(p):return list(csv.DictReader(open(p)))
def dump(name,x):atomic(folder/(name+'.json'),serial(x))
root3=Path('phase2')
for tag0 in ['precision3','drive3','scale3','check2','lift3']:
 d=root3/tag0
 assert (d/'success.txt').is_file() and not (d/'failure.txt').exists()
 for line in Path(str(d)+'.sha256').read_text().splitlines():assert digest(line[66:])==line[:64],line
C=[];M=[];TR=[];SH=[];SC=[];SENS=[];errors=[];data={};sources={};comp=[];fail=[];allchecks=[];extended=[]
def add(study,case,R,E,source,window='elapsed',metric='mean'):
 key=study,window,metric,case
 assert R not in data.setdefault(key,{})
 data[key][R]=list(map(float,E));sources[key,R]=source
def independent(R,E):
 L=np.log(np.where(E>=1e-11,E,np.nan))
 def slopes(a):return np.polyfit(np.arange(a.shape[1]),a.T,1)[0]
 vals=[E[:,i+1]-E[:,i] for i in range(4)]+[slopes(L[:,:5]),slopes(L[:,7:])]
 for i in range(4):vals[i]=np.where(np.isfinite(L[:,i:i+2]).all(1),vals[i],np.nan)
 def cross(x):
  return [(R[i],R[i+1]) for i in range(len(R)-1) if x[i]<=0<x[i+1]]
 c=list(map(cross,vals))
 anyfirst=[z[0] for z in c[:4] if z]
 return dict(T12=c[0][0] if c[0] else None,first=min(anyfirst,default=None),all=max((z[-1] for z in c[:4]),default=None) if all(c[:4]) and all(x[-1]>0 for x in vals[:4]) else None,gamma5=c[4][0] if c[4] else None,tail=c[5][0] if c[5] else None)
def scan(study,case,window,metric,R,E):
 E=np.asarray(E);t,V,fit,opt=summarise(R,E)
 meta=dict(study=study,window=window,metric=metric,case=case)
 ind=independent(R,E)
 for k in primary:
  a=t[k];status=a['kind']
  if status=='finite' and (a['lo'],a['hi'])!=ind[k]:errors.append([meta,k,ind[k],a])
  pair=[t['p'+str(i)] for i in range(1,5)]
  flags=pair if k in ['first','all'] else [a]
  TR.append(dict(**meta,criterion=k,status=status,lo=a['lo'],hi=a['hi'],driver=a.get('driver'),marginal=a['marginal'],any_repeat=any(z['multiple'] for z in flags),any_reversal=any(z['nonpersistent'] for z in flags),start_positive=any(z['start_above'] for z in flags),gaps=sorted(set(sum([z['gaps'] for z in flags],[]))),n=len(R),first_R=R[0],last_R=R[-1]))
 if metric=='mean':
  for i,r in enumerate(R):
   SC.append(dict(**meta,Re=r,**{k:float(x[i]) for k,x in V.items()},tail_rms=fit['tail'][i],gamma5_rms=fit['gamma5'][i],opt=opt[i]))
  def cross(x):
   cr=[[R[i],R[i+1]] for i in range(len(R)-1) if x[i]<=0<x[i+1]]
   valid=np.flatnonzero(np.isfinite(x))
   return dict(crossings=cr,above_start=bool(len(valid) and x[valid[0]]>0),masked=int((~np.isfinite(x)).sum()),minimum_abs=float(np.nanmin(abs(x))) if len(valid) else None)
  for floor in [1e-13,1e-11,1e-9]:
   l=np.log(np.where(E>=floor,E,np.nan));a=l[:,7:]
   trials={'OLS8-12':V['tail'] if floor==1e-11 else a@np.arange(-2,3)/10}
   if floor==1e-11:
    for idx in [list(range(6,11)),list(range(6,12)),list(range(7,11)),list(range(8,12))]+[[j for j in range(7,12) if i!=j] for i in range(7,12)]:
     x=np.array(idx)-np.mean(idx);trials['OLS'+','.join(str(i+1) for i in idx)]=l[:,idx]@x/(x@x)
    trials['endpoint']=(a[:,-1]-a[:,0])/4
    trials['TheilSen']=np.median([(a[:,j]-a[:,i])/(j-i) for i,j in itertools.combinations(range(5),2)],axis=0)
   for label,x in trials.items():SENS.append(dict(**meta,floor=floor,fit=label,**cross(x)))
 return t
base=collections.defaultdict(dict)
for x in load('data/error_by_order.csv'):
 if x['flow']!='mix_05':continue
 key=x['study'];R=int(float(x['Re']));h=x['bc']
 if key in ('primary','refine') and R<=1345:
  for m,col in [('mean','eps_max'),('average','eps_mean'),('late','eps_late')]:
   base['base64',h,m].setdefault(R,[]).append(float(x[col]))
 if key in ('coarse','mach') and R<=(1131 if key=='coarse' else 1345):base[key,h,'mean'].setdefault(R,[]).append(float(x['eps_max']))
for (k,h,m),values in base.items():
 for r,E in values.items():add(k,h,r,E,'data/error_by_order.csv',metric=m)
for tag0 in ['mesh','horizon']:
 d=root3/tag0
 for t,v in read(d/'summary.json').items():
  for r in v['grid']:
   for h in 'PWD':
    p=d/f'{h}{r}.json';row=read(p)
    add(tag0,h,r,row['values'][t]['eps_max'],str(p),t)
 for p in d.glob('[PWD]*.json'):
  x=read(p)
  if x['failure']:fail.append([str(p),x['failure']])
for tag0 in ['drive3','scale3']:
 d=root3/tag0;rounds=read(d/'rounds.json')
 assert len(set((l,r) for rd in rounds for l,r in rd))==sum(map(len,rounds))
 for it,rd in enumerate(rounds):
  for label,r in rd:
   p=d/f'{label}_{r}.json';x=read(p);q=x['parameters'];n=q['n']
   assert x['parameter_hash']==sha(serial(q)) and q['Re_ref']==r and q['label']==label and q['engine']==digest('phase2/study.cpp')
   if x['status']!='ok':fail.append([str(p),x['status']]);continue
   q0=q.copy();q0.update(x['diagnostics']);q0.update(round=it,rms_initial=x['rms_initial'],min_norm=x['min_norm'],displacement_T=x['displacement'][0],total_displacement=x['displacement'][1],seconds=x['seconds'],rss=x['rss'],source=str(p))
   C.append(q0)
   assert q0['mass_fraction']<1e-10 and q0['max_momentum_residual']<1e-10*n*n and q0['min_norm']>0
   for win in ('elapsed','post'):
    if win not in x:continue
    for metric,E in x[win].items():
     add(tag0,label,r,E,str(p),win,metric)
     if it==0 and label in ('a25','a50','a75','fast','slow') and metric=='mean':add('initial',label,r,E,str(p),win)
   arr=np.load(p.with_suffix('.npz'));F=arr['zones'];times=arr['at'];er=arr['errors']
   assert np.allclose(F[:,:,:,:,0].sum(2)/n**2,(er if len(er)==len(times) else er[times-1])[:,None,:],atol=1e-14,rtol=1e-11)
   if r not in [25,32,33,34,35,42,59,100,141,165,177,180,200]:continue
   for j,step in enumerate(times):
    for u0 in range(3):
     for region,a in enumerate(['lid','corner','ordinary','interior']):
      e=F[j,u0,region];count=x['counts'][u0][region];total=F[j,u0,:,11,0].sum()
      M.append(dict(case=label,Re=r,t=step/q['T'],width64=2**(u0+1),region=a,sites=count,area=count/n**2,share12=e[11,0]/total if total else None,mean12=e[11,0]/count,coefficient12=e[11,1]/count,partial12=e[11,2]/count,cancellation12=e[:,1].sum()/e[11,2] if e[11,2] else None,global12=total/n**2,global8=F[j,u0,:,7,0].sum()/n**2))
for key,items in data.items():
 study,window,metric,case=key;R=sorted(items)
 E=[items[r] for r in R]
 for r,row in zip(R,E):allchecks.append(dict(study=study,case=case,window=window,metric=metric,Re=r,**{'E'+str(i+1):x for i,x in enumerate(row)},source=sources[key,r]))
 t=scan(study,case,window,metric,R,E)
 if study=='base64' and metric=='mean':
  orig=read('data/numbers.json')['thresholds']['combined/mix_05/'+case]
  for k in primary:assert [t[k][z] for z in ['lo','hi']]==[orig[k][z] for z in ['lo','hi']]
fixed=read('phase2/check2/fixed.json')
frows=[]
for s in 'PWD':
 pairs=[]
 for r in sorted(map(int,fixed)):
  ee=fixed[str(r)]['E'] if s=='D' else data['base64','elapsed','mean',s][r][:2]
  frows.append(dict(case=s,Re=r,E1=ee[0],E2=ee[1],ratio=ee[1]/ee[0]))
  pairs.append((r,ee[1]-ee[0]))
 crosses=[(a,b) for (a,x),(b,y) in zip(pairs,pairs[1:]) if x<=0<y]
 assert len(crosses)==1
 TR.append(dict(study='fixed',window='elapsed',metric='mean',case=s,criterion='T12',status='finite',lo=crosses[0][0],hi=crosses[0][1],driver=1,marginal=bool(max(x['ratio'] for x in frows if x['case']==s)<1.1),any_repeat=False,any_reversal=any(y<=0 for r,y in pairs if r>=crosses[0][1]),start_positive=False,gaps=[],n=len(pairs),first_R=pairs[0][0],last_R=pairs[-1][0]))
def shifts(a,b,name):
 if a['status']!='finite' or b['status']!='finite':return
 l,h=b['lo']-a['hi'],b['hi']-a['lo']
 from fractions import Fraction
 x=Fraction(1000*int(l),int(a['hi']));y=Fraction(1000*int(h),int(a['lo']))
 SH.append(dict(study=b['study'],window=b['window'],metric=b['metric'],criterion=b['criterion'],contrast=name,lo=l,hi=h,pct_lo_out=math.floor(x)/10,pct_hi_out=math.ceil(y)/10,direction='up' if l>=0 else 'down' if h<=0 else 'unresolved',marginal=a['marginal'] or b['marginal'],sampling='common' if a['n']==b['n'] and b['case'] not in ['a25','a50','a75','slow','fast'] else 'compare grids'))
for b in TR:
 for a in TR:
  if not all(a[k]==b[k] for k in ['study','window','metric','criterion']):continue
  if a['case']+b['case'] in ('PW','PD','WD','scalePscaleD','scalePscaleW','scaleWscaleD','shiftPshiftW','shiftPshiftD','shiftWshiftD') or (a['case'] in ['P','W','D'] and b['case'] in ['a25','a50','a75','fast','slow','corner']):
   shifts(a,b,b['case']+'-'+a['case'])
for p in (root3/'precision3').glob('[PWD]*.json'):
 q=read(p);e=np.array(q['base']);l=np.array(q['logratios_then_tail']);delta=abs(l[2]-l[:2]).max(0)
 extended.append(dict(case=p.stem,agreement=q['agreement'],flags=q['uncertain'],max_rel=max(np.array(q['absDeltaE'])/e),norm_abs=max(q['absDeltaE']),direct=max(np.array(q['velocityDelta'])[:,0]),term=np.max(np.array(q['velocityDelta'])[:,1:]),partial=np.max(q['partialDelta']),condition=np.max(q['cancellation']),tail=l[0,-1],tail_delta=delta[-1],log12=l[0,0],log12_delta=delta[0],margin_min=min(abs(l[2])/np.maximum(delta,1e-300))))
assert len(extended)==21 and len(C)==574
for name,rows in [('design',C),('regions',M),('criteria',TR),('shifts',SH),('fits',SC),('sensitivity',SENS),('errors',allchecks),('precision',extended),('fixed',frows)]:table(name,rows)
dump('audit',dict(fail=fail,discrepancies=errors,count=len(TR)))
print('audit',len(errors),fail,'valid',len(C))
assert not errors,errors[:1]

