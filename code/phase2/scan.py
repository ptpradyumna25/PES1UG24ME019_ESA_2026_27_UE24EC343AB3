from concurrent.futures import ProcessPoolExecutor,as_completed
from metrics import summarise,primary,shift
import resource
build()
N=cfg['n'];T=N*64
R=sorted(set(map(int,jobs.RE_FREE))|{r[-1] for r in json.load(open('code/analysis/refine.json'))}|set(cfg.get('extra',[])))
R=[r for r in R if r<=cfg['limit']]
ends=[T//2,T,T*2,T*4] if N==64 else [T]
def case(q):
 h,r=q;p=folder/f'{h}{r}.json'
 if p.exists():return json.loads(p.read_bytes())
 tic=time.time();s=spec(('mix_05',h,N,64,r));z=state(initial('mix_05',N,1/64));dst,b=links(N,N,h,s['d'])
 old=Path(f'data/raw/mix_05-{h}-{N}-64-{r}.json')
 row=dict(params=s,start=stamp(),values={},failure=None)
 if N==128 and old.exists():
  base=json.loads(old.read_bytes());assert base['status']=='ok' and base['params']==s
  row.update(source=str(old));row['values'][str(T)]={k:base[k] for k in ['eps_max','argmax','diagnostics']}
 else:
  logs=[];last=0
  for end in ends:
   try:part=evolve(z,dst,b,s['tau'],end-last)
   except FloatingPointError as exc:
    why,step=exc.args[0];row['failure']=[why,last+step];break
   if last:logs[-1][-1,5:7]=part[0,5:7]
   logs.append(part if last==0 else part[1:]);last=end
   a=np.concatenate(logs);d=diagnostic(a,1/64,N)
   if d['max_speed']>.15 or d['max_density']>.1 or d['mass_fraction']>=1e-10 or d['max_momentum_residual']>=N*N*1e-10:
    row['failure']=['screen',end,d];break
   e=a[1:,8:]*64/N**2
   v=dict(eps_max=e.max(0).tolist(),argmax=(e.argmax(0)+1).tolist(),diagnostics=d)
   if old.exists() and end==T:
    base=json.loads(old.read_bytes());assert base['status']=='ok' and np.allclose(v['eps_max'],base['eps_max'],rtol=1e-12,atol=1e-14)
   row['values'][str(end)]=v
 row.update(end=stamp(),seconds=time.time()-tic,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic(p,serial(row));return row
cases=[(h,r) for r in R for h in 'PWD']
results={}
with ProcessPoolExecutor(min(os.cpu_count(),6)) as pool:
 futures={pool.submit(case,c):c for c in cases}
 for i,f in enumerate(as_completed(futures)):
  results[futures[f]]=f.result()
  if (i+1)%15==0:archive();print(stamp(),i+1,flush=True)
summary={}
for end in ends:
 valid=[];out={}
 for r in R:
  if any(str(end) not in results[h,r]['values'] for h in 'PWD'):break
  valid.append(r)
 for h in 'PWD':
  vals=[results[h,r]['values'][str(end)]['eps_max'] for r in valid]
  t=summarise(valid,vals)[0];out[h]={k:t[k] for k in primary}
  print(end,h,len(valid),valid[-1],[(k,t[k]['lo'],t[k]['hi'],t[k]['marginal']) for k in primary])
 summary[str(end)]=dict(grid=valid,criteria=out,changes={a+b:{k:shift(out[a][k],out[b][k]) for k in primary} for a,b in ['PW','PD','WD']})
atomic(folder/'summary.json',serial(summary))

