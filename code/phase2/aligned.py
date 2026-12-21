from concurrent.futures import ProcessPoolExecutor,as_completed
from metrics import summarise,primary
build()
R=sorted([10,15,20,25,30,32,33,34,35,38,42,50,59,71,84,100,110,119,121,125,130,135,141,150,155,160,165,168,171,174,177,180,186,195,200,220,238,250,283,336,400,27,46,132])
def run_aligned(job):
 h,r=job;path=folder/f'{h}{r}.json'
 if path.exists():return json.loads(path.read_bytes())
 q=('mix_05',h,64,64,r)
 s=spec(q);g=state(initial('mix_05',64,1/64))
 start=stamp();z=evolve(g,*links(64,64,h,s['d']),s['tau'],6144)
 d=diagnostic(z,1/64,64);assert d['mass_fraction']<1e-10 and d['max_momentum_residual']<1e-10 and d['max_speed']<.15 and d['max_density']<.1
 e=z[1:,8:]/64
 base=Path(f'phase2/drive3/{h}_{r}.json')
 if base.exists():assert np.allclose(e[:4096].max(0),json.loads(base.read_bytes())['elapsed']['mean'],atol=1e-11,rtol=1e-7)
 windows={'T':[0,4096]}
 for speed,delay in [('slow',2048),('fast',512)]:
  windows.update({speed+'post':[delay,delay+4096],speed+'dispLo':[0,4096-delay//2-1],speed+'dispHi':[0,4096-delay//2],speed+'end':[0,4096+delay]})
 rec=dict(start=start,end=stamp(),parameters=s,screens=d,windows=windows,results={k:e[i:j].max(0).tolist() for k,(i,j) in windows.items()})
 atomic(path,serial(rec));return rec
out={}
with ProcessPoolExecutor(6) as pool:
 tasks={pool.submit(run_aligned,(h,r)):(h,r) for h in 'PWD' for r in R}
 for i,f in enumerate(as_completed(tasks)):
  out[tasks[f]]=f.result()
  if i%24==0:archive()
summary={}
for h in 'PWD':
 for w in out[h,10]['windows']:
  t=summarise(R,[out[h,r]['results'][w] for r in R])[0]
  summary[h+w]={k:t[k] for k in primary}
atomic(folder/'summary.json',serial(summary))

