import csv,collections
from metrics import primary
def read(p):return json.loads(Path(p).read_bytes())
root2=Path('phase2')
evidence={}
for k in ['fixed','fixb','fixc','horizon','mesh']:
 d=root2/k
 assert (d/'success.txt').exists() and not (d/'failure.txt').exists()
 for line in (root2/(k+'.sha256')).read_text().splitlines():
  assert digest(line[66:])==line[:64],line
 c=read(d/'design.json')
 if 'Re' in c:
  for r in c['Re']:
   row=read(d/f'D{r}.json');a=np.load(d/f'D{r}.npy')
   assert a.shape==(4096,2) and row['E']==a.max(0).tolist()
   assert r not in evidence;evidence[r]=row
  continue
 N=c['n'];G=sorted(v for v in set(map(int,jobs.RE_FREE))|{r[-1] for r in read('code/analysis/refine.json')}|set(c['extra']) if v<=c['limit'])
 V=read(d/'summary.json');fail=[];reuse=0;times=[];mem=[];peak=np.zeros(4)
 for r in G:
  for h in 'PWD':
   x=read(d/f'{h}{r}.json')
   assert x['params']==spec(('mix_05',h,N,64,r))
   if x['failure']:fail.append([h,r,x['failure'][:2]])
   if 'source' in x:reuse+=1
   else:times.append(x['seconds']);mem.append(x['rss'])
   for t,m in x['values'].items():
    assert len(m['eps_max'])==12 and min(m['argmax'])>=1 and max(m['argmax'])<=int(t)
    s=m['diagnostics'];peak=np.maximum(peak,[s['max_speed'],s['max_density'],s['mass_fraction'],s['max_momentum_residual']])
 assert all(peak<[.15,.1,1e-10,1e-10*N*N])
 for t,w in V.items():
  rs=w['grid'];assert rs==G[:len(rs)]
  for h in 'PWD':
   E=np.array([read(d/f'{h}{r}.json')['values'][t]['eps_max'] for r in rs])
   for a,b in [('T12',E[:,1]-E[:,0]),('tail',np.polyfit(np.arange(8,13),np.log(E[:,7:]).T,1)[0])]:
    i=next(i for i in range(len(rs)-1) if b[i]<=0<b[i+1])
    crit=w['criteria'][h][a];assert rs[i:i+2]==[crit['lo'],crit['hi']]
 R=dict(expected=len(G)*3,reuse=reuse,failed=fail,peak=peak.tolist(),seconds=float(np.median(times)),rss=max(mem))
 print(k,R);atomic(folder/(k+'.json'),serial(R))
rows=sorted(evidence)
assert rows==[v for v in G if False] or len(rows)==37
z=[r for r in rows if evidence[r]['E'][1]>evidence[r]['E'][0]]
print('fixed',len(rows),rows,z)
atomic(folder/'fixed.json',serial(evidence))

