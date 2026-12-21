from gates import tensor
import psutil,resource
src='phase2/fixed.cpp'
subprocess.run(['g++',*flags,'-fopenmp',src,'-o','fixed.so'],check=True)
fn=ct.CDLL('/content/fixed.so').solve
fn.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_double]+[ct.c_void_p]*5+[ct.c_int]
def solve(g,tau,h,s,T,check=False):
 nx,ny=g.shape[1:]
 a=np.ascontiguousarray(g.transpose(1,2,0));dst,b=links(nx,ny,h,s)
 E=np.empty((T,2));test=np.empty((T,a.size)) if check else None
 ret=fn(nx*ny,T,tau,1/64,a.ctypes.data,dst.ctypes.data,b.ctypes.data,E.ctypes.data,test.ctypes.data if check else None,min(8,os.cpu_count()))
 assert ret==0,ret
 return E,test
rng=np.random.default_rng(827)
tests=[]
for h,s in [('P',0),('W',0),('D',1/64),('D',-1/64)]:
 for tau in [.52,.8]:
  g=rng.normal(0,.001,(9,4,3))
  est=solve(g,tau,h,s,32,True)[1];ref=tensor(g,tau,h,s,2,True,32)
  tests.append([h,s,tau,float(abs(est-ref).max())])
  assert tests[-1][-1]<1e-13,tests[-1]
atomic(folder/'test.json',serial(tests));print(tests,flush=True)
assert psutil.virtual_memory().available>4*1024**3
for R in cfg['Re']:
 path=folder/f'D{R}.json'
 if path.exists():continue
 start=stamp();tick=time.time()
 g=initial('mix_05',64,1/64)
 E,_=solve(g,.5+3/R,'D',1/64,4096)
 old=json.loads(Path(f'data/raw/mix_05-D-64-64-{R}.json').read_text())
 assert old['status']=='ok' and abs(E[:,0].max()-old['eps_max'][0])<1e-10
 rec=dict(Re=R,start=start,end=stamp(),seconds=time.time()-tick,E=E.max(0).tolist(),peak=(E.argmax(0)+1).tolist(),baseline=old['eps_max'][:2],source=digest(src),memoryKiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic(path,serial(rec));np.save(folder/f'D{R}.npy',E);archive();print(rec,flush=True)

