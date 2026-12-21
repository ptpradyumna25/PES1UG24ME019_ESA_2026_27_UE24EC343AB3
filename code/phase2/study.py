from concurrent.futures import ProcessPoolExecutor,as_completed
from metrics import summarise,primary
import resource,shutil
src='phase2/study.cpp'
subprocess.run(['g++',*flags,src,'-o','study.so'],check=True)
fn=ct.CDLL('/content/study.so').study
fn.argtypes=[ct.c_int,ct.c_int,ct.c_double]+[ct.c_void_p]*8+[ct.c_int]
def zones(n):
 x,y=np.indices((n,n));groups=[]
 for w in (n//32,n//16,n//8):
  side=(x<w)|(x>=n-w);top=y>=n-w;low=y<w
  groups.append(np.where(side&(top|low),1,np.where(top,0,np.where(side|low,2,3))))
 reg=np.ascontiguousarray(np.stack(groups,-1),np.int32)
 return reg,np.stack([np.bincount(g.ravel(),minlength=4) for g in groups])
def schedule(T,r):
 t=np.arange(T+r,dtype=float)
 return np.ones(T) if not r else .5*(1-np.cos(np.pi*np.minimum(t/r,1.)))
def engine(g,tau,dst,b,R,stride):
 n=g.shape[1];t=len(R);a=state(g);reg,size=zones(n)
 z=np.zeros((t+1,20));stats=np.zeros((t+1,4,12));Z=np.zeros((t//stride,3,4,12,3))
 args=[a,dst,b,z,R,stats,reg,Z]
 assert all(w.flags.c_contiguous for w in args)
 bad=fn(n,t,tau,*[w.ctypes.data for w in args],stride)
 return bad,z,stats,Z,size,a
def tests():
 build();g=initial('mix_05',32,1/64);w,_=links(32,32,'W',0);l,b=links(32,32,'D',1/64)
 a=state(g);old=evolve(a,l,b,.57,128)
 bad,z,m,F,count,sa=engine(g,.57,l,b,schedule(128,0),8)
 assert not bad and np.array_equal(a,sa) and np.array_equal(z,old)
 ref=state(g);evolve(ref,w,b*0,.57,192)
 assert np.array_equal(ref,engine(g,.57,l,b*0,schedule(128,64),8)[-1])
 R=schedule(128,64);assert R[0]==0 and R[64]==1 and np.all(np.diff(R)>=0)
 ref=state(g)
 for v0 in R:evolve(ref,l,b*v0,.57,1)
 bad,z,m,F,count,sa=engine(g,.57,l,b,R,8)
 assert np.array_equal(ref,sa)
 rest=engine(g*0,.57,l,b,np.array([1.]),1)[1]
 assert abs(rest[1,1]-32/192)<1e-14
 checks=diagnostic(z,1/64,32);assert checks['mass_fraction']<1e-10 and checks['max_momentum_residual']<1e-10
 assert np.allclose(F[:,:,:,:,0].sum(2),z[8::8,None,8:],rtol=1e-12,atol=1e-15)
 atomic(folder/'gates.json',serial(dict(impulse=rest[1,1],exact=['zero','instant','ramp_steps'],ramp=checks)))
def design(label,r):
 h=label[-1] if label[-1] in 'PWD' else 'D'
 n=128 if label.startswith('scale') else 64
 inv=n;T=n*inv;U=1/inv;alpha={'a25':.25,'a50':.5,'a75':.75}.get(label,float(h=='D'))
 ramp={'slow':T//2,'fast':T//8}.get(label,0)
 return dict(label=label,n=n,T=T,U=U,h=h,alpha=alpha,ramp=ramp,Re_ref=r,Re_lid=alpha*r,nu=n*U/r,tau=.5+3*n*U/r,corner='rest' if label=='corner' else 'lid',phase=.5 if label.startswith('shift') else 0,engine=digest(src))
def calculate(q):
 label,r=q;key=label+'_'+str(r);p=folder/(key+'.json')
 par=design(label,r)
 if p.exists():
  prior=json.loads(p.read_bytes())
  assert prior['parameters']==par and prior['status']=='ok' and digest(folder/(key+'.npz'))==prior['arrays']
  return key
 t0=time.time();start=stamp();n,T,U,h,alpha,ramp=[par[k] for k in ('n','T','U','h','alpha','ramp')]
 g=initial('mix_05',n,U)
 if par['phase']:
  x,y=np.meshgrid(2*np.pi*(np.arange(n)+.5)/n-np.pi,2*np.pi*(np.arange(n)+.5)/n-np.pi,indexing='ij')
  u=np.sin(x)*np.cos(y)+.5*np.sin(2*x)*np.cos(2*y);v=-np.cos(x)*np.sin(y)-.5*np.cos(2*x)*np.sin(2*y)
  norm=np.hypot(u,v).max();g=M.equilibrium(x*0,U*u/norm,U*v/norm)
 dst,b=links(n,n,h,U*alpha)
 if label=='corner':b[[0,-1],-1,:]=0
 R=schedule(T,ramp);stride=T//16
 bad,z,m,F,count,a=engine(g,par['tau'],dst,b,R,stride)
 item=dict(parameters=par,parameter_hash=sha(serial(par)),start=start,status='ok',counts=count.tolist(),displacement=[U*alpha*R[:T].sum(),U*alpha*R.sum()],rms_initial=float(np.sqrt(z[0,7])/n/U))
 if bad:item.update(status='failed',bad=int(bad))
 else:
  d=diagnostic(z,U,n);item['diagnostics']=d
  if d['max_speed']>.15 or d['max_density']>.1 or d['mass_fraction']>=1e-10 or d['max_momentum_residual']>=1e-10*n*n:item['status']='screen'
  assert np.isfinite(F).all() and np.isfinite(m).all() and np.isfinite(z).all()
  err=z[1:,8:]/(n*n*U)
  assert np.allclose(F[:,:,:,:,0].sum(2),z[stride::stride,None,8:],rtol=1e-11,atol=1e-14)
  metrics3=dict(mean=err,rms=np.sqrt(m[1:,0])/(n*U),local=m[1:,1]/U,interior=m[1:,2]/(count[1,3]*U),strip=m[1:,3]/(count[1,0]*U))
  item['min_norm']=float(z[1:,7].min())
  if np.all(z[1:,7]>0):metrics3['relative']=np.sqrt(m[1:,0]/z[1:,7,None])
  def aggregate(a0):
   return dict({k:v[a0:a0+T].max(0).tolist() for k,v in metrics3.items()},average=err[a0:a0+T].mean(0).tolist())
  item['elapsed']=aggregate(0)
  if ramp:item['post']=aggregate(ramp)
  if label in 'PWD':
   base=Path(f'phase2/horizon/{h}{r}.json')
   if base.exists():
    orig=json.loads(base.read_bytes())['values']['4096']['eps_max']
    assert np.allclose(item['elapsed']['mean'],orig,atol=1e-14,rtol=1e-12)
  fn0=folder/(key+'.npz')
  with open(fn0.with_suffix('.part'),'wb') as stream:np.savez_compressed(stream,zones=F/U,errors=err[::1] if r in [33,34,100,177] else err[stride-1::stride],at=np.arange(stride,len(R)+1,stride))
  fn0.with_suffix('.part').replace(fn0);item['arrays']=digest(fn0)
 item.update(seconds=time.time()-t0,end=stamp(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic(p,serial(item));return key
def launch(cases):
 with ProcessPoolExecutor(6) as pool:
  for i,f in enumerate(as_completed([pool.submit(calculate,q) for q in cases])):
   f.result()
   if (i+1)%24==0:print(stamp(),i+1,flush=True);archive()
 archive()
tests()
grid=[10,15,20,25,30,32,33,34,35,38,42,50,59,71,84,100,110,119,121,125,130,135,141,150,155,160,165,168,171,174,177,180,186,195,200,220,238,250,283,336,400]
diff=[25,30,32,33,34,35,42,100,119,121,125,141,155,160,165,168,171,174,177,180,183,186,200,238,283]
labels=cfg['labels']
cases=[(a,r) for r in (diff if labels[0].startswith('scale') else grid) for a in labels]
rounds=[cases]
for iteration in range(4):
 atomic(folder/'rounds.json',serial(rounds))
 launch(cases)
 if iteration==3:break
 add=set()
 for label in set(labels)&set(['a25','a50','a75','slow','fast']):
  items=sorted((json.loads(p.read_bytes()) for p in folder.glob(label+'_*.json')),key=lambda q:q['parameters']['Re_ref'])
  if any(x['status']!='ok' for x in items):continue
  for mode in (['elapsed','post'] if label in ('slow','fast') else ['elapsed']):
   R=[x['parameters']['Re_ref'] for x in items]
   crit=summarise(R,[x[mode]['mean'] for x in items])[0]
   for metric in ['T12','tail']:
    lo,hi=crit[metric]['lo'],crit[metric]['hi']
    if lo and hi and hi-lo>4:add.add((label,int((lo+hi)//2)))
 if not add:break
 cases=sorted(add);rounds.append(cases)

