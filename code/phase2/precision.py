from concurrent.futures import ProcessPoolExecutor,as_completed
import platform
src='phase2/precision.cpp';so='/content/probe.so'
subprocess.run(['g++',*flags,src,'-o',so],check=True)
lib=ct.CDLL(so);L=np.longdouble;env=np.zeros(4,L)
bits=lib.arithmetic(ct.c_void_p(env.ctypes.data))
assert bits>53 and bits==np.finfo(L).nmant+1 and env[1]==L(2)**-60 and env[3]==0
atomic(folder/'arithmetic.json',serial(dict(mantissa=bits,eps=str(env[0]),increment=str(env[1]),maxexp=int(env[2]),mode=int(env[3]),flags=flags,source=digest(src),cpu=platform.machine(),compiler=subprocess.getoutput('g++ --version').splitlines()[0])))
def calc(q):
 N,h,R,c=q;T=N*64*c;name=h+str(R)+'_'+str(N)+'_'+str(c)
 p=folder/(name+'.json')
 if p.exists():return name
 tick=stamp();states=[];errs=[];ds=[];cond=[]
 for dtype,func in [(float,lib.low),(L,lib.high)]:
  out=np.zeros(12,dtype);snap=np.empty((16,N*N,13,2),dtype);d=np.zeros(4,dtype)
  code0=func(N,R,'PWD'.index(h),T,*[ct.c_void_p(x.ctypes.data) for x in (out,snap,d)])
  assert code0==0 and np.isfinite(snap).all() and np.all(d<[.1,.15,1e-10,N*N*1e-10]),(name,code0,d)
  states.append(snap.astype(L));errs.append(out.astype(L));ds.append(d.astype(float).tolist())
 def mag(x):return np.sqrt((x*x).sum(-1))
 def peak(x):return mag(x).max(axis=1).astype(float).tolist()
 lo,hi=states;cs=hi[:,:,1:].cumsum(2);cl=lo[:,:,1:].cumsum(2)
 num=mag(hi[:,:,1:]).sum(1).cumsum(1)
 den=mag(cs).sum(1)
 cond=(num/den).astype(float).tolist()
 old=Path('phase2/horizon/'+h+str(R)+'.json') if N==64 else Path(f'data/raw/mix_05-{h}-32-64-{R}.json')
 j=json.loads(old.read_text());base=np.array((j['values'][str(T)] if N==64 else j)['eps_max'],L)
 def logs(e):
  a=np.log(e)
  return np.r_[np.diff(a),a[7:]@np.arange(-2,3,dtype=L)/10]
 log=np.array([logs(b) for b in [base,*errs]])
 margin=abs(log[2]);dev=abs(log-log[2]).max(0)
 rec=dict(case=q,start=tick,end=stamp(),screens=ds,base=base.astype(float).tolist(),binary=errs[0].astype(float).tolist(),extended=list(map(str,errs[1])),logratios_then_tail=log.astype(float).tolist(),uncertain=np.where((margin<=10*dev)|(np.sign(log[0])!=np.sign(log[2])))[0].tolist(),absDeltaE=abs(base-errs[1]).astype(float).tolist(),velocityDelta=peak(hi-lo),velocityPeaks=peak(hi),partialDelta=peak(cs-cl),cancellation=cond,agreement=bool(np.allclose(errs[0],base,rtol=1e-7,atol=1e-11)))
 atomic(p,serial(rec));return name,rec['uncertain'],rec['agreement']
cases=[(64,h,r,1) for h,rs in dict(P=[121,125,174,177],W=[165,168,171],D=[25,33,34,35,100,141,177,180,186,400]).items() for r in rs]+[(64,'D',r,2) for r in [20,22]]+[(32,'D',r,1) for r in [42,50]]
with ProcessPoolExecutor(6) as pool:
 for f in as_completed([pool.submit(calc,q) for q in cases]):print(f.result(),flush=True);archive()

