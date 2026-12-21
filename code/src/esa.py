"""Shifted incompressible LBE, with link scattering and joint-degree lift."""
import ctypes as ct, hashlib, subprocess, json, time, os, datetime
from pathlib import Path
import numpy as np
from clbm import jobs,model as M
root=Path(__file__).parent
flags=['-std=c++17','-O3','-march=native','-ffp-contract=off','-fno-math-errno','-fPIC','-shared']
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(path):return sha(Path(path).read_bytes())
code=sha(b''.join(p.read_bytes() for p in [root/'advance.cpp',Path(__file__),root/'clbm/model.py',root/'clbm/jobs.py']))
def build():
    subprocess.run(['g++',*flags,str(root/'advance.cpp'),'-o',str(root/'advance.so')],check=True)
def links(nx,ny,bc,d):
    assert bc in ('P','W','D') and (d==0 or bc=='D')
    x,y,m=np.indices((nx,ny,9))
    ex,ey=M.E[m].transpose(3,0,1,2)
    a,b=x+ex,y+ey
    hit=((a<0)|(a>=nx)|(b<0)|(b>=ny))&(bc!='P')
    opp=np.array([0,3,4,1,2,7,8,5,6])
    dest=np.where(hit,(x*ny+y)*9+opp[m],(a%nx*ny+b%ny)*9+m)
    # Top priority for the two shared corner links. Both diagonals on each top site.
    add=np.where(hit&(b==ny),-6*M.W[m]*ex*d,0.)
    return np.ascontiguousarray(dest,np.int32),np.ascontiguousarray(add,float)
def initial(f,n,U):
    if f=='rest':return np.zeros((9,n,n))
    if f!='smooth':return M.initial_state(jobs.FAMILY[f][1],dict(Nx=n,Ny=n,u_ini=U))
    x,y=np.meshgrid(np.pi*(np.arange(n)+.5)/n,np.pi*(np.arange(n)+.5)/n,indexing='ij')
    u=np.sin(x)**2*np.sin(2*y)+.4*np.sin(2*x)**2*np.sin(4*y)
    v=-np.sin(y)**2*np.sin(2*x)-.4*np.sin(2*y)**2*np.sin(4*x)
    scale=U/np.hypot(u,v).max()
    return M.equilibrium(x*0,u*scale,v*scale)
def state(g,N=12):
    assert N in (0,12)
    a=np.zeros((*g.shape[1:],9,N+1))
    a[:,:,:,:min(N+1,2)]=np.moveaxis(g,0,2)[...,None]
    return a
def evolve(a,dst,b,tau,T):
    nx,ny,_,K=a.shape
    assert K in (1,13) and dst.shape==b.shape==a.shape[:3] and tau>.5
    log=np.zeros((T+1,7+K))
    lib=ct.CDLL(str(root/'advance.so'))
    fn=lib.advance;fn.argtypes=[ct.c_int]*3+[ct.c_double]+[ct.c_void_p]*4
    assert all(p.flags.c_contiguous for p in (a,dst,b,log)) and a.dtype==b.dtype==np.float64 and dst.dtype==np.int32
    bad=fn(K-1,nx*ny,T,tau,a.ctypes.data,dst.ctypes.data,b.ctypes.data,log.ctypes.data)
    if bad:raise FloatingPointError(('direct' if bad<0 else 'series',abs(bad)-1))
    assert np.isfinite(log).all() and np.isfinite(a).all()
    return log
def snapshot(a,U):
    vel=np.einsum('xymk,md->kxyd',a,M.E)
    err=vel[1:].cumsum(axis=0)-vel[0]
    return dict(velocity=vel[0]/U,error=np.linalg.norm(err,axis=-1)/U,term=np.linalg.norm(vel[1:],axis=-1)/U,
                dot12=(vel[2]*(vel[1]-vel[0])).sum(-1)/U**2)
def diagnostic(z,U,n):
    mass=z[:,0]-z[0,0]
    imbalance=np.diff(z[:,1:3],axis=0)-z[:-1,5:7]
    return dict(max_mass=float(abs(mass).max()),mass_fraction=float(abs(mass).max()/n**2),
                max_momentum_residual=float(abs(imbalance).max()),max_density=float(z[:,3].max()),max_speed=float(np.sqrt(z[:,4].max())))
def spec(q):
    f,h,n,inv,r=q;U=1/inv
    p=M.params_free(r,n,U)
    return dict(**p,bc=h,flow=f,d=U if h=='D' else 0,nu=U*n/r,Ma=np.sqrt(3.)*U,
                L=n,Nmax=12,degree='joint',norm='rest' if f=='rest' else 'max',precision='float64',corner='lid',engine=code)
def stamp():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5.5))).isoformat()
def jobid(q):return '-'.join(map(str,q))
def serial(d):return json.dumps(d,sort_keys=True,allow_nan=False).encode()
def atomic(p,blob):
    tmp=p.with_suffix('.part');tmp.write_bytes(blob);tmp.replace(p)
def valid(p,s):
    try:
        d=json.loads(p.read_bytes());check=d.pop('checksum')
        return d['params']==s and check==sha(serial(d)) and d['status']=='ok' and all(digest(k)==v for k,v in d['files'].items())
    except (OSError,KeyError,ValueError,TypeError):return False
def run(q):
    start=stamp();c=time.perf_counter();f,h,n,inv,r=q;U=1/inv
    name=jobid(q);s=spec(q);path=Path('data/raw/'+name+'.json')
    if valid(path,s):return name+' cached'
    T=s['T'];a=state(initial(f,n,U));dst,b=links(n,n,h,s['d'])
    logs=[];maps={};stat='ok';fail=None;files={};last=0
    for end in [T//16,T//4,T//2,T]:
        try:z=evolve(a,dst,b,s['tau'],end-last)
        except FloatingPointError as e:
            stat,step=e.args[0];fail=last+step;break
        logs.append(z if last==0 else z[1:])
        if last:
            logs[-2][-1,5:7]=z[0,5:7]
        last=end
        if n==64 and inv==64 and r in [50,100,119,141,168,200,283,400,800,3200] and f in ['mix_05','smooth','rest']:
            for k,v in snapshot(a,U).items():maps[k+str(end)]=v
    d=dict(id=name,params=s,parameter_hash=sha(serial(s)),start=start,chunk=os.environ.get('JOB'),files=files)
    if logs:
        z=np.concatenate(logs)
        err=z[1:,8:]/(n*n*U)
        diag=diagnostic(z,U,n);d['diagnostics']=diag
        if diag['max_density']>.1 or diag['max_speed']>.15:
            stat='direct';fail=int(np.where((z[:,3]>.1)|(z[:,4]>.15**2))[0][0])
        if diag['mass_fraction']>=1e-10 or diag['max_momentum_residual']>=1e-10*n*n:
            stat='conservation';fail=int(np.argmax(abs(z[:,0]-z[0,0])))
        if stat=='ok':
            d.update(eps_max=err.max(0).tolist(),argmax=(err.argmax(0)+1).tolist(),eps_mean=err.mean(0).tolist(),
              eps_end=err[-1].tolist(),eps_late=err[T//2-1:].max(0).tolist(),eps_early=err[:T//16].max(0).tolist())
        # All maxima evaluated before reducing the stored diagnostic cadence.
        idx=np.unique(np.r_[np.arange(0,len(z),max(1,T//128)),len(z)-1])
        d['trace']=np.column_stack([idx,z[idx,:8],z[idx,8:]/(n*n*U)]).tolist()
        if maps:
            import io
            buf=io.BytesIO();np.savez_compressed(buf,**maps,history=z)
            target=Path('data/spatial/'+name+'.npz');atomic(target,buf.getvalue());files[str(target)]=digest(target)
    d.update(status=stat,fail=fail,end=stamp(),seconds=time.perf_counter()-c)
    d['checksum']=sha(serial(d));atomic(path,serial(d))
    return name+' '+stat
