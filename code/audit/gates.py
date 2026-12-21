from esa import *
from clbm import explicit as X
import scipy.sparse as sp,itertools,resource,sys
def save(file,d):atomic(Path('data/validation/'+file+'.json'),serial(d))
def tensor(g,tau,h,s,K,fixed=False,T=5):
    """Independent site-ordered collision matrices. Eulerian wall rule by destination loop.
    Tensor factors of arity 0,1,2 for fixed forcing, 1,2 for augmented."""
    nx,ny=g.shape[1:];A,B,perm=X.build(nx,ny,tau)
    u=X.to_vec(g);n=len(u);lid=np.zeros(n)
    if h!='P':
        for j in range(n):
            i,m=divmod(j,9);x,y=divmod(i,ny);ex,ey=X.E[m]
            if not (0<=x+ex<nx and 0<=y+ey<ny):
                perm[j]=9*i+X.E.index((-ex,-ey))
                if y+ey==ny:lid[perm[j]]=-ex/6.
    A=A[np.argsort(perm)];B=B[np.argsort(perm)]
    d=n+int(not fixed)
    if not fixed:
        A=sp.bmat([[A,sp.csr_matrix(lid[:,None])],[None,sp.eye(1)]],format='csr')
        v=B.tocoo()
        B=sp.csr_matrix((v.data,(v.row,v.col+v.col//n)),shape=(d,d*d))
        u=np.r_[u,s]
    terms={1:A,2:B}
    if fixed:terms[0]=sp.csr_matrix((s*lid)[:,None])
    Y=[np.array(1.)]
    for k in range(K):Y.append(np.multiply.outer(Y[-1],u))
    out=[]
    for _ in range(T):
        new=[np.array(1.)]
        for k in range(1,K+1):
            z=np.zeros([d]*k)
            for seq in itertools.product(terms,repeat=k):
                if sum(seq)>K:continue
                a=Y[sum(seq)]
                # Contract arity two first to bound intermediate memory.
                # Y is symmetric, symmetrise implicitly by retaining all placements.
                order=sorted(range(k),key=lambda i:-seq[i])
                for i in order:
                    p=seq[i];a=np.moveaxis((terms[p]@a.reshape(d**p,-1)).reshape((d,)+a.shape[p:]),0,-1)
                z+=a.transpose(np.argsort(order))
            new.append(z)
        Y=new;out.append(Y[1][:n].copy())
    return np.array(out)
def check():
    rng=np.random.default_rng(227)
    rows=[]
    for nx,ny,tau in [(3,3,.55),(4,3,.8)]:
        for h,d,flow in [('P',0.,'random'),('W',0.,'mix'),('D',0.,'random'),('D',1/64,'rest'),('D',-1/64,'random'),('D',1/64,'mix')]:
            g={'random':rng.normal(0,.003,(9,nx,ny)),'rest':np.zeros((9,nx,ny)),
               'mix':M.initial_state(jobs.FAMILY['mix_05'][1],dict(Nx=nx,Ny=ny,u_ini=1/64))}[flow]
            l,b=links(nx,ny,h,d);a=state(g);rec=[]
            for _ in range(5):
                evolve(a,l,b,tau,1)
                rec.append(a.reshape(-1,13).copy())
            rec=np.array(rec)
            for K in [1,2,3]:
                actual=rec[:,:,1:K+1].sum(2)
                exact=tensor(g,tau,h,d,K)
                fixed=tensor(g,tau,h,d,K,True) if d else exact
                delta=exact-actual
                rows.append(dict(nx=nx,ny=ny,tau=tau,bc=h,d=d,flow=flow,K=K,
                    pop=abs(delta).max(1).tolist(),velocity=abs(delta.reshape(5,-1,9)@M.E).max((1,2)).tolist(),
                    truncation=abs(actual-rec[:,:,0]).max(1).tolist(),fixed_gap=abs(fixed-exact).max(1).tolist()))
    save('tensor',rows)
    assert all(max(r['pop']+r['velocity'])<1e-13 and max(r['truncation'])>1e-10 for r in rows)
def steady():
    n=129;U=.04;tau=.5+3*U*n/100
    a=state(initial('rest',n,U),0);dest,b=links(n,n,'D',U)
    old=np.zeros((n,n,2));hits=0;res=[];t0=time.perf_counter()
    for i in range(1,301):
        z=evolve(a,dest,b,tau,1000);v=a[...,0]@M.E/U
        change=np.linalg.norm(v-old)/np.linalg.norm(v)
        hits=hits+1 if change<1e-8 else 0
        res.append([1000*i,change,z[-1,0],z[:,3].max(),np.sqrt(z[:,4].max())]);old=v
        if hits>=4:break
    x=[0,.0625,.0703,.0781,.0938,.1563,.2266,.2344,.5,.8047,.8594,.9063,.9453,.9531,.9609,.9688,1]
    w=[0,.09233,.10091,.10890,.12317,.16077,.17507,.17527,.05454,-.24533,-.22445,-.16914,-.10313,-.08864,-.07391,-.05906,0]
    y=[0,.0547,.0625,.0703,.1016,.1719,.2813,.4531,.5,.6172,.7344,.8516,.9531,.9609,.9688,.9766,1]
    u=[0,-.03717,-.04192,-.04775,-.06434,-.10150,-.15662,-.21090,-.20581,-.13641,.00332,.23151,.68717,.73722,.78871,.84123,1]
    grid=np.r_[0,(np.arange(n)+.5)/n,1]
    result=dict(res=res,seconds=time.perf_counter()-t0,n=n,U=U,tau=tau,grid=grid.tolist())
    for k,coords,ref,profile in [('u',y,u,np.r_[0,v[n//2,:,0],1]),('v',x,w,np.r_[0,v[:,n//2,1],0])]:
        calc=np.interp(coords,grid,profile);err=abs(calc-ref)
        result[k]=dict(coord=coords,ref=ref,profile=profile.tolist(),calc=calc.tolist(),max=err.max(),mean=err.mean(),rms=np.sqrt(np.mean(err**2)))
    save('ghia',result)
    assert hits>=4 and all(result[k]['max']<.025 and result[k]['rms']<.012 for k in ['u','v'])
def pilot():
    results=[]
    for n,h in [(64,'P'),(64,'D'),(128,'W'),(32,'D')]:
        a=state(initial('mix_05',n,1/64));dest,b=links(n,n,h,1/64 if h=='D' else 0)
        t=time.perf_counter();z=evolve(a,dest,b,.5+3*n/64/119,64*n if n==64 else 512)
        results.append(dict(n=n,h=h,steps=len(z)-1,seconds=time.perf_counter()-t,rss=resource.getrusage(0).ru_maxrss,
                errors=(z[1:,8:].max(0)*64/n**2).tolist(),**diagnostic(z,1/64,n)))
    save('speed',results)
    np.testing.assert_allclose(results[0]['errors'],json.loads(Path('data/validation/legacy119.json').read_bytes())['r']['eps_max'],rtol=1e-7,atol=1e-9)
if __name__=='__main__':
    import concurrent.futures,traceback
    build()
    with concurrent.futures.ProcessPoolExecutor(3) as pool:
        fut=[pool.submit(fn) for fn in (pilot,check,steady)]
        for fn,r in zip(('speed','tensor','ghia'),fut):
            try:r.result()
            except Exception:Path('logs/tests/'+fn+'.err').write_text(traceback.format_exc())
