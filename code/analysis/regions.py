"""Spatial decomposition on the matched lattice, with mirrored Dirichlet ghosts."""
from process import read,table,write
from esa import *
def gradient(v,bc):
    # axes x then y. derivatives with respect to x/L and y/L
    n=v.shape[0];g=[]
    for j in range(2):
        left=np.roll(v,1,j);right=np.roll(v,-1,j)
        if bc!='P':
            l=[slice(None)]*2;l[j]=0;left[tuple(l)]=-v[tuple(l)]
            l[j]=-1;right[tuple(l)]=-v[tuple(l)]
            if j==1 and bc=='D':right[:,-1,0]+=2
        g.append(n*(right-left)/2)
    return np.array(g)
def mismatch(n=64):
    # analytic trace of legacy phase X=-pi+2pi(x-1/2)/L, same for Y
    def field(x,y):
        a,b=[-np.pi+2*np.pi*(z-.5)/n for z in (x,y)]
        return np.array([np.sin(a)*np.cos(b)+.5*np.sin(2*a)*np.cos(2*b),
                -np.cos(a)*np.sin(b)-.5*np.cos(2*a)*np.sin(2*b)])
    p=np.arange(n)+.5
    m=np.linalg.norm(field(*np.meshgrid(p,p)),axis=0).max()
    traces={}
    for k,z in dict(left=(0,p),right=(n,p),bottom=(p,0),top=(p,n)).items():
        u=field(*z)/m
        j=int(k in ['bottom','top'])
        traces[k]=dict(max_normal=abs(u[j]).max(),max_tangent=abs(u[1-j]).max(),rms_tangent=np.mean(u[1-j]**2)**.5,
            rms_driven=np.mean((u[1-j]-int(k=='top'))**2)**.5)
    return traces
def main():
    results=[];summ=[]
    for path in sorted(Path('data/spatial').glob('*.npz')):
        d=read('data/raw/'+path.stem+'.json')
        assert digest(path)==d['files'][str(path)]
        if d['status']!='ok':continue
        s=d['params'];n=s['Nx'];T=s['T'];h=s['bc'];U=s['u_ini']
        x,y=np.indices((n,n));side=np.minimum(x,n-1-x)<n//16;top=y>=n-n//16;bottom=y<n//16
        R={'corners':side&(top|bottom),'lid':top&~side,'wall':(side&~top&~bottom)|(bottom&~side),'core':~(side|top|bottom)}
        assert np.all(sum(v.astype(int) for v in R.values())==1)
        with np.load(path) as z:
            history=z['history']
            np.testing.assert_allclose(history[1:,8:].max(0)/(n*n*U),d['eps_max'],rtol=1e-13)
            for t in [T//16,T//4,T//2,T]:
                v=z['velocity'+str(t)];e=z['error'+str(t)];a=z['term'+str(t)]
                np.testing.assert_allclose(e.mean((1,2)),history[t,8:]/(n*n*U),atol=1e-13,rtol=2e-12)
                dv=gradient(v,h)
                shear=dv[0,:,:,1]+dv[1,:,:,0];vort=dv[0,:,:,1]-dv[1,:,:,0]
                norm=np.sqrt((dv*dv).sum((0,3)))
                dot=z['dot12'+str(t)]
                # local cancellation of residual and second term in Euclidean norm
                gain=e[0]+a[1]-e[1]
                assert gain.min()>-1e-10
                np.testing.assert_allclose(e[0]**2+a[1]**2+2*dot,e[1]**2,atol=1e-11,rtol=1e-11)
                base=dict(run=d['id'],flow=s['flow'],bc=h,Re=s['Re'],step=t)
                summ.append(dict(**base,speed=np.linalg.norm(v,axis=-1).mean(),energy=(v*v).sum()/2/n**2,
                 gradient=norm.mean(),abs_shear=abs(shear).mean(),abs_vorticity=abs(vort).mean(),
                 cancellation=gain.mean(),negative_fraction=(dot<0).mean(),projection=dot.mean(),
                 mean1=e[0].mean(),mean2=e[1].mean(),second=a[1].mean(),tail=e[-1].mean()))
                for band,mask in R.items():
                    for k in range(12):
                        results.append(dict(**base,region=band,sites=int(mask.sum()),order=k+1,mean=e[k,mask].mean(),
                        share=e[k,mask].sum()/e[k].sum() if e[k].sum() else None,term=a[k,mask].mean(),gradient=norm[mask].mean(),
                        abs_vorticity=abs(vort[mask]).mean(),abs_shear=abs(shear[mask]).mean()))
    table('data/derived/regions.csv',results);table('data/derived/snapshots.csv',summ)
    write('data/derived/walltrace.json',mismatch())
if __name__=='__main__':main()
