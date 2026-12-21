"""Adjacent-grid inference. No skipping failed points and no interpolants."""
import numpy as np
from clbm.analysis import EPS_FLOOR,MARGINAL_RATIO
primary=['T12','first','all','gamma5','tail']
def record(R,v):
    R=list(map(float,R));v=np.asarray(v)
    valid=np.flatnonzero(np.isfinite(v))
    info=dict(kind='no valid data',crossings=[],persistent=None,marginal=False,
              gaps=[r for r,a in zip(R,v) if not np.isfinite(a)],lo=None,hi=None)
    if not len(valid):return info
    i,j=valid[0],valid[-1]
    above=v[i]>0
    cr=[[R[k],R[k+1]] for k in range(len(R)-1) if v[k]<=0<v[k+1]]
    info.update(crossings=cr,start_above=bool(above),coverage=[R[i],R[j]],multiple=len(cr)>1,
      marginal=bool(above or len(cr)>1 or (cr and np.nanmax(v[R.index(cr[0][1]):])<np.log(MARGINAL_RATIO))),
      nonpersistent=bool(cr and np.any(v[R.index(cr[0][1]):]<=0)))
    if cr and v[-1]>0 and np.isfinite(v[R.index(cr[-1][1]):]).all():info['persistent']=cr[-1]
    if (np.diff(valid)>1).any():info.update(kind='insufficient coverage')
    elif cr:info.update(kind='finite',lo=cr[0][0],hi=cr[0][1])
    elif above and v[j]>0:info.update(kind='below',hi=R[i])
    elif j!=len(R)-1 or above:info.update(kind='insufficient coverage')
    else:info.update(kind='above',lo=R[j])
    return info
def summarise(R,E):
    assert all(a<b for a,b in zip(R,R[1:]))
    E=np.array(E,float)
    assert E.shape==(len(R),12)
    L=np.log(np.where(np.isfinite(E)&(E>=EPS_FLOOR),E,np.nan))
    V={'p'+str(i+1):v for i,v in enumerate(np.diff(L,axis=1).T)}
    fit={}
    for key,a,b in [('gamma5',0,5),('tail',7,12),('gamma12',0,12)]:
        W=L[:,a:b];x=np.arange(b-a)-(b-a-1)/2
        V[key]=W@x/(x@x)
        fit[key]=np.sqrt(np.mean((W-W.mean(1,keepdims=True)-V[key][:,None]*x)**2,axis=1))
    t={k:record(R,v) for k,v in V.items()}
    pairs=[t['p'+str(j)] for j in range(1,5)]
    t['T12']=t['p1'].copy()
    t['first']=record(R,np.max(np.diff(L[:,:5]),axis=1))
    t['all']=record(R,np.min(np.diff(L[:,:5]),axis=1))
    if any(p['kind'] in ['no valid data','insufficient coverage'] for p in pairs):
        for k in ['first','all']:t[k].update(kind='insufficient coverage',lo=None,hi=None)
    else:
        def assign(k,p,key):
            lo,hi=p[key][0] if key=='crossings' else p[key]
            t[k].update(kind='finite',lo=lo,hi=hi,driver=pairs.index(p)+1,marginal=p['marginal'])
        finite=[p for p in pairs if p['kind']=='finite']
        if any(p['kind']=='below' for p in pairs):t['first'].update(kind='below',lo=None,hi=R[0])
        elif finite:assign('first',min(finite,key=lambda p:p['hi']),'crossings')
        if any(p['kind']!='below' and p['persistent'] is None for p in pairs):
            t['all'].update(kind='above',lo=R[-1],hi=None)
        elif finite:assign('all',max(finite,key=lambda p:p['persistent'][1]),'persistent')
    opt=[int(np.nanargmin(v)+1) if np.isfinite(v).any() else None for v in L]
    return t,V,fit,opt
def shift(a,b):
    res={}
    for k,i,j in [('lower','hi','lo'),('upper','lo','hi')]:
        x,y=a[i],b[j]
        res[k]=None if x is None or y is None else [y-x,100*(y/x-1)]
    lo,hi=res.values()
    res['direction']='up' if lo and lo[0]>=0 else 'down' if hi and hi[0]<=0 else 'unresolved'
    return res
def rows_for_plot(R,E):
    a=np.asarray(E)
    assert len(set(R))==len(R) and a.shape==(len(R),12)
    return [[r,j+1,float(v)] for r,row in zip(R,E) for j,v in enumerate(row)]
