from gates import tensor,X
import scipy.sparse as sp
build()
def separate(g,h,s,tau):
 nx,ny=g.shape[1:];dest,add=links(nx,ny,h,s)
 L,Q,_=X.build(nx,ny,tau)
 inv=np.argsort(dest.ravel())
 A=L[inv];B=Q[inv];b=add.ravel()[inv]
 u=X.to_vec(g);n=len(u);v=np.outer(u,u);w=np.multiply.outer(u,v)
 def leg(t,axis):
  return np.moveaxis((A@np.moveaxis(t,axis,0).reshape(n,-1)).reshape(t.shape),0,axis)
 def tri(t):return t+t.transpose(1,2,0)+t.transpose(2,0,1)
 hist=[]
 for _ in range(12):
  f=A@u+B@v.ravel()
  ab=A@(B@w.reshape(n*n,n)).T
  j=leg(leg(v,0),1)+ab+ab.T
  w=leg(leg(leg(w,0),1),2)+tri(np.multiply.outer(b,j))+tri(np.multiply.outer(np.outer(b,b),f))+np.einsum('i,j,k->ijk',b,b,b)
  v=j+np.outer(b,f)+np.outer(f,b)+np.outer(b,b)
  u=f+b;hist.append(u)
 return np.array(hist)
rows=[]
for n,m in [(3,3),(4,3)]:
 for h,s in [('P',0),('W',0),('D',1/64),('D',-1/64)]:
  for f in ['mix_05','rest']:
   g=M.initial_state(jobs.FAMILY['mix_05'][1],dict(Nx=n,Ny=m,u_ini=1/64)) if f=='mix_05' else np.zeros((9,n,m))
   tau=.55
   ref=tensor(g,tau,h,s,3,True,12);ind=separate(g,h,s,tau)
   a=state(g);js=[]
   for i in range(12):
    evolve(a,*links(n,m,h,s),tau,1);js.append(a.reshape(-1,13)[:,1:4].sum(1))
   e=float(abs(ref-ind).max());gap=float(abs(ref-js).max())
   assert e<1e-13 and (s!=0 or gap<1e-13)
   rows.append(dict(nx=n,ny=m,h=h,s=s,field=f,error=e,joint_gap=gap))
   atomic(folder/'lift.json',serial(rows))
print('K3',len(rows),max(x['error'] for x in rows),max(x['joint_gap'] for x in rows))

