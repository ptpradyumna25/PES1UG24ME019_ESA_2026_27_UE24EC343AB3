import psutil
assert psutil.virtual_memory().available>8*1024**3
src=Path('phase2/fixed.cpp').read_text().replace('double','long double').replace('./9',' .L/9').replace('./36',' .L/36').replace('4 .L','4.L').replace('1 .L','1.L')
Path('hp.cpp').write_text(src)
subprocess.run(['g++',*flags,'-fopenmp','hp.cpp','-o','hp.so'],check=True)
L=np.longdouble;fn=ct.CDLL('/content/hp.so').solve
assert np.finfo(L).nmant+1==64
fn.argtypes=[ct.c_int,ct.c_int,ct.c_longdouble,ct.c_longdouble]+[ct.c_void_p]*5+[ct.c_int]
n=64;U=L(1)/n;pi=np.arccos(L(-1));t=2*pi*np.arange(n,dtype=L)/n-pi
x,y=np.meshgrid(t,t,indexing='ij')
u=np.sin(x)*np.cos(y)+np.sin(2*x)*np.cos(2*y)/2;v=-np.cos(x)*np.sin(y)-np.cos(2*x)*np.sin(2*y)/2
norm=np.sqrt(u*u+v*v).max();u=u/norm*U;v=v/norm*U
proj=u[:,:,None]*M.E[:,0]+v[:,:,None]*M.E[:,1]
g=np.ascontiguousarray(np.array([16,4,4,4,4,1,1,1,1],L)/36*(3*proj+(9*proj**2-3*(u*u+v*v)[:,:,None])/2))
dst,b=links(n,n,'D',float(U));b=np.sign(b).astype(L)*U/6
E=np.empty((4096,2),L)
def exact(x):return ct.c_longdouble.from_buffer_copy(np.array([x],dtype=L).tobytes())
tau=L(1)/2+L(3)/186
start=stamp()
assert fn(n*n,4096,exact(tau),exact(U),g.ctypes.data,dst.ctypes.data,b.ctypes.data,E.ctypes.data,None,8)==0
old=json.loads(Path('phase2/fixb/D186.json').read_text())['E']
a=E.max(0);diff=abs(a-old)
rec=dict(start=start,end=stamp(),tau=str(tau),extended=list(map(str,a)),baseline=old,difference=list(map(str,diff)),sign=bool(a[1]>a[0]),src=digest('hp.cpp'))
atomic(folder/'hp.json',serial(rec));atomic(folder/'hp.cpp',src.encode());print(rec)
assert rec['sign'] and max(diff)<1e-9

