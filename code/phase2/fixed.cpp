// Exact physical-state K=2 lift. Y = l l^T + sum_j sym(H_j, A^j b).
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdio>
using namespace std;
constexpr int X[]={0,1,0,-1,0,1,-1,-1,1},Y[]={0,0,1,0,-1,1,1,-1,-1};
constexpr double W[]={4./9,1./9,1./9,1./9,1./9,1./36,1./36,1./36,1./36};
extern "C" int solve(int V,int T,double tau,double U,double *g,int *dst,double *inc,double *err,double *test,int threads){
 int n=9*V,S=(T+15)/8*8;double w=1/tau;
 vector<double>b(n),p(n),p1(n),bx(V*S),by(V*S),l(g,g+n),l1(n),z(l),z1(n),r(l),r1(n);
 for(int m=0;m<n;m++)b[dst[m]]=inc[m];
 p=b;
 for(int j=0;j<T;j++){
  for(int i=0;i<V;i++){
   double a=0,x=0,y=0;
   for(int k=0;k<9;k++){double v=p[9*i+k];a+=v;x+=X[k]*v;y+=Y[k]*v;}
   bx[i*S+T-1-j]=x;by[i*S+T-1-j]=y;
   for(int k=0;k<9;k++){int m=9*i+k;p1[dst[m]]=p[m]+w*(W[k]*(a+3*(X[k]*x+Y[k]*y))-p[m]);}
  }
  p.swap(p1);
 }
 vector<double>H(n*S),G(n*S);
 for(int t=0;t<T;t++){
  double e1=0,e2=0;
  #pragma omp parallel for num_threads(threads) reduction(+:e1,e2) schedule(static)
  for(int i=0;i<V;i++){
   double *f=H.data()+9*i*S,*B=bx.data()+i*S+T-t,*C=by.data()+i*S+T-t;
   double *d[9];
   for(int k=0;k<9;k++)d[k]=G.data()+dst[9*i+k]*S;
   double xx=0,xy=0,yy=0;
   #pragma omp simd reduction(+:xx,xy,yy)
   for(int j=0;j<t;j++){
    double a=f[j],b1=f[S+j],c=f[2*S+j],d1=f[3*S+j],e=f[4*S+j],h=f[5*S+j],k=f[6*S+j],m=f[7*S+j],o=f[8*S+j];
    double x=b1-d1+h-k-m+o,y=c-e+h+k-m-o,rho=a+b1+c+d1+e+h+k+m+o;
    xx+=2*B[j]*x;yy+=2*C[j]*y;xy+=B[j]*y+C[j]*x;
    double u=w*x/3,v=w*y/3,q=w*rho/9,s=1-w;
    d[0][j]=s*a+4*q;d[1][j]=s*b1+q+u;d[2][j]=s*c+q+v;d[3][j]=s*d1+q-u;d[4][j]=s*e+q-v;
    d[5][j]=s*h+.25*(q+u+v);d[6][j]=s*k+.25*(q-u+v);d[7][j]=s*m+.25*(q-u-v);d[8][j]=s*o+.25*(q+u-v);
   }
   auto step=[&](vector<double>&a,vector<double>&out,int mode){
    double rho=0,x=0,y=0;
    for(int k=0;k<9;k++){double v=a[9*i+k];rho+=v;x+=X[k]*v;y+=Y[k]*v;}
    if(mode==1){xx+=x*x;xy+=x*y;yy+=y*y;}
    if(mode==0){xx=x*x;xy=x*y;yy=y*y;}
    double u=0,v=0;
    for(int k=0;k<9;k++){
     int m=9*i+k,D=dst[m];
     double eq=rho+3*(X[k]*x+Y[k]*y);
     if(mode!=1)eq+=4.5*(X[k]*X[k]*xx+2*X[k]*Y[k]*xy+Y[k]*Y[k]*yy)-1.5*(xx+yy);
     out[D]=a[m]+w*(W[k]*eq-a[m])+b[D];
     if(mode==2)d[k][t]=out[D]-l1[D];
    }
   };
   step(l,l1,1);step(z,z1,2);step(r,r1,0);
  }
  H.swap(G);l.swap(l1);z.swap(z1);r.swap(r1);
  for(int i=0;i<V;i++){
   double x=0,y=0,u=0,v=0;
   for(int k=0;k<9;k++){
    int m=9*i+k;
    x+=X[k]*(l[m]-r[m]);y+=Y[k]*(l[m]-r[m]);
    u+=X[k]*(z[m]-r[m]);v+=Y[k]*(z[m]-r[m]);
    if(test)test[t*n+m]=z[m];
   }
   e1+=sqrt(x*x+y*y);e2+=sqrt(u*u+v*v);
  }
  err[2*t]=e1/(V*U);err[2*t+1]=e2/(V*U);
  if(!isfinite(e1+e2))return t+1;
 }
 return 0;
}
