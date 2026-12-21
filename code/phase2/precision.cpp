// Separate equilibrium contractions, direct link construction. No binary64 constants in extended path.
#include <cmath>
#include <algorithm>
#include <vector>
#include <limits>
#include <cfenv>
using namespace std;
extern "C" int arithmetic(long double *e){
 volatile long double a=1,b=ldexp(1.L,-60);
 e[0]=numeric_limits<long double>::epsilon();e[1]=(a+b)-a;
 e[2]=numeric_limits<long double>::max_exponent;e[3]=fegetround();
 return numeric_limits<long double>::digits;
}
template<typename F> int run(int N,int R,int bc,int T,F *E,F *shots,F *diag){
 const int V=N*N,K=13,X[]={0,1,0,-1,0,1,-1,-1,1},Y[]={0,0,1,0,-1,1,1,-1,-1},opp[]={0,3,4,1,2,7,8,5,6};
 F U=F(1)/64,pi=acos(F(-1)),w=1/(F(1)/2+3*N*U/R),peak=0;
 vector<F> a(V*9*K),b(a.size()),u(V),v(V),add(9*V);
 vector<int> dst(9*V);
 feclearexcept(FE_ALL_EXCEPT);
 for(int i=0;i<V;i++){
   F x=2*pi*(i/N)/N-pi,y=2*pi*(i%N)/N-pi;
   u[i]=sin(x)*cos(y)+sin(2*x)*cos(2*y)/2;
   v[i]=-cos(x)*sin(y)-cos(2*x)*sin(2*y)/2;
   peak=max(peak,sqrt(u[i]*u[i]+v[i]*v[i]));
 }
 for(int i=0;i<V;i++){
  F x=u[i]/peak*U,y=v[i]/peak*U;
  for(int q=0;q<9;q++){
   int j=9*i+q,xx=i/N+X[q],yy=i%N+Y[q];
   F e=x*X[q]+y*Y[q];
   a[j*K]=a[j*K+1]=(3*e+(9*e*e-3*(x*x+y*y))/2)*F(q==0?16:q<5?4:1)/36;
   bool wall=bc && (xx<0||yy<0||xx>=N||yy>=N);
   dst[j]=wall?9*i+opp[q]:9*(((xx+N)%N)*N+(yy+N)%N)+q;
   if(bc==2&&yy==N)add[j]=-U*X[q]/6;
  }
 }
 F m0=0,px=0,py=0;
 for(int t=0;t<=T;t++){
  F mass=0,mx=0,my=0,ix=0,iy=0,error[K]={};
  for(int i=0;i<V;i++){
   F x[K]={},y[K]={},r[K]={};
   for(int k=0;k<K;k++)for(int q=8;q>=0;q--){
    F f=a[(9*i+q)*K+k];r[k]+=f;x[k]+=X[q]*f;y[k]+=Y[q]*f;
   }
   mass+=r[0];mx+=x[0];my+=y[0];diag[0]=max(diag[0],abs(r[0]));diag[1]=max(diag[1],sqrt(x[0]*x[0]+y[0]*y[0]));
   F sx=0,sy=0;
   for(int k=0;k<K;k++){
    if(t && t%(T/16)==0){
     int z=2*(((t/(T/16)-1)*V+i)*K+k);shots[z]=x[k];shots[z+1]=y[k];
    }
    if(k){sx+=x[k];sy+=y[k];error[k]+=sqrt((sx-x[0])*(sx-x[0])+(sy-y[0])*(sy-y[0]));}
   }
   if(t==T)continue;
   F norm[K]={};norm[0]=x[0]*x[0]+y[0]*y[0];
   for(int k=2;k<K;k++)for(int p=1;p<k;p++)norm[k]+=x[p]*x[k-p]+y[p]*y[k-p];
   for(int q=0;q<9;q++){
    int j=i*9+q;F proj[K],wt=F(q==0?16:q<5?4:1)/36;
    for(int k=0;k<K;k++)proj[k]=x[k]*X[q]+y[k]*Y[q];
    for(int k=0;k<K;k++){
     F z=k?0:proj[0]*proj[0];
     for(int p=1;p<k;p++)z+=proj[p]*proj[k-p];
     F eq=wt*(r[k]+3*proj[k]+(9*z-3*norm[k])/2);
     F h=(1-w)*a[j*K+k]+w*eq;
     b[dst[j]*K+k]=h+(k<2?add[j]:0);
     if(!k && dst[j]%9!=q){ix-=X[q]*(2*h+add[j]);iy-=Y[q]*(2*h+add[j]);}
    }
   }
  }
  if(!t)m0=mass;
  else{
   diag[2]=max(diag[2],abs(mass-m0)/V);
   diag[3]=max({diag[3],abs(mx-px),abs(my-py)});
   for(int k=1;k<K;k++)E[k-1]=max(E[k-1],error[k]/(U*V));
  }
  px=mx+ix;py=my+iy;a.swap(b);
 }
 return fetestexcept(FE_OVERFLOW|FE_UNDERFLOW|FE_INVALID|FE_DIVBYZERO);
}
extern "C" int high(int n,int r,int h,int t,long double*e,long double*s,long double*d){return run(n,r,h,t,e,s,d);}
extern "C" int low(int n,int r,int h,int t,double*e,double*s,double*d){return run(n,r,h,t,e,s,d);}

