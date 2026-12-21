// Fused evaluation of clbm.model.lbe_step and clbm.series.series_step.
// Cell, direction, degree. Degree slot 0 holds the direct LBM.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
constexpr int X[]={0,1,0,-1,0,1,-1,-1,1};
constexpr int Y[]={0,0,1,0,-1,1,1,-1,-1};
constexpr double W[]={4./9,1./9,1./9,1./9,1./9,1./36,1./36,1./36,1./36};
template<int N>
int evolve(int sites,int steps,double tau,double *state,int32_t *dest,double *add,double *out,int L,double *ramp,double *metrics,int *region,double *zones,int stride){
 constexpr int K=N+1;
 vector<double> tmp(sites*9*K);
 double *g=state,*next=tmp.data();
 double omega=1./tau;
 // Evaluate moments before each collision, including the terminal state.
 for(int t=0;t<=steps;t++){
    double *r=out+t*(8+N);
    bool capture=t>0 && t%stride==0;
    double *ms=metrics+4*N*t;
    for(int i=0;i<sites;i++){
       const double *f=g+9*K*i;
       double x[K]={},y[K]={},a[K]={},xx[K]={},yy[K]={},xy[K]={};
       for(int m=0;m<9;m++){
          for(int k=0;k<K;k++){
              double v=f[m*K+k];
              a[k]+=v;x[k]+=X[m]*v;y[k]+=Y[m]*v;
          }
       }
       if(!(isfinite(a[0])&&isfinite(x[0])&&isfinite(y[0])))return -(t+1);
       r[0]+=a[0];r[1]+=x[0];r[2]+=y[0];
       r[3]=max(r[3],abs(a[0]));r[4]=max(r[4],x[0]*x[0]+y[0]*y[0]);
       r[7]+=x[0]*x[0]+y[0]*y[0];
       double u=0,v=0;
       for(int k=1;k<K;k++){
          u+=x[k];v+=y[k];
          double dx=u-x[0],dy=v-y[0];
          double sq=dx*dx+dy*dy,e=sqrt(sq);
          r[7+k]+=e;
          ms[k-1]+=sq;ms[N+k-1]=max(ms[N+k-1],e);
          int group=region[i*3+1];
          if(group==3)ms[2*N+k-1]+=e;
          if(group==0)ms[3*N+k-1]+=e;
          if(capture){
            double coeff=sqrt(x[k]*x[k]+y[k]*y[k]),sum=sqrt(u*u+v*v);
            for(int width=0;width<3;width++){
              int g0=region[i*3+width];double *cell=zones+((((t/stride-1)*3+width)*4+g0)*N+k-1)*3;
              cell[0]+=e;cell[1]+=coeff;cell[2]+=sum;
            }
          }
          if(!isfinite(a[k]))return t+1;
       }
       if(t==steps)continue;
       xx[0]=x[0]*x[0];yy[0]=y[0]*y[0];xy[0]=x[0]*y[0];
       for(int p=1;p<N;p++)
         for(int q=1;q<=N-p;q++){
            xx[p+q]+=x[p]*x[q];yy[p+q]+=y[p]*y[q];xy[p+q]+=x[p]*y[q];
         }
       for(int m=0;m<9;m++){
          int l=9*i+m,j=dest[l]; double *b=next+j*K;
          for(int k=0;k<K;k++){
             double eq=a[k]+3.*(X[m]*x[k]+Y[m]*y[k])
               +4.5*(X[m]*X[m]*xx[k]+2*X[m]*Y[m]*xy[k]+Y[m]*Y[m]*yy[k])-1.5*(xx[k]+yy[k]);
             b[k]=f[m*K+k]+omega*(W[m]*eq-f[m*K+k]);
          }
          if(j%9!=m){
             double drive=add[l]*ramp[t];double impulse=-(2*b[0]+drive);
             r[5]+=X[m]*impulse;r[6]+=Y[m]*impulse;
             b[0]+=drive;if(N)b[1]+=drive;
          }
       }
    }
    for(int k=8;k<8+N;k++)if(!isfinite(r[k]))return t+1;
    if(t<steps)swap(g,next);
 }
 if(g!=state)copy(g,g+sites*9*K,state);
 return 0;
}
extern "C" int study(int L,int T,double tau,double *g,int32_t *dst,double *b,double *o,double *ramp,double *metrics,int *reg,double *zones,int stride){
 return evolve<12>(L*L,T,tau,g,dst,b,o,L,ramp,metrics,reg,zones,stride);
}
