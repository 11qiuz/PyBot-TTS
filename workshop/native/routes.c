/* Exact dynamic programs from C0Lab/lattice.py and C0Lab/continuation.py.
   Inputs are owned and shape-checked by route_kernel.py. No global mutable state.
   Build with -ffp-contract=off and without fast-math. */
#include <stdint.h>
#include <math.h>
#include <stddef.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
typedef int32_t I;
static inline double smaller(double x,double y){return (y<x)?y:x;}
static inline float low(const float *q,I m){
    float best=q[0];
    for(I j=1;j<m;j++)if(q[j]<best)best=q[j];
    return best;
}
API void rx_assign(I n,I m,const float *dot,const float *a,const float *b,
                   const float *c,const float *label,float *dst) {
    for(I i=0;i<n;i++){
        const float *t=c+4*i;
        float *p=dst+(ptrdiff_t)i*m;
        const float *v=dot+(ptrdiff_t)i*m;
        for(I j=0;j<m;j++){
            float x=(v[j]*-2.f+a[i])+b[j];
            p[j]=x>0.f?x:0.f;
        }
        if(t[0]!=0.f){
            for(I j=0;j<m;j++){
                float w=p[j];
                if(t[0]!=label[j])w=(float)(w+.74);
                if(t[1]!=label[m+j])w=(float)(w+.16);
                if(t[2]!=label[2*m+j])w=(float)(w+.09);
                float f=t[3]-label[3*m+j];
                p[j]=(float)(w+.29*(f*f));
            }
        }
    }
}
static inline double ahead(const float *prev,const I *group,I j,double prior){
    double v=smaller(prior,prev[j]+.29);
    if(j>0 && group[j]==group[j-1]){
        v=smaller(v,prev[j-1]);
        if(j>=2 && group[j]==group[j-2])v=smaller(v,prev[j-2]+.19);
    }
    return v;
}
static inline I largest(const float *x,I k){
    I a=0;
    for(I j=1;j<k;j++)if(x[j]>x[a])a=j;
    return a;
}
API void rx_prefix(I n,I m,float *work,const I *group,const double *prior){
    for(I i=0;i<n;i++){
        float *s=work+(ptrdiff_t)i*m;
        if(i)for(I j=0;j<m;j++)s[j]=(float)(s[j]+ahead(s-m,group,j,prior[i]));
        float a=low(s,m);
        for(I j=0;j<m;j++)s[j]-=a;
    }
}
API void rx_suffix(I n,I m,I k,const float *work,const I *group,const double *prior,
                   I *order,float *loss,float *tail,float *tmp,float *score){
    for(I j=0;j<m;j++)tail[j]=0.f;
    for(I i=n-1;i>=0;i--){
        const float *s=work+(ptrdiff_t)i*m;
        I *ix=order+(ptrdiff_t)i*k;
        float *price=loss+(ptrdiff_t)i*k;
        for(I j=0;j<k;j++){score[j]=s[j]+tail[j];ix[j]=j;}
        I im=largest(score,k);
        for(I j=k;j<m;j++){
            float val=s[j]+tail[j];
            if(val<score[im]){
                score[im]=val;ix[im]=j;im=largest(score,k);
            }
        }
        if(!i){for(I h=0;h<k;h++)price[h]=s[ix[h]];break;}
        double r=prior[i];
        for(I j=0;j<m;j++)tmp[j]=(float)(s[j]-ahead(s-m,group,j,r));
        for(I h=0;h<k;h++)price[h]=tmp[ix[h]];
        for(I j=0;j<m;j++)tmp[j]+=tail[j];
        float smallest=low(tmp,m);
        for(I j=0;j<m;j++){
            double v=smaller(r,tmp[j]-smallest+.29);
            if(j+1<m&&group[j]==group[j+1]){
                v=smaller(v,tmp[j+1]-smallest);
                if(j+2<m&&group[j]==group[j+2])v=smaller(v,tmp[j+2]-smallest+.19);
            }
            tail[j]=(float)v;
        }
    }
}
API void rx_transit(I n,I k,I width,const I *ix,const I *group,const float *left,const float *right,
                    const double *strength,const double *prior,float *edge){
    for(I h=0;h<k*k;h++)edge[h]=0.f;
    for(I i=1;i<n;i++)for(I a=0;a<k;a++){
        const float *l=left+((ptrdiff_t)i*k+a)*width;
        float *cost=edge+((ptrdiff_t)i*k+a)*k;
        I j=ix[i*k+a];
        for(I b=0;b<k;b++){
            I old=ix[(i-1)*k+b], d=j-old;
            if(d>=0&&d<=2&&group[old]==group[j]){
                cost[b]=d==0?.29f:(d==2?.19f:0.f);
            }else{
                const float *r=right+((ptrdiff_t)(i-1)*k+b)*width;
                double err=0.;
                for(I t=0;t<width;t++){
                    float gap=r[t]-l[t];
                    err+=gap*gap;
                }
                cost[b]=(float)(.83*prior[i]+1.88*strength[i]*(sqrt(.05+err)-.2236));
            }
        }
    }
}
API float rx_decode(I n,I k,const float *cost,const float *edge,I *back,float *a,float *b,I *path){
    for(I j=0;j<k;j++)a[j]=cost[j];
    for(I i=1;i<n;i++){
        for(I h=0;h<k;h++){
            const float *e=edge+((ptrdiff_t)i*k+h)*k;
            I best=0;
            float low=a[0]+e[0];
            for(I j=1;j<k;j++){
                float x=a[j]+e[j];if(x<low){low=x;best=j;}
            }
            back[i*k+h]=best;
            b[h]=low+cost[i*k+h];
        }
        float *old=a;a=b;b=old;
    }
    I h=0;
    for(I j=1;j<k;j++)if(a[j]<a[h])h=j;
    float result=a[h];
    for(I i=n-1;i>=0;i--){path[i]=h;if(i)h=back[i*k+h];}
    return result;
}
