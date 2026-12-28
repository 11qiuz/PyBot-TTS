/* Scalar CPU routines used by the local Mandarin reader. No models or file access.
   Numerical order in the lattice and dual solver follows the original DSP. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <float.h>
#ifdef _WIN32
# define API __declspec(dllexport)
#else
# define API __attribute__((visibility("default")))
#endif

API void rowinterp(const double *x,const double *q,double *out,int n,int m,int w,int step) {
    for(int i=0;i<n;i++,x+=m,q+=step,out+=w){
        for(int j=0;j<w;j++){
            double z=q[j]<0.?0.:(q[j]>m-1?m-1:q[j]);
            int p=(int)z;
            if(p>m-2)p=m-2;
            out[j]=x[p]+(z-p)*(x[p+1]-x[p]);
        }
    }
}
API void overlap(const int64_t *at,const double *x,double *out,int n,int m) {
    for(int i=0;i<n;i++,x+=m){
        double *dst=out+at[i];
        for(int j=0;j<m;j++)dst[j]+=x[j];
    }
}
API void evidence(const double *pos,const double *table,double *out,int n,int m,int h,int b) {
    for(int i=0;i<n;i++,out+=b,pos+=h){
        for(int j=0;j<h;j++){
            double f=pos[j];
            if(f<0 || f>=m-1)continue;
            int k=(int)f;
            double w=f-k;
            const double *v=table+k*b;
            for(int z=0;z<b;z++)out[z]+=v[z]+(v[z+b]-v[z])*w;
        }
    }
}
API int dual(const double *G,double *e,double *u,int n,int maxiter,double tol) {
    for(int t=0;t<maxiter;t++){
        double change=0;
        for(int j=0;j<n;j++){
            const double *row=G+(size_t)j*n;
            double v=u[j]+e[j]/row[j];
            if(v<0)v=0;
            double r=v-u[j];
            if(r!=0.){
                for(int i=0;i<n;i++)e[i]-=row[i]*r;
                u[j]=v;
                if(fabs(r)>change)change=fabs(r);
            }
        }
        if(change<tol)return t+1;
    }
    return maxiter;
}
API double shortest(const double *d,const double *A,const double *B,const int32_t *edge,
            const int64_t *idx,const double *restart,const double *grip,double rate,double weight,
            int n,int m,int l,int neighbors,int32_t *parents,double *work,int32_t *path) {
    double *cur=work,*prev=work+m,*inc=work+2*m;
    int g0=0;
    for(int j=0;j<m;j++){
        cur[j]=d[j];
        if(cur[j]<cur[g0])g0=j;
    }
    for(int t=1;t<n;t++){
        double r=restart[t],rapid=rate*(.47+.53*grip[t]),swap=weight*(.26+.74*grip[t]);
        double threshold=r+swap*4.1;
        for(int a=0;a<l;a++)inc[a]=A[t*l+a]-A[(t-1)*l+a];
        double low=DBL_MAX;
        int ig=0;
        for(int j=0;j<m;j++){
            int ix=g0;
            double val=cur[g0]+threshold;
            if(cur[j]+rapid*.83<val){val=cur[j]+rapid*.83;ix=j;}
            if(j && idx[j-1]==idx[j] && cur[j-1]<val){val=cur[j-1];ix=j-1;}
            if(j>1 && idx[j-2]==idx[j] && cur[j-2]+rapid*.57<val){val=cur[j-2]+rapid*.57;ix=j-2;}
            if(swap>0 && val>cur[g0]+r){
                for(int h=0;h<neighbors;h++){
                    int k=edge[j*neighbors+h];
                    double cost=cur[k]+r;
                    if(cost>=val)continue;
                    for(int a=0;a<l;a++){
                        double z=B[j*l+a]-B[k*l+a]-inc[a];
                        cost+=swap*z*z;
                        if(cost>=val)break;
                    }
                    if(cost<val){val=cost;ix=k;}
                }
            }
            parents[(size_t)t*m+j]=ix;
            double value=val+d[(size_t)t*m+j];
            prev[j]=value;
            if(value<low){low=value;ig=j;}
        }
        g0=ig;
        double *swapbuf=cur;cur=prev;prev=swapbuf;
    }
    path[n-1]=g0;
    for(int i=n-2;i>=0;i--)path[i]=parents[(size_t)(i+1)*m+path[i+1]];
    return cur[g0];
}
API void restore(const uint8_t *hot,const uint8_t *cold,const uint8_t *bins,uint8_t *out,int n) {
    for(int i=0;i<n;i++,hot+=20,cold+=222,out+=246){
        int j=0,k=0;
        uint8_t a=0,b=0;
        for(int p=0;p<201;p++){
            uint8_t x=bins[p]?hot[j++]:(uint8_t)(2*b-a+cold[k++]);
            out[4+p]=x;
            a=b;b=x;
        }
        b=255;
        for(int p=0;p<41;p++){
            b=(uint8_t)(b+cold[k++]);
            out[205+p]=b;
        }
    }
}
