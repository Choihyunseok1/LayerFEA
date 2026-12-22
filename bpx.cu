// Element-by-element PCG. One warp per HEX8, two independent node sets per layer.
#define ID (blockDim.x*blockIdx.x+threadIdx.x)
extern "C" __global__ void act(int n,const int *cells,const int *type,const double *K,const double *p,double *out){
 int e=ID/32,l=ID%32;
 if(e>=n)return;
 int i=l<24?3*cells[8*e+l/3]+l%3:0;
 double u=p[i],y=0.;
 const double *row=K+type[e]*576+(l%24);
 #pragma unroll
 for(int j=0;j<24;j++)y+=row[24*j]*__shfl_sync(0xffffffff,u,j);
 if(l<24)atomicAdd(out+i,y);
}
extern "C" __global__ void join(int n,const int *a,const double *k,const double *p,double *out){
 int i=ID;
 if(i<n){
  int j=a[(i/3)*2]*3+i%3,t=a[(i/3)*2+1]*3+i%3;
  double f=k[i]*(p[j]-p[t]);
  out[j]+=f;out[t]-=f;
 }
}
extern "C" __global__ void dot(int n,const double *x,const double *y,double *sum){
 int i=ID;
 double s=i<n?x[i]*y[i]:0;
 #pragma unroll
 for(int t=16;t;t>>=1)s+=__shfl_down_sync(0xffffffff,s,t);
 if(!(i&31))atomicAdd(sum,s);
}
extern "C" __global__ void diag(int n,const double *r,double *z,const double *own,const double *pair,const int *mate){
 int i=ID;
 if(i<n)z[i]=own[i]*r[i]+pair[i]*r[3*mate[i/3]+i%3];
}
extern "C" __global__ void transfer(int n,const int *ids,const int *cells,const double *w,double *r,double *b,double *z,double *u,int restrictOp,int last){
 int i=ID;
 if(i>=n)return;
 int id=ids[i];
 if(id<0)return;
 int pos=id&31,a=pos%3,d=pos/3%3,c=pos/9;
 double scale=(a==1?.5:1.)*(d==1?.5:1.)*(c==1?.5:1.);
 const int *nodes=cells+8*(id>>5);
 double v0=0,v1=0,v2=0;
 for(int l=c/2;l<=(c+1)/2;l++)
 for(int j=d/2;j<=(d+1)/2;j++)
 for(int k=a/2;k<=(a+1)/2;k++){
  int q=3*nodes[k+j*2+l*4];
  if(restrictOp){
    atomicAdd(b+q,r[3*i]*scale);atomicAdd(b+q+1,r[3*i+1]*scale);atomicAdd(b+q+2,r[3*i+2]*scale);
  }else{
    v0+=u[q];v1+=u[q+1];v2+=u[q+2];
    if(!last){v0+=b[q]*w[q];v1+=b[q+1]*w[q+1];v2+=b[q+2]*w[q+2];}
  }
 }
 if(!restrictOp){z[3*i]+=v0*scale;z[3*i+1]+=v1*scale;z[3*i+2]+=v2*scale;}
}
extern "C" __global__ void dense(int n,const double *a,const double *b,double *x){
 int i=ID/32,l=ID%32;
 if(i>=n)return;
 double v=0.;
 for(int j=l;j<n;j+=32)v+=a[i*n+j]*b[j];
 for(int j=16;j;j>>=1)v+=__shfl_down_sync(0xffffffff,v,j);
 if(l==0)x[i]=v;
}
extern "C" __global__ void direction(int n,const double *z,double *p,const double *newdot,const double *old){
 int i=ID;
 if(i<n)p[i]=z[i]+(*old>1.e-48?*newdot / *old:0.)*p[i];
}
extern "C" __global__ void update(int n,const double *p,const double *ap,double *r,double *x,const double *d,const double *den,const double *own){
 int i=ID;
 if(i<n && own[i]!=0.){
  double alpha=*den>1.e-48?*d / *den:0.;
  x[i]+=alpha*p[i];r[i]-=alpha*ap[i];
 }
}
