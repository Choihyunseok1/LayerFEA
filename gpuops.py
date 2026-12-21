"""Matrix-free CUDA actions generated from the same HEX8 energy as fem.py."""

import numpy as np
from multilevel import PACK


def code(G, H, samples, double=False):
    def c(v):
        return f"({float(v):.16e}" + (")" if double else "f)")

    dtype = "double" if double else "float"
    fine = []
    h = np.round(H, 10)
    h[np.abs(h) < 1.0e-9] = 0
    seen = {}
    for i, j in zip(*PACK):
        v = tuple(h[:, i, j])
        if any(v) and v not in seen:
            w = len(seen)
            seen[v] = w
            fine.append(
                "T h%d=" % w
                + "+".join(c(value / samples) + f"*b{a}" for a, value in enumerate(v) if value)
                + ";"
            )

    def transform(arr, pre, out):
        return "\n".join(
            f"T {out}{i}="
            + "+".join(c(v) + f"*{pre}{j}" for j, v in enumerate(row) if abs(v) > 1.0e-10)
            + ";"
            for i, row in enumerate(arr)
        )

    r = ["using T=" + dtype + ";"]
    for coarse in [0] if double else [0, 1]:
        r.append(
            'extern "C" __global__ void '
            + ("aux" if coarse else "brick")
            + "(int n,const int *ids,const unsigned char *mat,const T *x,T *y,T factor){int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;"
        )
        r.append("const T* k=(const T*)mat;")
        for a in range(8):
            idx = f"ids[8*i+{a}]" if coarse else f"2*ids[4*i+{a % 4}]+{a // 4}"
            r.append(f"int n{a}=3*({idx});")
        for j in range(24):
            # Centering at one node avoids loss of significance on floating translations.
            r.append(f"T x{j}=x[n{j // 3}+{j % 3}]-x[n0+{j % 3}];")
        r.append(transform(G, "x", "e"))
        if not coarse:
            r.extend(
                [f"T b{i}=mat[8*int(blockDim.x*blockIdx.x+threadIdx.x)+{i}];" for i in range(8)]
            )
            r.extend(fine)
        for i in range(18):
            r.append(f"T t{i}=0;")
        for a, (i, j) in enumerate(zip(*PACK)):
            v = tuple(h[:, i, j])
            if not coarse and not any(v):
                continue
            value = f"k[{a}LL*n+i]" if coarse else f"h{seen[v]}"
            r.append(f"t{i}+={value}*e{j};")
            if j != i:
                r.append(f"t{j}+={value}*e{i};")
        r.append(transform(G.T, "t", "f"))
        r.extend([f"atomicAdd(y+n{i // 3}+{i % 3},factor*f{i});" for i in range(24)])
        r.append("}")
    r.append(r"""
extern "C" __global__ void spring(int n,const int* link,const double* area,T kn,T kt,const T* x,T* y){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n||link[i]<0)return;
 int j=link[i];
 #pragma unroll
 for(int k=0;k<3;k++){
  T f=(k==2?kn:kt)*T(area[i])*(x[i*6+k]-x[j*6+k+3]);
  y[6*i+k]+=f;y[6*j+k+3]-=f;
 }
}
extern "C" __global__ void clamp(int n,const unsigned char* fix,T* y) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<n && fix[i]) {y[i*3]=0;y[i*3+1]=0;y[i*3+2]=0;}
}
""")
    if not double:
        r.append(AUXILIARY)
    return "\n".join(r)


AUXILIARY = r"""
extern "C" __global__ void inverse(int n,const unsigned char* fix,const float* diag,
 const int* link,const int* next,const double* area,float kn,float kt,const float* r,float* x,
 float omega,int add,int fine){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n)return;
 int p=fine?i/2:i;
 int j=fine ? ((i&1)?next[p]:link[p]):-1;
 if(fix[i]){ x[3*i]=x[3*i+1]=x[3*i+2]=0;return;}
 #pragma unroll
 for(int k=0;k<3;k++){
  float a=diag[p*3+k],u=r[i*3+k];
  if(j>=0){
   int other=2*j+1-(i&1);
   float t=(k==2?kn:kt)*(float)area[(i&1)?j:p];
   if(fix[other])u/=(a+t);
   else{
    float b=diag[j*3+k];
    u=((b+t)*u+t*r[3*other+k])/(a*b+t*(a+b));
   }
  }else u/=a;
  x[i*3+k]=(add?x[i*3+k]:0)+omega*u;
 }
}
extern "C" __global__ void interpolate(int n,int fine,int transpose,const unsigned char* fix,
 const int* transfer,const int* cells,const float* src,float* dst){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n||fix[i])return;
 int id=transfer[fine?i/2:i];
 int pos=(id&31)+(fine?(i&1)*9:0);
 int a=pos%3,b=pos/3%3,c=pos/9;
 float s=(a==1?.5f:1.f)*(b==1?.5f:1.f)*(c==1?.5f:1.f);
 float3 v=make_float3(0,0,0);
 if(transpose)v=((const float3*)src)[i];
 const int* nodes=cells+8*(id>>5);
 for(int z=c/2;z<=(c+1)/2;z++)
 for(int y=b/2;y<=(b+1)/2;y++)
 for(int x=a/2;x<=(a+1)/2;x++){
  int j=nodes[x+2*y+4*z];
  if(transpose){
   atomicAdd(dst+3*j,s*v.x);atomicAdd(dst+3*j+1,s*v.y);atomicAdd(dst+3*j+2,s*v.z);
  }else{
   float3 h=((const float3*)src)[j];v.x+=s*h.x;v.y+=s*h.y;v.z+=s*h.z;
  }
 }
 if(!transpose){dst[3*i]+=v.x;dst[3*i+1]+=v.y;dst[3*i+2]+=v.z;}
}
extern "C" __global__ void pairdot(int n,const float *x,const float *y,double *out){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 double sum=0;
 for(;i<n;i+=blockDim.x*gridDim.x)sum+=(double)x[i]*y[i];
 for(int j=16;j;j>>=1)sum+=__shfl_down_sync(0xffffffff,sum,j);
 if(!(threadIdx.x&31))out[(blockDim.x*blockIdx.x+threadIdx.x)/32]=sum;
}
"""
