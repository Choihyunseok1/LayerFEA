"""Optional cuDSS 0.7 backend for the constrained, layer-separated HEX8 system."""

import ctypes as ct
import sys
from contextlib import ExitStack
from importlib import metadata
from pathlib import Path

import numpy as np

P = ct.c_void_p
I = ct.c_int64
ANALYSIS, FACTOR, SOLVE = 3, 4, 0x3F0
INT32, DOUBLE, SPD, UPPER, ZERO, COL_MAJOR = 10, 1, 3, 2, 0, 0


class CudaFactor:
    """One device factorization, with replacements of just the force columns."""

    def __init__(self, A, columns=1, *, warm=False):
        from finesolve import cuda

        dist = metadata.distribution("nvidia-cudss-cu12")
        if sys.platform != "win32" or dist.version != "0.7.1.6":
            raise ImportError(
                "This backend requires the pinned Windows cuDSS 0.7.1.6 ABI."
            )
        library = Path(dist.locate_file("nvidia/cu12/bin/cudss64_0.dll"))
        cp = cuda()
        if A.shape[0] != A.shape[1] or A.nnz > np.iinfo(np.int32).max:
            raise ValueError("Expected an int32-addressable square CSR system.")
        if cp.cuda.runtime.memGetInfo()[0] < max(1024**3, 256 * A.nnz):
            raise MemoryError("Insufficient free GPU memory for sparse factors.")
        self.library = ct.CDLL(str(library))
        self.cleanup = ExitStack()
        self.n = A.shape[0]
        self.columns = columns
        A.sort_indices()
        self.storage = [
            cp.asarray(x, dtype=d)
            for x, d in (
                (A.indptr, cp.int32),
                (A.indices, cp.int32),
                (A.data, cp.float64),
            )
        ]
        self.b = cp.zeros((self.n, columns), dtype=cp.float64, order="F")
        self.x = cp.empty_like(self.b)
        self.stream = cp.cuda.get_current_stream()
        with ExitStack() as rollback:
            rollback.callback(self.close)
            self.handle = self._new("")
            self._run("SetStream", self.handle, P(self.stream.ptr))
            self.config = self._new("Config")
            self.data = self._new("Data", self.handle)
            self.matrix = self._matrix(
                "Csr",
                I(self.n),
                I(self.n),
                I(A.nnz),
                P(self.storage[0].data.ptr),
                None,
                P(self.storage[1].data.ptr),
                P(self.storage[2].data.ptr),
                INT32,
                DOUBLE,
                SPD,
                UPPER,
                ZERO,
            )
            self.vectors = [
                self._matrix(
                    "Dn",
                    I(self.n),
                    I(columns),
                    I(self.n),
                    P(a.data.ptr),
                    DOUBLE,
                    COL_MAJOR,
                )
                for a in (self.x, self.b)
            ]
            self.execute(ANALYSIS)
            self.execute(FACTOR)
            self.stream.synchronize()
            self.check()
            if warm:
                # Load the triangular-solve kernels before accepting the first drag.
                self.execute(SOLVE)
                self.stream.synchronize()
                self.check()
            rollback.pop_all()

    def check(self):
        info = ct.c_int()
        written = ct.c_size_t()
        self._run(
            "DataGet",
            self.handle,
            self.data,
            0,
            ct.byref(info),
            ct.c_size_t(ct.sizeof(info)),
            ct.byref(written),
        )
        if info.value:
            raise ArithmeticError(f"cuDSS numerical error {info.value}")

    def _run(self, name, *args):
        status = getattr(self.library, "cudss" + name)(*args)
        if status:
            raise RuntimeError(f"cuDSS {name} status {status}")

    def _new(self, name, *args):
        obj = P()
        self._run(name + "Create", *args, ct.byref(obj))
        self.cleanup.callback(self._run, name + "Destroy", *args, obj)
        return obj

    def _matrix(self, kind, *args):
        obj = P()
        self._run("MatrixCreate" + kind, ct.byref(obj), *args)
        self.cleanup.callback(self._run, "MatrixDestroy", obj)
        return obj

    def execute(self, phase):
        self._run(
            "Execute",
            self.handle,
            phase,
            self.config,
            self.data,
            self.matrix,
            *self.vectors,
        )

    def solve(self, b):
        if b.shape != self.b.shape and not (self.columns == 1 and b.shape == (self.n,)):
            raise ValueError("Wrong RHS shape")
        self.b.set(
            np.asfortranarray(b.reshape(self.b.shape), dtype=np.float64),
            stream=self.stream,
        )
        self.execute(SOLVE)
        result = self.x.get(stream=self.stream)
        self.check()
        return result.reshape(b.shape)

    def close(self):
        self.cleanup.close()
        self.storage = self.b = self.x = None


def try_cuda(A, columns=1, *, warm=False):
    """Small systems are faster on CPU. Keep the standard installer GPU-independent."""
    if sys.platform != "win32" or A.shape[0] < 100_000:
        return None
    try:
        return CudaFactor(A, columns, warm=warm)
    except (ImportError, OSError, MemoryError, RuntimeError, ArithmeticError):
        return None


class DeviceRecovery:
    """Keep layer operators, bond endpoints and the equilibrium test on the device."""

    def __init__(self, mesh, mat, plan, upper):
        from scipy.sparse import triu

        from finesolve import cuda

        cp = self.cp = cuda()
        tensors, groups = plan
        self.mat = mat
        self.ne = len(mesh["t"])
        self.nb = len(mesh["bond"])
        # Use the full operator, including restrained rows, for independent reaction checks.
        full = upper + triu(upper, k=1).T
        if (
            full.nnz > np.iinfo(np.int32).max
            or cp.cuda.runtime.memGetInfo()[0] < full.nnz * 16 + 512 * 1024**2
        ):
            raise MemoryError("Insufficient GPU memory for the residual operator.")
        self.K = [
            cp.asarray(a, dtype=t)
            for a, t in zip(
                (full.indptr, full.indices, full.data), (cp.int32, cp.int32, cp.float64)
            )
        ]
        heights = np.empty(self.ne, np.int32)
        for j, (ids, _) in enumerate(groups):
            heights[ids] = j
        self.layout = [
            cp.asarray(a, dtype=cp.int32) for a in (mesh["t"], mesh["bond"], heights)
        ]
        self.B = cp.asarray(np.stack([op for ids, op in groups]), dtype=cp.float64)
        self.D = cp.asarray(np.ascontiguousarray(tensors, dtype=np.float64))
        self.kernel = cp.RawKernel(RECOVER_KERNEL, "evaluate")
        try:
            self.kernel.compile()
        except cp.cuda.compiler.CompileException as e:
            raise RuntimeError("Could not compile the optional recovery kernel") from e

    def evaluate(self, unit, final, fields):
        cp = self.cp
        mat = self.mat
        nr = len(unit) if final else 0
        ne, nb = (self.ne, self.nb) if fields else (0, 0)
        result = cp.empty(nr + 8 * ne + 3 * nb, cp.float64)
        if result.size:
            size = max(nr, ne, nb)
            self.kernel(
                ((size + 127) // 128,),
                (128,),
                (
                    cp.asarray(unit),
                    np.int32(nr),
                    np.int32(ne),
                    np.int32(nb),
                    *self.K,
                    *self.layout,
                    self.B,
                    self.D,
                    *map(float, (mat.kn, mat.kt, mat.tensile, mat.shear, mat.bulk)),
                    result,
                ),
            )
        v = result.get()
        reaction = v[:nr] if final else None
        if not fields:
            return reaction, None
        solid = v[nr : nr + 8 * ne].reshape(ne, 8)
        normal, shear, ratio = v[nr + 8 * ne :].reshape(3, nb)
        return reaction, (normal, shear, ratio, solid[:, :6], solid[:, 6], solid[:, 7])


RECOVER_KERNEL = r"""
extern "C" __global__ void evaluate(
 const double *u,int nr,int ne,int nb,
 const int *row,const int *col,const double *K,
 const int *cell,const int *bond,const int *height,const double *B,const double *D,
 double kn,double kt,double tensile,double shear,double bulk,double *out) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<nr) {
   double sum=0.;
   for(int j=row[i];j<row[i+1];++j)sum+=K[j]*u[col[j]];
   out[i]=sum;
 }
 if(i<ne){
   double e[6]={}, s[6]={};
   const double *b=B+144*height[i];
   for(int k=0;k<24;++k) {
     double x=u[3*cell[8*i+k/3]+k%3];
     #pragma unroll
     for(int j=0;j<6;++j)e[j]+=b[24*j+k]*x;
   }
   double *v=out+nr+8*i;
   #pragma unroll
   for(int j=0;j<6;++j) {
     #pragma unroll
     for(int k=0;k<6;++k)s[j]+=D[36*i+6*j+k]*e[k];
     v[j]=s[j];
   }
   double a=s[0]-s[1],b1=s[1]-s[2],c=s[2]-s[0];
   v[6]=sqrt(.5*(a*a+b1*b1+c*c)+3.*(s[3]*s[3]+s[4]*s[4]+s[5]*s[5]));
   v[7]=v[6]/bulk;
 }
 if(i<nb){
   int a=3*bond[2*i],b=3*bond[2*i+1];
   double *v=out+nr+8*ne+i;
   v[0]=kn*(u[b+2]-u[a+2]);
   v[nb]=kt*hypot(u[b]-u[a],u[b+1]-u[a+1]);
   v[2*nb]=hypot(fmax(v[0],0.)/tensile,v[nb]/shear);
 }
}
"""
