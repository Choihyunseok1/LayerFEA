"""GPU reduced-basis preview of the full sliced model. Never used as a verified solve."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fem import Material, stiffness, strain_matrix
from fineaxes import axes
from fineclick import contact, grid_for, rebuild
from finesolve import System, load


def kernels(mat, size):
    # Generate the same strain and directional stiffness laws as finefields.tensors.
    B = strain_matrix(np.zeros(3), size)
    D = stiffness(mat)

    def dot(row, v):
        return (
            "+".join(
                f"({float(x):.10e}f)*{v}[{k}]"
                for k, x in enumerate(row)
                if abs(x) > 1e-15
            )
            or "0.f"
        )

    strain = "".join(f"e[{k}]={dot(row, 'u')};" for k, row in enumerate(B))
    stress = "".join(
        f"if(hist[8*i+{j}]){{float w=hist[8*i+{j}];total+=w;"
        + "".join(f"s[{k}]+=w*({dot(row, 'e')});" for k, row in enumerate(d))
        + "}"
        for j, d in enumerate(D)
    )
    return (
        r"""
extern "C" __global__ void blend(int n,const float *ux,const float *uy,const float *uz,
 float x,float y,float z,float *res){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)res[i]=x*ux[i]+y*uy[i]+z*uz[i];
}
extern "C" __global__ void recover(int n,const int *corners,const unsigned char *hist,
 const int *prev,const int *next,const float *x,float *out,float *tex,const int *address,
 int field,float bulk,float kn,float kt,float tensile,float shear){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float u[24],e[6],s[6]={0},total=0,def=0,op=0,sh=0,idx=0;
 #pragma unroll
 for(int a=0;a<8;a++){
   // Multigrid uses binary xy order, strain_matrix uses cyclic HEX8 corners.
   int corner=(a%4)^((a%4)>>1);
   int col=corners[4*i+corner],hi=a/4,node=2*col+hi;
   int other=hi?next[col]:prev[col];
   float v=0,j[3];
   #pragma unroll
   for(int k=0;k<3;k++){
      float c=x[3*node+k];u[3*a+k]=c;v+=c*c;
      if(other>=0)j[k]=(hi?-1.f:1.f)*(c-x[3*(2*other+1-hi)+k]);
   }
   def=fmaxf(def,v);
   if(other>=0){
      float o=fmaxf(0.f,j[2]*kn),ss=kt*kt*(j[0]*j[0]+j[1]*j[1]);
      op=fmaxf(op,o);sh=fmaxf(sh,ss);
      idx=fmaxf(idx,o*o/(tensile*tensile)+ss/(shear*shear));
   }
 }
 """
        + strain
        + stress
        + r"""
 float a=s[0]-s[1],b=s[1]-s[2],c=s[2]-s[0];
 float vm=sqrtf(.5f*(a*a+b*b+c*c)+3.f*(s[3]*s[3]+s[4]*s[4]+s[5]*s[5]))/total;
 float f[5]={vm,sqrtf(def),sqrtf(idx),op,sqrtf(sh)};
 #pragma unroll
 for(int k=0;k<5;k++)out[n*k+i]=f[k];
 float val=(field==0||field==8)?fmaxf(f[2],vm/bulk):
     (field==7)?vm/bulk:(field==1||field==9)?f[2]:
     field==2?op:field==3?f[4]:field==4?vm:f[1];
 tex[address[i]]=val;
}
"""
    )


class Preview:
    def __init__(self, geo):
        self.geo = Path(geo)
        self.g = load(self.geo / "surface.json")
        src = grid_for(self.geo, self.g)
        if src is None:
            self.scratch = TemporaryDirectory(prefix="LayerFEA-live-")
            src = rebuild(
                self.geo, self.g, Path(self.scratch.name) / "grid", lambda _: None
            )
            if grid_for(src, self.g) != src:
                raise ValueError("복원한 격자와 저장된 출력 경로가 다릅니다.")
        self.src = src
        sys = self.sys = System(src)
        cp = self.cp = sys.cp
        m = Material(**sys.desc["material"])
        self.params = tuple(map(np.float32, [m.bulk, m.kn, m.kt, m.tensile, m.shear]))
        mod = cp.RawModule(code=kernels(m, self.g["size"]), options=("--std=c++14",))
        self.blend = mod.get_function("blend")
        self.recover = mod.get_function("recover")
        self.ne = self.g["elements"]
        self.out = cp.empty((5, self.ne), "f")
        with np.load(self.geo / "surface.npz") as a:
            self.address = cp.asarray(a["address"])
        self.tex = cp.full(((self.g["tiles"] * 64 + 4095) // 4096, 4096), -1, "f")
        self.locked = None
        self.rhs = cp.zeros((3, sys.n), "f")
        self.basis = cp.zeros_like(self.rhs)
        self.tmp = cp.empty(sys.n, "f")
        self.saved = None
        self.frame([0, 0, 1], 0)
        self.res = cp.empty_like(self.rhs)

    def preload(self, stop=lambda: False):
        # U contains verified unit solutions, F their original contact tractions.
        # With K U = F the Ritz matrix is U.T F. Do not mix other meshes or constraints.
        cp = self.cp
        cases = self.sys.desc["bc"]["cases"]
        count = 3 * len(cases)
        if (
            count == 0
            or count * self.sys.n * 4 + 2_500_000_000 > cp.cuda.runtime.memGetInfo()[0]
        ):
            return
        rhs = []
        for i in range(len(self.sys.desc["bc"]["loads"])):
            nodes, weights = [
                np.load(self.src / "mg" / f"{q}{i}.npy") for q in ("patch", "weights")
            ]
            rhs.append((nodes, weights))
        vectors = []
        files = []
        for key, forces in cases.items():
            frame, w = axes(forces)
            for k, axis in enumerate(frame):
                p = self.src / (key + ("_basis" + str(k) if k else ""))
                if not (p / "audit.json").is_file():
                    return
                meta = load(p / "verified.json")
                if not (
                    meta["source"] == self.g["source"]["sha256"]
                    and meta["verified"]
                    and meta["converged"]
                    and load(p / "audit.json")["relative_residual"] < 1e-5
                ):
                    return
                files.append(p / "solution.npy")
                vectors.append((w[:, None] * axis).ravel())
        locations = np.concatenate([v[0] for v in rhs])
        rows = np.empty((len(files), len(locations), 3))
        U = cp.empty((len(files), self.sys.n), "f")
        for j, p in enumerate(files):
            if stop():
                return
            u = np.load(p)
            rows[j] = u[locations]
            U[j].set(np.asarray(u.reshape(-1), dtype="f"))
        b = 0
        mom = []
        for nodes, weights in rhs:
            mom.append(np.einsum("ijk,j->ik", rows[:, b : b + len(nodes)], weights))
            b += len(nodes)
        gram = np.concatenate(mom, axis=1) @ np.array(vectors).T
        gram = (gram + gram.T) * 0.5
        vals, vec = np.linalg.eigh(gram)
        keep = vals > vals.max() * 1.0e-9
        self.inv = cp.asarray((vec[:, keep] / vals[keep]) @ vec[:, keep].T, dtype="d")
        cp.cuda.get_current_stream().synchronize()
        self.saved = U

    def start(self, point, layer, radius):
        cp = self.cp
        nodes, w, at, side, area = contact(self.src, self.g, point, layer, radius)
        key = nodes.tobytes(), w.tobytes()
        if key == self.locked and self.approx == (self.saved is not None):
            return
        self.locked = None
        ids = cp.asarray(nodes)
        self.rhs.fill(0)
        for i in range(3):
            self.rhs[i].reshape(-1, 3)[ids, i] = cp.asarray(w, dtype="f")
        self.basis.fill(0)
        self.approx = self.saved is not None
        if self.approx:
            rows = self.saved.reshape(len(self.saved), -1, 3)[:, ids, :]
            coef = self.inv @ cp.sum(rows * cp.asarray(w)[None, :, None], axis=1)
            cp.matmul(
                cp.ascontiguousarray(coef.T, dtype="f"), self.saved, out=self.basis
            )
        self.contact = (at, side, area)
        self.steps = 0
        self.locked = key
        self.history = [None] * 3
        self.rho = [0.0] * 3

    def correct(self, i):
        # Continue three linear solves independently of the pointer direction.
        sys = self.sys
        cp = self.cp
        x = self.basis[i]
        r = self.res[i]
        if self.history[i] is None:
            sys.matvec(0, x, self.tmp)
            cp.subtract(self.rhs[i], self.tmp, out=r)
        z = sys.cycle(0, r)
        rho = sys.dot(r, z)
        if rho > 1e-18:
            if self.history[i] is None:
                self.history[i] = z.copy()
            else:
                sys.axpy(
                    self.history[i], np.float64(rho / self.rho[i]), z, self.history[i]
                )
            self.rho[i] = rho
            p = self.history[i]
            sys.matvec(0, p, self.tmp)
            den = sys.dot(p, self.tmp)
            if den > 0:
                alpha = np.float64(rho / den)
                sys.axpy(p, alpha, x, x)
                sys.axpy(self.tmp, -alpha, r, r)
        self.steps += 1

    def evaluate(self, direction, field):
        sys = self.sys
        self.blend(
            ((sys.n + 255) // 256,),
            (256,),
            (np.int32(sys.n), *self.basis, *map(np.float32, direction), self.tmp),
        )
        a = sys.data[0]
        self.recover(
            ((self.ne + 127) // 128,),
            (128,),
            (
                np.int32(self.ne),
                a["cells"],
                a["K"],
                sys.link,
                sys.nxt,
                self.tmp,
                self.out,
                self.tex,
                self.address,
                np.int32(field),
                *self.params,
            ),
        )

    def frame(self, direction, field):
        self.evaluate(direction, field)
        maxima = self.out.max(1).get()
        if not np.isfinite(maxima).all():
            raise ValueError("미리보기 수치 오류")
        return maxima, self.tex.get()
