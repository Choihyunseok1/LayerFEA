"""Render the deposited moves as analytic elliptical sweeps, with per-fragment FE lookup."""

import json
from pathlib import Path

import moderngl as gl
import numpy as np

VERT = """#version 330
in vec4 endpoints;
in vec3 bead;
uniform vec3 eyeR,eyeU,eyeD,center;
uniform vec2 extent;
uniform float dz;
flat out vec3 startP,axis;
flat out vec2 radius;
flat out float lengthXY;
flat out int layer;
out vec3 rayPoint;
void main(){
 layer=int(bead.z);
 radius=0.5*bead.xy;
 startP=vec3(endpoints.xy,(bead.z+1.)*dz-radius.y);
 vec3 delta=vec3(endpoints.zw-endpoints.xy,0.);
 lengthXY=length(delta);
 axis=delta/max(lengthXY,1.e-8);
 vec3 a=startP-center;
 vec2 proj=vec2(dot(delta,eyeR),dot(delta,eyeU));
 vec2 u=length(proj)>1.e-6?normalize(proj):vec2(1.,0.);
 vec2 v=vec2(-u.y,u.x);
 int j=gl_VertexID;
 float s=(j==1||j==2||j==4)?1.:0.;
 float t=(j==2||j==4||j==5)?1.:-1.;
 vec2 pad=((2.*s-1.)*u+t*v)*max(radius.x,radius.y);
 vec3 relative=a+s*delta;
 vec2 xy=vec2(dot(relative,eyeR),dot(relative,eyeU))+pad;
 gl_Position=vec4(xy/extent,0.,1.);
 rayPoint=s*delta+pad.x*eyeR+pad.y*eyeU;
}
"""
FRAG = """#version 330
flat in vec3 startP,axis;
flat in vec2 radius;
flat in float lengthXY;
flat in int layer;
in vec3 rayPoint;
uniform vec3 eyeR,eyeU,eyeD,center;
uniform vec2 gridOrigin,stepXY;
uniform ivec2 dims;
uniform float rangeZ,cap,curve,loadScale;
uniform int paint;
uniform isampler2D offsets;
uniform sampler2D scalar;
out vec4 color;
vec3 palette(float s){
 vec3 p[6]=vec3[6](vec3(.09,.22,.52),vec3(.055,.46,.79),vec3(.045,.78,.75),vec3(.83,.91,.32),vec3(1.,.57,.11),vec3(.97,.11,.16));
 float v=clamp(s,0.,1.)*5.;
 int i=min(4,int(v));
 return mix(p[i],p[i+1],v-float(i));
}
float ball(vec3 p,vec3 d){
 vec3 q=p-d*dot(p,d);
 float s=1.-dot(q,q);
 return s<0.?-1.e8:-dot(p,d)+sqrt(s);
}
void main(){
 vec3 scale=vec3(radius.x,radius.x,radius.y);
 vec3 d=normalize(eyeD/scale);
 vec3 p=rayPoint/scale;
 float L=lengthXY/radius.x;
 vec3 ortho=d-dot(d,axis)*axis;
 vec3 v=p-dot(p,axis)*axis;
 float a=dot(ortho,ortho);
 float hit=max(ball(p,d),ball(p-L*axis,d));
 if(a>1.e-10){
  float t=-dot(v,ortho)/a;
  vec3 s=v+t*ortho;
  float disc=1.-dot(s,s);
  if(disc>=0.){
   float far=t+sqrt(disc/a);
   float x=dot(p+far*d,axis);
   if(x>=0.&&x<=L)hit=max(hit,far);
  }
 }
 if(hit< -1.e7)discard;
 vec3 q=p+d*hit;
 vec3 normal=normalize((q-axis*clamp(dot(q,axis),0.,L))/scale);
 vec3 point=startP+scale*q;
 gl_FragDepth=.5-.46*dot(point-center,eyeD)/rangeZ;
 ivec2 cell=ivec2(floor((point.xy-gridOrigin)/stepXY));
 int tid=-1;
 if(all(greaterThanEqual(cell,ivec2(0))) && all(lessThan(cell,dims))){
   int tile=cell.x/8+(cell.y/8)*((dims.x+7)/8);
   tid=texelFetch(offsets,ivec2(tile,layer),0).r;
 }
 float h=-1.;
 if(tid>=0){
  int k=tid*64+(cell.y%8)*8+cell.x%8;
  h=texelFetch(scalar,ivec2(k%4096,k/4096),0).r;
 }
 if(h>=0.)h*=loadScale;
 if(paint==2){color=vec4(point.xy,float(layer+1),h);return;}
 if(paint==4){color=vec4(point,float(layer+1));return;}
 vec3 base=vec3(.44,.51,.59);
 if(paint==0 && h>=0.){
   float r=h/max(cap,1.e-15);
   base=palette(curve>0.?log(1.+r*curve)/log(1.+curve):r);
 }
 if(paint==1)base=vec3(.19,.65,.86);
 if(paint==3 && h>=0.){
   float sf=h>0.?min(3.,1./h):3.;
   vec3 red=vec3(.98,.17,.18), amber=vec3(1.,.76,.16);
   vec3 green=vec3(.14,.86,.69), blue=vec3(.11,.37,.87);
   base=sf<1.?mix(red,amber,pow(sf,3.)):sf<2.?mix(amber,green,sf-1.):mix(green,blue,sf-2.);
 }
 float light=.70+.29*max(dot(normal,normalize(.64*eyeU-.43*eyeR+eyeD)),0.);
 color=vec4(base*light+.035*pow(max(0.,dot(normal,eyeD)),10.),1.);
}
"""


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def camera(az, el):
    a, b = np.radians([az, el])
    r = np.array([np.cos(a), np.sin(a), 0])
    d = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
    return r, np.cross(d, r), d


class Scene:
    def __init__(self, ctx, path):
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.multiplier = 1.0
        self.geometry = None
        self.resources = []
        self.set_case(path)
        self.reset()

    def set_case(self, path, *, computed=None, field=0):
        path = Path(path)
        if computed is None:
            report = read(path)
            geo = path.parent.parent
        else:
            geo, report, fields = computed
        if self.geometry != geo:
            self.clear()
            g = self.g = read(geo / "surface.json")
            self.geometry = geo
            with np.load(geo / "surface.npz") as a:
                self.address = a["address"]
                table = a["table"]
                seg = a["segments"].astype("f", copy=False)
                counts = a["counts"]
            self.prefix = np.r_[0, counts.cumsum()]
            self.shape = np.array(g["shape"])
            nx, ny, nz = self.shape
            self.first, self.last = 1, int(nz)
            data = np.column_stack([seg, np.repeat(np.arange(nz, dtype="f"), counts)])
            self.vbo = self.ctx.buffer(data)
            self.vao = self.ctx.vertex_array(
                self.program, [(self.vbo, "4f 3f /i", "endpoints", "bead")]
            )
            self.ind = self.ctx.texture(table.shape[::-1], 1, table, dtype="i4")
            self.tex = self.ctx.texture(
                (4096, (g["tiles"] * 64 + 4095) // 4096), 1, dtype="f4"
            )
            self.tex.filter = self.ind.filter = (gl.NEAREST, gl.NEAREST)
            self.resources = [self.vao, self.vbo, self.ind, self.tex]
            self.size = np.asarray(g["size"])
            self.origin = np.asarray(g["origin"])
            self.lengths = self.size * self.shape
            self.radius = float(np.linalg.norm(self.lengths))
        if (
            report["source"] != self.g["source"]["sha256"]
            or report["shape"] != self.g["shape"]
            or report["size"] != self.g["size"]
        ):
            raise ValueError("Path and scalar grid do not match")
        self.report = report
        self.data = fields if computed is not None else np.load(path.with_name("surface_fields.npy"), mmap_mode="r")
        if self.data.shape != (5, len(self.address)):
            raise ValueError("Cell data count mismatch")
        self.set_field(field)

    def reset(self):
        self.az, self.el = 33.0, 34.0
        self.center = self.origin + self.lengths * 0.5
        self.span = self.radius * 0.98
        self.first = 1
        self.last = int(self.shape[2])

    def set_field(self, field):
        self.field = field
        m = self.g["material"]
        if field in (0, 8):
            values = np.maximum(self.data[2], self.data[0] / m["bulk"])
            j = 2 if self.data[2].max() >= self.data[0].max() / m["bulk"] else 0
        elif field == 7:
            j = 0
            values = self.data[0] / m["bulk"]
        elif field == 9:
            j = 2
            values = self.data[j]
        elif field == 6:
            self.cap = 1.0
            self.peak = self.origin + self.lengths * 0.5
            return
        else:
            j = [None, 2, 3, 4, 0, 1][field]
            values = self.data[j]
        self.peak = np.array(self.report["peak_xyz_mm"][j])
        self.cap = float(values.max())
        content = np.full(self.tex.size[0] * self.tex.size[1], -1.0, "f")
        content[self.address] = values
        self.tex.write(content)

    def zoom_peak(self):
        self.center = self.peak.copy()
        self.span = min(self.radius, 14.0)
        self.last = max(
            1,
            min(int(self.shape[2]), int(np.ceil(self.peak[2] / self.size[2] - 1.0e-6))),
        )
        self.first = max(1, self.last - 25)
        self.el = 52.0

    def inspect(self, x, y, width, height, *, contact=False):
        """Fetch the frontmost deposition and its unsmoothed value at a display pixel."""
        span, center = self.span, self.center
        r, u, _ = camera(self.az, self.el)
        fb = self.ctx.simple_framebuffer((1, 1), components=4, dtype="f4")
        try:
            self.span = span / height
            self.center = center + self.span * (
                (x - width * 0.5) * r + (height * 0.5 - y) * u
            )
            self.render(fb, pick=4 if contact else 2)
            hit = np.frombuffer(fb.read(components=4, dtype="f4"), dtype=np.float32)
            if contact:
                # A cleared framebuffer has alpha 1. Use a zero-alpha background for picks.
                return (hit[:3].astype(float), int(hit[3])) if hit[3] >= 1 else None
            if hit[2] < 0.5:
                return None
            value = float(hit[3])
            if self.field >= 7 and value >= 0:
                value = 1 / value if value else np.inf
            return float(hit[0]), float(hit[1]), int(hit[2]), value
        finally:
            self.span, self.center = span, center
            fb.release()

    def render(self, fb, curve=100.0, cap=None, pick=False):
        fb.use()
        self.ctx.viewport = (0, 0, *fb.size)
        self.ctx.enable_only(gl.DEPTH_TEST)
        fb.clear(0.044, 0.075, 0.117, 0.0 if pick else 1.0, depth=1.0)
        r, u, d = camera(self.az, self.el)
        w, h = fb.size
        self.ind.use(0)
        self.tex.use(1)
        uniforms = dict(
            eyeR=tuple(r),
            eyeU=tuple(u),
            eyeD=tuple(d),
            center=tuple(self.center),
            rangeZ=self.radius * 1.1,
            extent=(self.span * 0.5 * w / h, self.span * 0.5),
            gridOrigin=tuple(self.origin[:2]),
            stepXY=tuple(self.size[:2]),
            dz=float(self.size[2]),
            dims=tuple(map(int, self.shape[:2])),
            curve=curve,
            cap=self.cap * self.multiplier if cap is None else cap,
            loadScale=self.multiplier,
            offsets=0,
            scalar=1,
            paint=(4 if pick == 4 else 2) if pick else 3 if self.field >= 7 else int(self.field == 6),
        )
        for key, v in uniforms.items():
            self.program[key].value = v
        begin, end = int(self.prefix[self.first - 1]), int(self.prefix[self.last])
        self.vao.bind(
            self.program["endpoints"].location,
            "f",
            self.vbo,
            "4f",
            offset=28 * begin,
            stride=28,
            divisor=1,
        )
        self.vao.bind(
            self.program["bead"].location,
            "f",
            self.vbo,
            "3f",
            offset=28 * begin + 16,
            stride=28,
            divisor=1,
        )
        self.vao.render(mode=gl.TRIANGLES, vertices=6, instances=end - begin)

    def clear(self):
        for res in self.resources:
            res.release()
        self.resources = []

    def close(self):
        self.data = None
        self.clear()
        self.program.release()


def snapshot(path, filename, focus=False, field=0, angle=None, width=1800, height=1350):
    from PIL import Image

    ctx = gl.create_standalone_context()
    scene = Scene(ctx, path)
    scene.set_field(field)
    if focus:
        scene.zoom_peak()
    if angle:
        scene.az, scene.el = angle
    fb = ctx.simple_framebuffer((width * 2, height * 2))
    scene.render(fb)
    img = Image.frombytes("RGB", fb.size, fb.read(components=3, alignment=1))
    img.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize(
        (width, height), Image.Resampling.LANCZOS
    ).save(filename)
    scene.close()
    fb.release()
    ctx.release()
