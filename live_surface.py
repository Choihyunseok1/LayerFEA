"""Cache visible element addresses while the camera does not move during a load drag."""

import moderngl as gl

from roadview import FRAG, VERT, Scene

# Generate the visibility pass and color pass from the installed viewer's single
# deposition and color definitions. The lookup is independent of load direction.
QUAD = """#version 330
void main(){gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);}
"""


def programs():
    start = FRAG.index(" vec3 base=")
    light = FRAG.index(" float light=")
    head = FRAG[:start]
    lighting = FRAG[light : FRAG.index(" color=vec4(base", light)]
    vis = (
        head.replace("if(paint==2)", "if(paint==19)")
        + lighting
        + """
    int address=tid<0?-1:tid*64+(cell.y%8)*8+cell.x%8;
    if(paint==17)light+=cap+curve;
    color=vec4(float(address),light,.035*pow(max(0.,dot(normal,eyeD)),10.),1.);
    }
    """
    )
    surface = (
        """#version 330
    uniform sampler2D pic,scalar;
    uniform float loadScale,cap,curve;
    uniform int paint;
    out vec4 color;
    """
        + FRAG[FRAG.index("vec3 palette") : FRAG.index("float ball")]
        + """
    void main(){
      vec4 info=texelFetch(pic,ivec2(gl_FragCoord.xy),0);
      if(info.w==0.){color=vec4(.044,.075,.117,1.);return;}
      int k=int(info.x);
      float h=k<0?-1.:texelFetch(scalar,ivec2(k%4096,k/4096),0).r*loadScale;
    """
        + FRAG[start:light]
        + """
      color=vec4(base*info.y+info.z,1.);
    }
    """
    )
    return vis, surface


class LiveScene(Scene):
    cached = False
    cache_key = None
    buffers = None
    gpu = None

    def init_pass(self):
        vis, surface = programs()
        a = self.ctx.program(vertex_shader=VERT, fragment_shader=vis)
        b = self.ctx.program(vertex_shader=QUAD, fragment_shader=surface)
        va = self.ctx.vertex_array(a, [(self.vbo, "4f 3f /i", "endpoints", "bead")])
        vb = self.ctx.vertex_array(b, [])
        self.gpu = (a, b, va, vb)

    def render(self, fb, curve=100.0, cap=None, pick=False):
        if pick or not self.cached:
            return super().render(fb, curve, cap, pick)
        if self.gpu is None:
            self.init_pass()
        a, b, va, vb = self.gpu
        if self.buffers is None or self.buffers[0].size != fb.size:
            if self.buffers:
                for buf in self.buffers:
                    buf.release()
            tex = self.ctx.texture(fb.size, 4, dtype="f4")
            depth = self.ctx.depth_renderbuffer(fb.size)
            self.buffers = self.ctx.framebuffer([tex], depth), tex, depth
            self.cache_key = None
        tmp, tex, _ = self.buffers
        key = (
            fb.size,
            self.geometry,
            self.az,
            self.el,
            self.span,
            tuple(self.center),
            self.first,
            self.last,
        )
        if key != self.cache_key:
            original = self.program, self.vao
            self.program, self.vao = a, va
            try:
                super().render(tmp, curve, cap, pick=2)
            finally:
                self.program, self.vao = original
            self.cache_key = key
        fb.use()
        self.ctx.viewport = (0, 0, *fb.size)
        self.ctx.enable_only(gl.NOTHING)
        tex.use(0)
        self.tex.use(1)
        b["pic"].value = 0
        b["scalar"].value = 1
        b["cap"].value = float(self.cap * self.multiplier if cap is None else cap)
        b["curve"].value = float(curve)
        b["loadScale"].value = float(self.multiplier)
        b["paint"].value = 3 if self.field >= 7 else int(self.field == 6)
        vb.render(mode=gl.TRIANGLES, vertices=3)

    def clear(self):
        for obj in (self.buffers or ()) + (self.gpu or ()):
            obj.release()
        self.buffers = self.gpu = self.cache_key = None
        super().clear()
