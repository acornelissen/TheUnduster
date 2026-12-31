import { RING_COLORS } from "./rings";
import type { Ring, TileRef } from "./viewport";
import { isOutdatedTile, type TileRevs } from "./tilerevs";

const VERT = `#version 300 es
in vec2 pos;
in vec2 uv;
out vec2 vUv;
uniform vec2 viewport;
void main() {
  vec2 clip = (pos / viewport) * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  vUv = uv;
}`;

const FRAG = `#version 300 es
precision mediump float;
in vec2 vUv;
out vec4 color;
uniform sampler2D tile;
uniform sampler2D probs;
uniform float threshold;
uniform float overlayOn;
void main() {
  vec4 base = texture(tile, vUv);
  float p = texture(probs, vUv).r;
  // p is the tile's u8-quantized probability (see fd_tiles::quantize_prob),
  // normalized to [0,1] by the GPU's texture fetch (q/255) -- the same u8
  // grid the Rust side quantizes onto. This compare is step(threshold, p),
  // i.e. non-strict q/255 >= threshold; the components command
  // (images::threshold_mask_from_probs) requantizes the threshold onto that
  // same grid and compares strictly, q > qt. The two can disagree by up to
  // ~0.002 (half a u8 step out of 255), below the slider's step granularity
  // (0.01), so it never produces a visibly different result.
  float hit = overlayOn * step(threshold, p) * step(0.004, p); // never tint p==0
  // Saturated red at high opacity (operator preference over the teal
  // trial): masks must read at a glance; subtlety costs missed defects.
  color = mix(base, vec4(1.0, 0.05, 0.05, 1.0), hit * 0.9);
}`;

const RING_VERT = `#version 300 es
in vec2 corner;
uniform vec2 viewport;
uniform vec2 center;
uniform vec2 arm; // see Ring in viewport.ts; zero for a circle
uniform float radius;
out vec2 vPix;    // screen px from the center
void main() {
  vPix = corner * (abs(arm) + radius + 3.0);
  vec2 pos = center + vPix;
  vec2 clip = (pos / viewport) * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
}`;

const RING_FRAG = `#version 300 es
// highp to match the vertex stage: 'radius' and 'arm' are declared in both
// and GLSL ES 300 requires identical precision, or the program fails to link
// (vertex-stage floats default to highp). WebGL2 guarantees fragment highp.
precision highp float;
in vec2 vPix;
out vec4 color;
uniform vec2 arm;
uniform float radius;
uniform vec4 uColor;
uniform vec3 edge;
void main() {
  float t = clamp(dot(vPix, arm) / max(dot(arm, arm), 1e-6), -1.0, 1.0);
  float d = length(vPix - t * arm);
  // 2px of the ring's colour just inside its radius, then 1.5px of the edge
  // colour on either side. The smoothsteps are for anti-aliasing.
  float off = abs(d - (radius - 1.0));
  float line = 1.0 - smoothstep(0.5, 1.5, off);
  float alpha = 1.0 - smoothstep(2.0, 3.0, off);
  if (alpha <= 0.0) discard;
  color = vec4(mix(edge, uColor.rgb, line), uColor.a * alpha);
}`;

const CAPSULE_VERT = `#version 300 es
precision highp float;
in vec2 pos;      // screen-px quad corner
in vec4 seg;      // segment endpoints a.xy b.xy, screen px
in float radius;  // screen px
uniform vec2 viewport;
out vec4 vSeg;
out float vRadius;
out vec2 vPix;
void main() {
  vSeg = seg;
  vRadius = radius;
  vPix = pos;
  vec2 clip = (pos / viewport) * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
}`;

const CAPSULE_FRAG = `#version 300 es
precision highp float;
in vec4 vSeg;
in float vRadius;
in vec2 vPix;
uniform vec4 color;
out vec4 outColor;
void main() {
  vec2 a = vSeg.xy;
  vec2 b = vSeg.zw;
  vec2 ab = b - a;
  float t = clamp(dot(vPix - a, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
  float d = length(vPix - (a + t * ab));
  float alpha = 1.0 - smoothstep(vRadius - 1.5, vRadius, d);
  if (alpha <= 0.0) discard;
  outColor = vec4(color.rgb, color.a * alpha);
}`;

/** One brush-stroke segment in screen/device pixels. A dab (single click,
 * no drag) passes ax==bx, ay==by, which collapses the capsule to a circle. */
export interface StrokeSegment {
  ax: number;
  ay: number;
  bx: number;
  by: number;
  r: number;
}

export interface DrawnTile {
  path: string;
  probPath: string | null;
  corners: TileRef["corners"];
  width: number;
  height: number;
}

/** How to tint what the detector found. */
export interface Tint {
  enabled: boolean;
  threshold: number;
  /** Only inside these marks, in screen px; everywhere if left out. */
  within?: Ring[];
  /** Where nothing is tinted when it is everywhere else: areas that are kept,
   * in screen px. */
  except?: ScreenBox[];
}

/** Left, top, right and bottom, in screen px. */
export type ScreenBox = [number, number, number, number];

/** A zoomed-out tile's pixel can reach this far beyond the mark it shows. */
const TINT_PAD = 2;

/** Two triangles over each ring, along its line if it has one, as the x, y,
 * u, v of the tile program. */
export function ringQuads(rings: Ring[]): Float32Array {
  const verts = new Float32Array(rings.length * 6 * 4);
  rings.forEach(({ x, y, r, arm = [0, 0] }, i) => {
    const length = Math.hypot(...arm);
    const [cos, sin] = length > 0 ? [arm[0] / length, arm[1] / length] : [1, 0];
    const across = r + TINT_PAD;
    const along = length + across;
    const corners = [[-1, -1], [1, -1], [-1, 1], [1, -1], [1, 1], [-1, 1]];
    corners.forEach(([a, b], corner) => {
      const at = (i * 6 + corner) * 4;
      verts[at] = x + a * along * cos - b * across * sin;
      verts[at + 1] = y + a * along * sin + b * across * cos;
    });
  });
  return verts;
}

/** Two triangles over each box, in the same form. */
export function boxQuads(boxes: ScreenBox[]): Float32Array {
  return new Float32Array(
    boxes.flatMap(([x0, y0, x1, y1]) =>
      [[x0, y0], [x1, y0], [x0, y1], [x1, y0], [x1, y1], [x0, y1]].flatMap(([x, y]) => [x, y, 0, 0]),
    ),
  );
}

/** Byte-budgeted LRU keyed by tile URL path. Generic over the texture type
 * so the eviction logic is unit-testable without a GL context. */
export class TextureStore<T> {
  private entries = new Map<string, { value: T; bytes: number }>();
  private used = 0;
  onEvict: (value: T) => void = () => {};

  constructor(private budget: number) {}

  get(key: string): T | undefined {
    const e = this.entries.get(key);
    if (!e) return undefined;
    this.entries.delete(key); // re-insert to refresh recency (Map keeps order)
    this.entries.set(key, e);
    return e.value;
  }

  put(key: string, value: T, bytes: number): void {
    // Invariant: a single entry larger than the whole budget is never evicted
    // (the `entries.size <= 1` guard below keeps it), which is safe only
    // because max tile bytes (512*512*4 = 1MB) stays far below the budget.
    this.entries.set(key, { value, bytes });
    this.used += bytes;
    for (const [k, e] of this.entries) {
      if (this.used <= this.budget || this.entries.size <= 1) break;
      if (k === key) continue;
      this.entries.delete(k);
      this.used -= e.bytes;
      this.onEvict(e.value);
    }
  }

  /** Evict the entries whose key matches, freeing their textures. */
  drop(matches: (key: string) => boolean): void {
    for (const [k, e] of this.entries) {
      if (!matches(k)) continue;
      this.entries.delete(k);
      this.used -= e.bytes;
      this.onEvict(e.value);
    }
  }

  /** Evict everything, running onEvict for each so GPU textures are freed. */
  clear(): void {
    for (const e of this.entries.values()) this.onEvict(e.value);
    this.entries.clear();
    this.used = 0;
  }
}

function compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const s = gl.createShader(type)!;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(s) ?? "shader compile failed");
  }
  return s;
}

export class TileRenderer {
  private gl: WebGL2RenderingContext;
  // Set by createResources(), again after every lost context.
  private program!: WebGLProgram;
  private buf!: WebGLBuffer;
  private ringProgram!: WebGLProgram;
  private ringBuf!: WebGLBuffer;
  private capsuleProgram!: WebGLProgram;
  private capsuleBuf!: WebGLBuffer;
  private textures = new TextureStore<WebGLTexture>(256 * 1024 * 1024);
  private pending = new Set<string>();
  private zeroTex!: WebGLTexture;
  private listeners = new AbortController();
  /** False while there is nothing to draw with. */
  private ready = false;
  /** Called when a redraw would show more than the last one did. */
  onTileLoaded: () => void = () => {};
  /** Called after an attempt to go on with a context that had been lost: with
   * the reason when that failed, or null. */
  onRestart: (error: string | null) => void = () => {};

  constructor(canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl2", { stencil: true });
    if (!gl) throw new Error("WebGL2 unavailable");
    this.gl = gl;
    this.textures.onEvict = (t) => gl.deleteTexture(t);
    this.createResources();

    // The system takes the context away when the GPU resets or too many are
    // open, and with it every texture, buffer and program.
    const { signal } = this.listeners;
    canvas.addEventListener(
      "webglcontextlost",
      (e) => {
        e.preventDefault(); // or it is never given back
        this.textures.clear();
      },
      { signal },
    );
    canvas.addEventListener(
      "webglcontextrestored",
      () => this.restart(),
      { signal },
    );
  }

  /** Makes everything anew that went with a lost context. */
  restart(): void {
    let error: string | null = null;
    try {
      this.createResources();
    } catch (e) {
      error = String(e);
    }
    this.onRestart(error);
    if (error === null) this.onTileLoaded();
  }

  private createResources(): void {
    this.ready = false;
    const gl = this.gl;
    const p = gl.createProgram()!;
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(p) ?? "link failed");
    }
    this.program = p;
    this.buf = gl.createBuffer()!;

    // Static 1x1 zero texture so the "probs" sampler is always bound, even
    // when overlay is off or no prob tile has loaded yet (404 pre-detection).
    const zeroTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, zeroTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([0]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.zeroTex = zeroTex;

    // Ring program: a unit quad in [-1, 1]^2, positioned and scaled per ring
    // via uniforms so one draw call handles one ring (ring counts are small
    // -- dozens, not thousands -- so per-ring draw calls are not a concern).
    const rp = gl.createProgram()!;
    gl.attachShader(rp, compile(gl, gl.VERTEX_SHADER, RING_VERT));
    gl.attachShader(rp, compile(gl, gl.FRAGMENT_SHADER, RING_FRAG));
    gl.linkProgram(rp);
    if (!gl.getProgramParameter(rp, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(rp) ?? "ring link failed");
    }
    this.ringProgram = rp;
    this.ringBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ringBuf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1]),
      gl.STATIC_DRAW,
    );

    // Capsule program: streams a fresh interleaved vertex buffer per
    // drawStrokes() call, same pattern as the tile pass's per-draw buffer
    // (stroke segment counts are small -- a live brush stroke, not a whole
    // image -- so rebuilding the buffer every call is not a concern).
    const cp = gl.createProgram()!;
    gl.attachShader(cp, compile(gl, gl.VERTEX_SHADER, CAPSULE_VERT));
    gl.attachShader(cp, compile(gl, gl.FRAGMENT_SHADER, CAPSULE_FRAG));
    gl.linkProgram(cp);
    if (!gl.getProgramParameter(cp, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(cp) ?? "capsule link failed");
    }
    this.capsuleProgram = cp;
    this.capsuleBuf = gl.createBuffer()!;
    this.ready = true;
  }

  /** Fetch a tile via tiles:// and upload it; no-op if cached or in flight.
   * `single` uploads as a single-channel R8 probability texture instead of
   * RGBA; a 404 (a revision replaced since) is simply not cached. */
  private ensure(
    path: string,
    expectedW: number,
    expectedH: number,
    opts: { single?: boolean } = {},
  ): WebGLTexture | undefined {
    const hit = this.textures.get(path);
    if (hit) return hit;
    if (!this.pending.has(path)) {
      this.pending.add(path);
      fetch(`tiles://localhost${path}`)
        .then(async (r) => {
          if (!r.ok) return;
          // Prefer the response headers but never depend on them: CORS hides
          // custom headers unless the server exposes them, and a 0x0 upload
          // is an invisible failure. The caller knows the tile geometry.
          const w = Number(r.headers.get("x-tile-width")) || expectedW;
          const h = Number(r.headers.get("x-tile-height")) || expectedH;
          const bytes = new Uint8Array(await r.arrayBuffer());
          if (bytes.length !== w * h * (opts.single ? 1 : 4)) {
            console.error(`tile ${path}: ${bytes.length} bytes for ${w}x${h}`);
            return;
          }
          const gl = this.gl;
          if (gl.isContextLost()) return; // fetched again once it is back
          const tex = gl.createTexture()!;
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
          if (opts.single) {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, bytes);
          } else {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
          }
          // Single-channel probability textures use NEAREST min filtering:
          // LINEAR would interpolate probabilities across texels, softening
          // the threshold edge in the shader (thresholding on a blended
          // value instead of the real per-pixel probability).
          gl.texParameteri(
            gl.TEXTURE_2D,
            gl.TEXTURE_MIN_FILTER,
            opts.single ? gl.NEAREST : gl.LINEAR,
          );
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          this.textures.put(path, tex, w * h * (opts.single ? 1 : 4));
          this.onTileLoaded();
        })
        .finally(() => this.pending.delete(path));
    }
    return undefined;
  }

  /** Frees the textures of image `id` that a re-heal or re-detect replaced. */
  dropOutdated(id: number, revs: TileRevs): void {
    this.textures.drop((path) => isOutdatedTile(path, id, revs));
  }

  /** Draw one frame. tiles come from visibleTiles(), coarse first.
   * overlay.enabled/threshold drive uniforms only — never triggers a fetch;
   * prob textures already hold raw probabilities fetched via ensure(). They
   * say nothing about the size of a mark or whether it is kept, so
   * `overlay.within` says where the marks are that count, or
   * `overlay.except` where they do not.
   *
   * `clip`, when given, scissors the whole pass (clear included) to the
   * horizontal band [x0, x1) in canvas px: the wipe compare calls draw()
   * twice — original tiles clipped left of the divider, healed tiles
   * clipped right — and each pass clears only its own band. */
  draw(
    tiles: DrawnTile[],
    canvasW: number,
    canvasH: number,
    overlay: Tint,
    clip?: { x0: number; x1: number },
  ): void {
    const gl = this.gl;
    if (!this.ready || gl.isContextLost()) return;
    gl.viewport(0, 0, canvasW, canvasH);
    if (clip) {
      gl.enable(gl.SCISSOR_TEST);
      // Scissor is bottom-left-origin, but a full-height horizontal band is
      // origin-agnostic in y.
      gl.scissor(Math.round(clip.x0), 0, Math.max(0, Math.round(clip.x1 - clip.x0)), canvasH);
    }
    gl.clearColor(0.15, 0.15, 0.15, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.useProgram(this.program);
    gl.uniform2f(gl.getUniformLocation(this.program, "viewport"), canvasW, canvasH);
    gl.uniform1f(gl.getUniformLocation(this.program, "threshold"), overlay.threshold);
    gl.uniform1i(gl.getUniformLocation(this.program, "tile"), 0);
    gl.uniform1i(gl.getUniformLocation(this.program, "probs"), 1);
    const posLoc = gl.getAttribLocation(this.program, "pos");
    const uvLoc = gl.getAttribLocation(this.program, "uv");
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.enableVertexAttribArray(posLoc);
    gl.enableVertexAttribArray(uvLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 16, 8);
    const { within, except = [] } = overlay;
    if (overlay.enabled && (within || except.length > 0)) {
      this.drawTiles(tiles, false);
      if (!within || within.length > 0) {
        // Marks the rings in the stencil buffer, and tints only there. Or the
        // areas, and tints all but those.
        const quads = within ? ringQuads(within) : boxQuads(except);
        gl.enable(gl.STENCIL_TEST);
        gl.stencilFunc(gl.ALWAYS, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
        gl.colorMask(false, false, false, false);
        gl.bufferData(gl.ARRAY_BUFFER, quads, gl.STREAM_DRAW);
        gl.drawArrays(gl.TRIANGLES, 0, quads.length / 4);
        gl.colorMask(true, true, true, true);
        gl.stencilFunc(within ? gl.EQUAL : gl.NOTEQUAL, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
        this.drawTiles(tiles, true);
        gl.disable(gl.STENCIL_TEST);
      }
    } else {
      this.drawTiles(tiles, overlay.enabled);
    }
    if (clip) {
      gl.disable(gl.SCISSOR_TEST);
    }
  }

  /** The part of draw() for the tiles themselves; draw() sets up the rest. */
  private drawTiles(tiles: DrawnTile[], tinted: boolean): void {
    const gl = this.gl;
    gl.uniform1f(gl.getUniformLocation(this.program, "overlayOn"), tinted ? 1 : 0);
    for (const t of tiles) {
      const tex = this.ensure(t.path, t.width, t.height);
      if (!tex) continue;
      const [topLeft, topRight, bottomLeft, bottomRight] = t.corners;
      const verts = new Float32Array([
        ...topLeft, 0, 0,
        ...topRight, 1, 0,
        ...bottomLeft, 0, 1,
        ...topRight, 1, 0,
        ...bottomRight, 1, 1,
        ...bottomLeft, 0, 1,
      ]);
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STREAM_DRAW);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      const probTex = tinted && t.probPath
        ? this.ensure(t.probPath, t.width, t.height, { single: true })
        : undefined;
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, probTex ?? this.zeroTex);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
  }

  /** Draws ring markers over the already-rendered frame. Call after draw().
   * `rings` are in screen px (see viewport.ts#ringsFor). Each gets a dark
   * edge, to be seen on any picture. Blending is disabled again before
   * returning so the next tile pass (which does not itself touch blend
   * state) renders opaquely as before. */
  drawRings(
    rings: Ring[],
    color: [number, number, number, number],
    canvasW: number,
    canvasH: number,
  ): void {
    const gl = this.gl;
    if (rings.length === 0 || !this.ready || gl.isContextLost()) return;
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.ringProgram);
    gl.uniform2f(gl.getUniformLocation(this.ringProgram, "viewport"), canvasW, canvasH);
    gl.uniform4fv(gl.getUniformLocation(this.ringProgram, "uColor"), color);
    gl.uniform3f(gl.getUniformLocation(this.ringProgram, "edge"), ...RING_COLORS.edge);
    const centerLoc = gl.getUniformLocation(this.ringProgram, "center");
    const armLoc = gl.getUniformLocation(this.ringProgram, "arm");
    const radiusLoc = gl.getUniformLocation(this.ringProgram, "radius");
    const cornerLoc = gl.getAttribLocation(this.ringProgram, "corner");
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ringBuf);
    gl.enableVertexAttribArray(cornerLoc);
    gl.vertexAttribPointer(cornerLoc, 2, gl.FLOAT, false, 8, 0);
    for (const ring of rings) {
      gl.uniform2f(centerLoc, ring.x, ring.y);
      gl.uniform2f(armLoc, ...(ring.arm ?? [0, 0]));
      gl.uniform1f(radiusLoc, ring.r);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
    gl.disable(gl.BLEND);
  }

  /** Draws filled anti-aliased capsules over the already-rendered frame, for
   * live brush-stroke preview. Call after draw(). `segments` are in screen
   * px; a dab passes ax==bx, ay==by (the capsule degenerates to a circle).
   * Builds one interleaved vertex buffer per call, matching the tile pass's
   * per-draw streaming. Blending is disabled again before returning, same
   * convention as drawRings(). */
  drawStrokes(
    segments: StrokeSegment[],
    color: [number, number, number, number],
    width: number,
    height: number,
  ): void {
    const gl = this.gl;
    if (segments.length === 0 || !this.ready || gl.isContextLost()) return;
    // 6 vertices per segment, stride 7 floats: pos.xy, seg.xyzw, radius.
    const verts = new Float32Array(segments.length * 6 * 7);
    let i = 0;
    for (const s of segments) {
      const pad = s.r + 1.5;
      const minX = Math.min(s.ax, s.bx) - pad;
      const maxX = Math.max(s.ax, s.bx) + pad;
      const minY = Math.min(s.ay, s.by) - pad;
      const maxY = Math.max(s.ay, s.by) + pad;
      const corners: [number, number][] = [
        [minX, minY],
        [maxX, minY],
        [minX, maxY],
        [maxX, minY],
        [maxX, maxY],
        [minX, maxY],
      ];
      for (const [x, y] of corners) {
        verts[i++] = x;
        verts[i++] = y;
        verts[i++] = s.ax;
        verts[i++] = s.ay;
        verts[i++] = s.bx;
        verts[i++] = s.by;
        verts[i++] = s.r;
      }
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.capsuleProgram);
    gl.uniform2f(gl.getUniformLocation(this.capsuleProgram, "viewport"), width, height);
    gl.uniform4f(gl.getUniformLocation(this.capsuleProgram, "color"), ...color);
    const posLoc = gl.getAttribLocation(this.capsuleProgram, "pos");
    const segLoc = gl.getAttribLocation(this.capsuleProgram, "seg");
    const radiusLoc = gl.getAttribLocation(this.capsuleProgram, "radius");
    gl.bindBuffer(gl.ARRAY_BUFFER, this.capsuleBuf);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STREAM_DRAW);
    gl.enableVertexAttribArray(posLoc);
    gl.enableVertexAttribArray(segLoc);
    gl.enableVertexAttribArray(radiusLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 28, 0);
    gl.vertexAttribPointer(segLoc, 4, gl.FLOAT, false, 28, 8);
    gl.vertexAttribPointer(radiusLoc, 1, gl.FLOAT, false, 28, 24);
    gl.drawArrays(gl.TRIANGLES, 0, segments.length * 6);
    gl.disable(gl.BLEND);
  }

  /** Release every GL resource and force the context to be dropped. The
   * Viewer is remounted per frame switch via `{#key info.id}`; without this,
   * each remount leaks a WebGL context (WebKit caps live contexts at ~16),
   * and once the cap is hit new contexts come back lost -- a blank canvas,
   * then a webview crash on the next remount. */
  dispose(): void {
    const gl = this.gl;
    this.listeners.abort(); // this loss is meant to last
    this.textures.clear();
    gl.deleteTexture(this.zeroTex);
    gl.deleteBuffer(this.buf);
    gl.deleteBuffer(this.ringBuf);
    gl.deleteBuffer(this.capsuleBuf);
    gl.deleteProgram(this.program);
    gl.deleteProgram(this.ringProgram);
    gl.deleteProgram(this.capsuleProgram);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
  }
}
