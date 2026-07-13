/* =========================================================
   Lumina — Three.js animated background
   ---------------------------------------------------------
   A flowing, mouse-reactive gradient "aurora" rendered with a
   custom fragment shader (fbm simplex noise) on a full-screen
   plane, plus a soft floating particle field for depth.
   Performance-aware: caps DPR, throttles on mobile, pauses when
   the tab is hidden, and respects prefers-reduced-motion. If
   WebGL is unavailable it bows out and the CSS fallback shows.
   ========================================================= */

/* Classic script (no ES module) so the app also works when index.html is
   opened straight from disk via file://. Uses the global THREE from the
   vendored UMD build in js/lib/three.min.js. */
(function () {
  "use strict";

  const canvas = document.getElementById("bg-canvas");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // If Three.js failed to load (offline + no vendored file), bail out and let
  // the pure-CSS gradient fallback (#bg-fallback) shine through.
  if (typeof THREE === "undefined" || !canvas) {
    if (canvas) canvas.style.display = "none";
    return;
  }

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: true, powerPreference: "high-performance" });
  } catch (e) {
    canvas.style.display = "none"; // CSS fallback (#bg-fallback) remains visible
  }

  if (renderer) {
  const isMobile = matchMedia("(max-width: 760px)").matches;
  const DPR_CAP = isMobile ? 1.3 : 1.7;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, DPR_CAP));

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  // ---------------- gradient shader plane ----------------
  const uniforms = {
    uTime:   { value: 0 },
    uRes:    { value: new THREE.Vector2(1, 1) },
    uMouse:  { value: new THREE.Vector2(0.5, 0.5) },
    uMouseV: { value: new THREE.Vector2(0.5, 0.5) }, // eased
    // brand palette (violet, teal, pink, gold, near-black)
    uC1: { value: new THREE.Color(0x7c6cff) },
    uC2: { value: new THREE.Color(0x19d3da) },
    uC3: { value: new THREE.Color(0xff5c8a) },
    uC4: { value: new THREE.Color(0xffd166) },
    uBg: { value: new THREE.Color(0x06070b) },
  };

  const vert = /* glsl */ `
    varying vec2 vUv;
    void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
  `;

  const frag = /* glsl */ `
    precision highp float;
    varying vec2 vUv;
    uniform float uTime;
    uniform vec2  uRes;
    uniform vec2  uMouseV;
    uniform vec3  uC1, uC2, uC3, uC4, uBg;

    // --- simplex-ish noise (Ashima webgl-noise, 2D) ---
    vec3 mod289(vec3 x){ return x - floor(x*(1.0/289.0))*289.0; }
    vec2 mod289(vec2 x){ return x - floor(x*(1.0/289.0))*289.0; }
    vec3 permute(vec3 x){ return mod289(((x*34.0)+1.0)*x); }
    float snoise(vec2 v){
      const vec4 C = vec4(0.211324865,0.366025403,-0.577350269,0.024390243);
      vec2 i  = floor(v + dot(v, C.yy));
      vec2 x0 = v -   i + dot(i, C.xx);
      vec2 i1 = (x0.x > x0.y) ? vec2(1.0,0.0) : vec2(0.0,1.0);
      vec4 x12 = x0.xyxy + C.xxzz; x12.xy -= i1;
      i = mod289(i);
      vec3 p = permute( permute( i.y + vec3(0.0, i1.y, 1.0)) + i.x + vec3(0.0, i1.x, 1.0));
      vec3 m = max(0.5 - vec3(dot(x0,x0), dot(x12.xy,x12.xy), dot(x12.zw,x12.zw)), 0.0);
      m = m*m; m = m*m;
      vec3 x = 2.0 * fract(p * C.www) - 1.0;
      vec3 h = abs(x) - 0.5;
      vec3 ox = floor(x + 0.5);
      vec3 a0 = x - ox;
      m *= 1.79284291 - 0.85373472 * (a0*a0 + h*h);
      vec3 g;
      g.x  = a0.x  * x0.x  + h.x  * x0.y;
      g.yz = a0.yz * x12.xz + h.yz * x12.yw;
      return 130.0 * dot(m, g);
    }
    float fbm(vec2 p){
      float v = 0.0, a = 0.5;
      for(int i=0;i<5;i++){ v += a*snoise(p); p *= 2.02; a *= 0.5; }
      return v;
    }

    void main(){
      vec2 uv = vUv;
      float agg = uRes.x / uRes.y;
      vec2 p = uv; p.x *= agg;

      float t = uTime * 0.045;
      // mouse-warped flow field
      vec2 m = uMouseV; m.x *= agg;
      float warp = fbm(p * 1.6 + t);
      float field = fbm(p * 2.1 + vec2(warp, -warp) + t * 1.3);

      // distance-to-mouse glow
      float md = 1.0 - smoothstep(0.0, 0.9, distance(p, m));

      float n1 = 0.5 + 0.5 * sin(field * 3.14159 + t * 2.0);
      float n2 = 0.5 + 0.5 * fbm(p * 1.1 - t * 0.8);

      // blend palette across the noise fields
      vec3 col = mix(uC1, uC2, smoothstep(0.2, 0.85, n1));
      col = mix(col, uC3, smoothstep(0.35, 0.95, n2) * 0.7);
      col = mix(col, uC4, pow(md, 2.2) * 0.55);

      // overall energy mask → fade toward background
      float energy = smoothstep(-0.6, 0.9, field) * 0.55 + n2 * 0.25 + md * 0.25;
      vec3 outc = mix(uBg, col, clamp(energy, 0.0, 1.0) * 0.92);

      // gentle top-to-bottom darkening for text legibility
      outc *= mix(1.05, 0.62, smoothstep(0.0, 1.0, uv.y));

      // subtle grain to avoid banding
      float grain = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898,78.233))) * 43758.5453);
      outc += (grain - 0.5) * 0.015;

      gl_FragColor = vec4(outc, 1.0);
    }
  `;

  const plane = new THREE.Mesh(
    new THREE.PlaneGeometry(2, 2),
    new THREE.ShaderMaterial({ uniforms, vertexShader: vert, fragmentShader: frag, depthTest: false, depthWrite: false })
  );
  scene.add(plane);

  // ---------------- floating particle field ----------------
  const COUNT = isMobile ? 90 : 220;
  const pGeo = new THREE.BufferGeometry();
  const pos = new Float32Array(COUNT * 3);
  const seed = new Float32Array(COUNT);
  for (let i = 0; i < COUNT; i++) {
    pos[i * 3] = (Math.random() * 2 - 1);
    pos[i * 3 + 1] = (Math.random() * 2 - 1);
    pos[i * 3 + 2] = 0;
    seed[i] = Math.random() * 6.283;
  }
  pGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  pGeo.setAttribute("aSeed", new THREE.BufferAttribute(seed, 1));

  const pMat = new THREE.ShaderMaterial({
    transparent: true,
    depthTest: false,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: { uTime: uniforms.uTime, uDpr: { value: renderer.getPixelRatio() } },
    vertexShader: /* glsl */ `
      attribute float aSeed;
      uniform float uTime;
      uniform float uDpr;
      varying float vA;
      void main(){
        vec3 p = position;
        float t = uTime * 0.12 + aSeed;
        p.x += sin(t) * 0.06;
        p.y += cos(t * 0.8) * 0.06 + sin(uTime * 0.02) * 0.04;
        // wrap
        p.x = fract((p.x + 1.0) * 0.5) * 2.0 - 1.0;
        p.y = fract((p.y + 1.0) * 0.5) * 2.0 - 1.0;
        vA = 0.25 + 0.55 * (0.5 + 0.5 * sin(t * 1.7));
        gl_Position = vec4(p, 1.0);
        gl_PointSize = (1.0 + 2.2 * (0.5 + 0.5 * sin(aSeed * 3.1))) * uDpr;
      }
    `,
    fragmentShader: /* glsl */ `
      precision mediump float;
      varying float vA;
      void main(){
        float d = distance(gl_PointCoord, vec2(0.5));
        if (d > 0.5) discard;
        float a = smoothstep(0.5, 0.0, d) * vA;
        gl_FragColor = vec4(0.85, 0.92, 1.0, a);
      }
    `,
  });
  const points = new THREE.Points(pGeo, pMat);
  scene.add(points);

  // ---------------- interaction + resize ----------------
  const target = new THREE.Vector2(0.5, 0.5);
  function setMouse(x, y) { target.set(x, 1 - y); } // flip y for uv space

  window.addEventListener("pointermove", (e) => setMouse(e.clientX / innerWidth, e.clientY / innerHeight), { passive: true });
  window.addEventListener("touchmove", (e) => {
    if (e.touches[0]) setMouse(e.touches[0].clientX / innerWidth, e.touches[0].clientY / innerHeight);
  }, { passive: true });

  function resize() {
    const w = innerWidth, h = innerHeight;
    renderer.setSize(w, h, false);
    uniforms.uRes.value.set(w, h);
    pMat.uniforms.uDpr.value = renderer.getPixelRatio();
  }
  window.addEventListener("resize", resize);
  resize();

  // ---------------- render loop ----------------
  let running = true;
  document.addEventListener("visibilitychange", () => {
    running = !document.hidden;
    if (running) loop();
  });

  const clock = new THREE.Clock();
  function loop() {
    if (!running) return;
    requestAnimationFrame(loop);
    const dt = Math.min(clock.getDelta(), 0.05);
    // ease mouse for buttery motion
    uniforms.uMouseV.value.lerp(target, 0.045);
    if (!reduceMotion) uniforms.uTime.value += dt;
    renderer.render(scene, camera);
  }

  // if reduced motion: render a single static frame, no animation
  if (reduceMotion) {
    uniforms.uTime.value = 6.5;
    uniforms.uMouseV.value.copy(target);
    renderer.render(scene, camera);
    } else {
      loop();
    }
  }
})();
