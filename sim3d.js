/* SDC3D — Three.js 3D city renderer for the Self-Driving Car AI simulator.
 * Shared by the static live demo and the Python/Flask frontend.
 * Frames come from sim-core.js (browser) or /api/simulate (Python) — same shape:
 * { t, car:{x,y,heading:[hx,hy],speed}, cars:[{x,y,waiting}], pedestrians:[{x,y}],
 *   lights:{"x,y": "red"|"yellow"|"green"}, decision:{action, reason} }
 * Camera modes: chase (behind the car), driver (from inside the car), top.
 */
(function () {
  const GRID_W = 24, GRID_H = 14, CW = 4; // world units per grid cell
  const H_ROADS = [3, 7, 11], V_ROADS = [4, 11, 18];
  const LIGHT_CELLS = [[11, 3], [11, 7], [4, 7], [18, 7]];
  const W = GRID_W * CW, H = GRID_H * CW;
  const isRoad = (x, y) => H_ROADS.includes(y) || V_ROADS.includes(x);
  const toWorld = (x, y) => [(x - GRID_W / 2 + 0.5) * CW, (y - GRID_H / 2 + 0.5) * CW];

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function lerpAngle(a, b, t) {
    let d = b - a;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    return a + d * t;
  }

  let renderer, scene, camera, container, clock;
  let egoCar, egoCone;
  let carPool = [], pedPool = [], lightHeads = {};
  let routeLine = null, lastRouteKey = "";
  let mode = "chase";
  let targetPos = { x: 0, z: 0, rot: 0 };
  let camPos = null, camLook = null;
  let inited = false;

  function lambert(color) { return new THREE.MeshLambertMaterial({ color }); }

  function makeLabel(text, color) {
    const cv = document.createElement("canvas");
    cv.width = 256; cv.height = 80;
    const c = cv.getContext("2d");
    c.font = "bold 44px sans-serif"; c.textAlign = "center"; c.textBaseline = "middle";
    c.fillStyle = color; c.fillText(text, 128, 42);
    const tex = new THREE.CanvasTexture(cv);
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(8, 2.5),
      new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false })
    );
    m.rotation.x = -Math.PI / 2;
    m.position.y = 0.12;
    return m;
  }

  function makeCar(color) {
    const g = new THREE.Group();
    const body = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.7, 1.9), lambert(color));
    body.position.y = 0.55; body.castShadow = true; g.add(body);
    const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.6, 1.6), lambert(0xbfdcff));
    cabin.position.set(-0.2, 1.15, 0); cabin.castShadow = true; g.add(cabin);
    const wheelGeo = new THREE.CylinderGeometry(0.42, 0.42, 0.3, 12);
    const wheelMat = lambert(0x1c1c1e);
    [[1.1, 0.95], [1.1, -0.95], [-1.1, 0.95], [-1.1, -0.95]].forEach(([x, z]) => {
      const w = new THREE.Mesh(wheelGeo, wheelMat);
      w.rotation.x = Math.PI / 2; w.position.set(x, 0.42, z); g.add(w);
    });
    const lampMat = new THREE.MeshBasicMaterial({ color: 0xfff7cc });
    [[1.72, 0.6], [1.72, -0.6]].forEach(([x, z]) => {
      const l = new THREE.Mesh(new THREE.SphereGeometry(0.14, 8, 8), lampMat);
      l.position.set(x, 0.6, z); g.add(l);
    });
    g.userData.body = body;
    return g;
  }

  function makePedestrian() {
    const g = new THREE.Group();
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.32, 0.9, 10), lambert(0xec4899));
    body.position.y = 0.45; body.castShadow = true; g.add(body);
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.32, 12, 12), lambert(0xf9a8d4));
    head.position.y = 1.15; head.castShadow = true; g.add(head);
    return g;
  }

  function makeTrafficLight(x, y) {
    const [wx, wz] = toWorld(x, y);
    const g = new THREE.Group();
    g.position.set(wx + 1.5, 0, wz - 1.5);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 3.2, 8), lambert(0x3a3f4a));
    pole.position.y = 1.6; pole.castShadow = true; g.add(pole);
    const head = new THREE.Mesh(new THREE.BoxGeometry(0.55, 1.5, 0.55), lambert(0x1c1c1e));
    head.position.y = 3.6; head.castShadow = true; g.add(head);
    const lamps = {};
    const defs = { red: [0xef4444, 3.95], yellow: [0xfacc15, 3.5], green: [0x22c55e, 3.05] };
    Object.entries(defs).forEach(([name, [color, ly]]) => {
      lamps[name] = [];
      [0.3, -0.3].forEach((dz) => {
        const m = new THREE.Mesh(
          new THREE.SphereGeometry(0.19, 10, 10),
          new THREE.MeshBasicMaterial({ color: 0x3a3f4a })
        );
        m.position.set(0, ly, dz); g.add(m);
        lamps[name].push(m);
      });
      lamps[name].color = color;
    });
    lightHeads[x + "," + y] = lamps;
    return g;
  }

  function buildCity() {
    // ground
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(320, 320), lambert(0xdfe3e8));
    ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
    // roads
    const roadMat = lambert(0x3a3f4a);
    H_ROADS.forEach((y) => {
      const r = new THREE.Mesh(new THREE.BoxGeometry(W, 0.1, CW), roadMat);
      const [, wz] = toWorld(0, y);
      r.position.set(0, 0.05, wz); r.receiveShadow = true; scene.add(r);
    });
    V_ROADS.forEach((x) => {
      const r = new THREE.Mesh(new THREE.BoxGeometry(CW, 0.1, H), roadMat);
      const [wx] = toWorld(x, 0);
      r.position.set(wx, 0.05, 0); r.receiveShadow = true; scene.add(r);
    });
    // lane dashes
    const dashMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc });
    H_ROADS.forEach((y) => {
      const [, wz] = toWorld(0, y);
      for (let x = 1; x < GRID_W; x += 2) {
        const [wx] = toWorld(x, y);
        const d = new THREE.Mesh(new THREE.BoxGeometry(1.8, 0.02, 0.14), dashMat);
        d.position.set(wx, 0.11, wz); scene.add(d);
      }
    });
    V_ROADS.forEach((x) => {
      const [wx] = toWorld(x, 0);
      for (let y = 1; y < GRID_H; y += 2) {
        const [, wz] = toWorld(x, y);
        const d = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.02, 1.8), dashMat);
        d.position.set(wx, 0.11, wz); scene.add(d);
      }
    });
    // crosswalks
    [[8, 7], [15, 7], [11, 3]].forEach(([x, y]) => {
      const [wx, wz] = toWorld(x, y);
      const horiz = y === 7;
      for (let i = -2; i <= 2; i++) {
        const s = new THREE.Mesh(
          new THREE.BoxGeometry(horiz ? 0.5 : 2.6, 0.02, horiz ? 2.6 : 0.5),
          new THREE.MeshBasicMaterial({ color: 0xffffff })
        );
        s.position.set(wx + (horiz ? i * 0.75 : 0), 0.11, wz + (horiz ? 0 : i * 0.75));
        scene.add(s);
      }
    });
    // buildings
    const rand = mulberry32(1234);
    const palette = [0xe8e2d9, 0xdde5ec, 0xe6d3c3, 0xd5e0d2, 0xcfd6e4, 0xe9e9e9];
    for (let y = 0; y < GRID_H; y++) {
      for (let x = 0; x < GRID_W; x++) {
        if (isRoad(x, y) || rand() > 0.55) continue;
        const [wx, wz] = toWorld(x, y);
        const h = 2 + rand() * 8;
        const b = new THREE.Mesh(
          new THREE.BoxGeometry(CW * 0.82, h, CW * 0.82),
          lambert(palette[Math.floor(rand() * palette.length)])
        );
        b.position.set(wx, h / 2, wz);
        b.castShadow = true; b.receiveShadow = true;
        scene.add(b);
        const roof = new THREE.Mesh(new THREE.BoxGeometry(CW * 0.86, 0.18, CW * 0.86), lambert(0x9aa5b1));
        roof.position.set(wx, h + 0.09, wz);
        scene.add(roof);
      }
    }
    // START / GOAL labels
    const s = makeLabel("START", "#0891b2");
    const [sx, sz] = toWorld(0, 7);
    s.position.set(sx, 0.12, sz); scene.add(s);
    const gl = makeLabel("GOAL", "#16a34a");
    const [gx, gz] = toWorld(23, 11);
    gl.position.set(gx, 0.12, gz); scene.add(gl);
    // traffic lights
    LIGHT_CELLS.forEach(([x, y]) => scene.add(makeTrafficLight(x, y)));
    // ego car
    egoCar = makeCar(0x007aff);
    const coneGeo = new THREE.BufferGeometry();
    coneGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array([
      0, 0, 0, 11, 0, -3.4, 11, 0, 3.4,
    ]), 3));
    coneGeo.computeVertexNormals();
    egoCone = new THREE.Mesh(coneGeo, new THREE.MeshBasicMaterial({
      color: 0x22d3ee, transparent: true, opacity: 0.10,
      side: THREE.DoubleSide, depthWrite: false,
    }));
    egoCone.position.y = 0.15;
    egoCar.add(egoCone);
    scene.add(egoCar);
    // pools
    for (let i = 0; i < 10; i++) {
      const c = makeCar(0xfbbf24);
      c.visible = false; scene.add(c); carPool.push(c);
    }
    for (let i = 0; i < 8; i++) {
      const p = makePedestrian();
      p.visible = false; scene.add(p); pedPool.push(p);
    }
  }

  function setRoute(route) {
    const key = route ? JSON.stringify(route) : "";
    if (key === lastRouteKey) return;
    lastRouteKey = key;
    if (routeLine) { scene.remove(routeLine); routeLine.geometry.dispose(); routeLine = null; }
    if (!route || !route.length) return;
    const pts = route.map(([x, y]) => {
      const [wx, wz] = toWorld(x, y);
      return new THREE.Vector3(wx, 0.16, wz);
    });
    routeLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0x0891b2 })
    );
    scene.add(routeLine);
  }

  function tick() {
    requestAnimationFrame(tick);
    if (!egoCar) return;
    // Don't burn CPU/GPU while the Drive tab is hidden — resume on open.
    const panel = document.getElementById("tab-sim");
    if (panel && panel.hidden) return;
    // Framerate-independent smoothing: fast devices glide, slow ones catch up.
    const dt = Math.min(clock.getDelta() || 1 / 60, 0.25);
    const carK = 1 - Math.pow(2e-8, dt);   // ~0.25/frame at 60fps
    const camK = 1 - Math.pow(0.006, dt);  // ~0.08/frame at 60fps
    const lookK = 1 - Math.pow(0.0005, dt); // ~0.12/frame at 60fps
    // ease the car towards its target
    egoCar.position.x += (targetPos.x - egoCar.position.x) * carK;
    egoCar.position.z += (targetPos.z - egoCar.position.z) * carK;
    egoCar.rotation.y = lerpAngle(egoCar.rotation.y, targetPos.rot, carK);
    carPool.forEach((c) => {
      if (!c.visible || !c.userData.tx) return;
      c.position.x += (c.userData.tx - c.position.x) * carK;
      c.position.z += (c.userData.tz - c.position.z) * carK;
    });
    pedPool.forEach((p) => {
      if (!p.visible || !p.userData.tx) return;
      p.position.x += (p.userData.tx - p.position.x) * carK;
      p.position.z += (p.userData.tz - p.position.z) * carK;
    });
    // camera follows the (smoothed) car
    const cp = egoCar.position;
    // forward in world (x, z) from rotation.y = -atan2(hy, hx):
    // rot=0 -> (1,0); rot=-PI/2 -> (0,1); rot=PI/2 -> (0,-1)
    const fwd = { x: Math.cos(egoCar.rotation.y), z: -Math.sin(egoCar.rotation.y) };
    let des, look;
    if (mode === "driver") {
      des = { x: cp.x + fwd.x * 0.6, y: 2.3, z: cp.z + fwd.z * 0.6 };
      look = { x: cp.x + fwd.x * 30, y: 1.2, z: cp.z + fwd.z * 30 };
      egoCar.visible = false;
    } else if (mode === "top") {
      // Slight tilt keeps the view stable (straight-down lookAt is degenerate).
      des = { x: cp.x, y: 70, z: cp.z + 10 };
      look = { x: cp.x, y: 0, z: cp.z };
      egoCar.visible = true;
    } else {
      // Portrait phones have a narrow horizontal field of view: pull the
      // chase camera further back and higher so the car and the road ahead
      // stay clearly visible. Desktop keeps the closer framing.
      // Threshold 1.2 (not 1.0): on phones the 3D box is nearly square, so
      // a strict width<height test would miss wider handsets.
      const portrait = container.clientWidth / Math.max(1, container.clientHeight) < 1.2;
      const back = portrait ? 18 : 12;
      const height = portrait ? 9 : 7.5;
      des = { x: cp.x - fwd.x * back, y: height, z: cp.z - fwd.z * back };
      look = { x: cp.x + fwd.x * 7, y: 0.8, z: cp.z + fwd.z * 7 };
      egoCar.visible = true;
    }
    if (!camPos) { camPos = { ...des }; camLook = { ...look }; }
    // If the camera fell far behind (slow device, sharp turn, mode switch),
    // snap instead of lerping — lerping in a straight line cuts corners
    // through buildings. Smooth while close, snap while far.
    const gap = Math.hypot(des.x - camPos.x, des.y - camPos.y, des.z - camPos.z);
    if (gap > 25) { camPos = { ...des }; camLook = { ...look }; }
    camPos.x += (des.x - camPos.x) * camK;
    camPos.y += (des.y - camPos.y) * camK;
    camPos.z += (des.z - camPos.z) * camK;
    camLook.x += (look.x - camLook.x) * lookK;
    camLook.y += (look.y - camLook.y) * lookK;
    camLook.z += (look.z - camLook.z) * lookK;
    camera.position.set(camPos.x, camPos.y, camPos.z);
    camera.lookAt(camLook.x, camLook.y, camLook.z);
    renderer.render(scene, camera);
  }

  window.SDC3D = {
    init(el) {
      if (inited) return true;
      container = el;
      // Mute the library's own console error while probing for WebGL,
      // so a browser without it falls back to 2D silently.
      const _err = console.error;
      try {
        console.error = () => {};
        renderer = new THREE.WebGLRenderer({ antialias: true });
      } catch (e) {
        return false;
      } finally {
        console.error = _err;
      }
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      renderer.outputEncoding = THREE.sRGBEncoding;
      container.appendChild(renderer.domElement);
      scene = new THREE.Scene();
      scene.background = new THREE.Color(0xbfd9ff);
      scene.fog = new THREE.Fog(0xbfd9ff, 120, 220);
      camera = new THREE.PerspectiveCamera(55, 1, 0.1, 500);
      scene.add(new THREE.HemisphereLight(0xffffff, 0x8a9bb0, 0.9));
      const sun = new THREE.DirectionalLight(0xffffff, 0.9);
      sun.position.set(40, 60, 20);
      sun.castShadow = true;
      sun.shadow.mapSize.set(1024, 1024);
      sun.shadow.camera.left = -60; sun.shadow.camera.right = 60;
      sun.shadow.camera.top = 60; sun.shadow.camera.bottom = -60;
      sun.shadow.camera.far = 200;
      scene.add(sun);
      buildCity();
      clock = new THREE.Clock();
      const resize = () => {
        // Small fallback (not 800): at init the Drive tab is hidden so the
        // container measures 0 — an 800px canvas would force the whole
        // mobile page wider than the phone. The observer corrects the size
        // as soon as the tab opens.
        const w = container.clientWidth || 320, h = container.clientHeight || 480;
        renderer.setSize(w, h);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
      };
      new ResizeObserver(resize).observe(container);
      resize();
      document.querySelectorAll("[data-cam]").forEach((b) => {
        b.addEventListener("click", () => window.SDC3D.setMode(b.dataset.cam));
      });
      inited = true;
      tick();
      return true;
    },
    setMode(m) {
      mode = m;
      document.querySelectorAll("[data-cam]").forEach((b) =>
        b.classList.toggle("active", b.dataset.cam === m));
    },
    debug() {
      return {
        mode,
        cam: camera ? camera.position.toArray().map((v) => +v.toFixed(1)) : null,
        look: camLook ? { x: +camLook.x.toFixed(1), y: +camLook.y.toFixed(1), z: +camLook.z.toFixed(1) } : null,
        car: egoCar ? egoCar.position.toArray().map((v) => +v.toFixed(1)) : null,
        rot: egoCar ? +egoCar.rotation.y.toFixed(2) : null,
        target: { x: +targetPos.x.toFixed(1), z: +targetPos.z.toFixed(1), rot: +targetPos.rot.toFixed(2) },
      };
    },
    showFrame(f, route) {
      if (!inited || !egoCar) return;
      setRoute(route);
      const [wx, wz] = toWorld(f.car.x, f.car.y);
      const rot = -Math.atan2(f.car.heading[1], f.car.heading[0]);
      if (f.t === 0) {
        egoCar.position.set(wx, 0, wz);
        egoCar.rotation.y = rot;
        camPos = null; camLook = null;
      }
      targetPos = { x: wx, z: wz, rot };
      f.cars.forEach((c, i) => {
        const mesh = carPool[i];
        if (!mesh) return;
        const [cx, cz] = toWorld(c.x, c.y);
        mesh.visible = true;
        mesh.userData.body.material.color.setHex(c.waiting ? 0xf97316 : 0xfbbf24);
        if (f.t === 0) { mesh.position.set(cx, 0, cz); }
        mesh.userData.tx = cx; mesh.userData.tz = cz;
      });
      for (let i = f.cars.length; i < carPool.length; i++) carPool[i].visible = false;
      f.pedestrians.forEach((p, i) => {
        const mesh = pedPool[i];
        if (!mesh) return;
        const [px, pz] = toWorld(p.x, p.y);
        mesh.visible = true;
        if (f.t === 0) { mesh.position.set(px, 0, pz); }
        mesh.userData.tx = px; mesh.userData.tz = pz;
      });
      for (let i = f.pedestrians.length; i < pedPool.length; i++) pedPool[i].visible = false;
      Object.entries(f.lights || {}).forEach(([key, state]) => {
        const lamps = lightHeads[key];
        if (!lamps) return;
        ["red", "yellow", "green"].forEach((name) => {
          const on = state === name;
          lamps[name].forEach((m) => m.material.color.setHex(on ? lamps[name].color : 0x3a3f4a));
        });
      });
    },
  };
})();
