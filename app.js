/* Self-Driving Car AI — static live demo (no server).
 * Object detection runs in the browser with ONNX Runtime Web (WASM);
 * the simulator + decision lab run on sim-core.js (port of simulator.py).
 */
const $ = (id) => document.getElementById(id);

/* iOS verdict colour: red = stop, orange = slow/caution, green = go */
function verdictColor(v) {
  if (v.indexOf("STOP") === 0) return "#FF3B30";
  if (v === "ROAD CLEAR" || v === "CRUISE" || v === "ACCELERATE" || v === "ARRIVED") return "#34C759";
  return "#FF9500";
}

$("liveBadge").textContent =
  "● LIVE · YOLOv8n in your browser (ONNX) · No server needed";

/* ---------- COCO class names (YOLOv8n was trained on these) ---------- */
const COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"];
const ROAD_OBJECTS = new Set(["person", "car", "bus", "truck", "traffic light", "stop sign", "bicycle", "motorcycle"]);
const COLOURS = {
  person: "#ff5a5a", car: "#5ab4ff", bus: "#ffc83c", truck: "#ff963c",
  "traffic light": "#78ff78", "stop sign": "#ff3c3c", bicycle: "#c878ff", motorcycle: "#ff78dc",
};

/* ---------- OBJECT DETECTION (ONNX in the browser) ---------- */
let ortSession = null;
async function getSession() {
  if (ortSession) return ortSession;
  $("detectStatus").textContent = "Loading the YOLO model (~13 MB)…";
  ort.env.wasm.wasmPaths = "./"; // same folder as vendor/ort.min.js
  ortSession = await ort.InferenceSession.create("yolov8n.onnx", { executionProviders: ["wasm"] });
  $("detectStatus").textContent = "";
  return ortSession;
}

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0 ? inter / ua : 0;
}

async function runDetection(img, name) {
  $("detectStatus").textContent = "Detecting objects in " + name + "…";
  $("detectResults").hidden = true;
  try {
    const session = await getSession();
    // preprocess: squash to 640x640, CHW, 0..1
    const pc = document.createElement("canvas");
    pc.width = pc.height = 640;
    const pctx = pc.getContext("2d");
    pctx.drawImage(img, 0, 0, 640, 640);
    const px = pctx.getImageData(0, 0, 640, 640).data;
    const input = new Float32Array(3 * 640 * 640);
    for (let i = 0; i < 640 * 640; i++) {
      input[i] = px[i * 4] / 255;
      input[640 * 640 + i] = px[i * 4 + 1] / 255;
      input[2 * 640 * 640 + i] = px[i * 4 + 2] / 255;
    }
    const tensor = new ort.Tensor("float32", input, [1, 3, 640, 640]);
    const out = await session.run({ [session.inputNames[0]]: tensor });
    const data = out[session.outputNames[0]].data; // 84 x 8400
    const N = 8400;
    let dets = [];
    for (let i = 0; i < N; i++) {
      let best = -1, bestScore = 0;
      for (let k = 0; k < 80; k++) {
        const s = data[(4 + k) * N + i];
        if (s > bestScore) { bestScore = s; best = k; }
      }
      if (bestScore < 0.25) continue;
      const cx = data[i], cy = data[N + i], w = data[2 * N + i], h = data[3 * N + i];
      dets.push({
        label: COCO[best], confidence: bestScore,
        bbox: [(cx - w / 2) * (img.naturalWidth / 640), (cy - h / 2) * (img.naturalHeight / 640),
               (cx + w / 2) * (img.naturalWidth / 640), (cy + h / 2) * (img.naturalHeight / 640)],
      });
    }
    // NMS (same class only, IoU 0.45)
    dets.sort((a, b) => b.confidence - a.confidence);
    const keep = [];
    for (const d of dets) {
      if (keep.some((k) => k.label === d.label && iou(k.bbox, d.bbox) >= 0.45)) continue;
      keep.push(d);
    }
    dets = keep;
    dets.forEach((d) => {
      const [x1, y1, x2, y2] = d.bbox;
      const cx = (x1 + x2) / 2;
      d.in_path = (0.2 * img.naturalWidth < cx && cx < 0.8 * img.naturalWidth) &&
        (y2 > 0.45 * img.naturalHeight);
      d.road_object = ROAD_OBJECTS.has(d.label);
    });

    // draw annotated image on canvas
    const cv = $("annotatedCanvas");
    cv.width = img.naturalWidth; cv.height = img.naturalHeight;
    const c = cv.getContext("2d");
    c.drawImage(img, 0, 0);
    const fs = Math.max(14, img.naturalWidth / 45);
    c.font = "bold " + fs + "px sans-serif";
    for (const d of dets) {
      const colour = COLOURS[d.label] || "#c8c8c8";
      const [x1, y1, x2, y2] = d.bbox;
      c.strokeStyle = colour; c.lineWidth = 3;
      c.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const text = d.label + " " + d.confidence.toFixed(2);
      const tw = c.measureText(text).width;
      c.fillStyle = colour;
      c.fillRect(x1, y1 - fs - 6, tw + 8, fs + 6);
      c.fillStyle = "#000";
      c.fillText(text, x1 + 4, y1 - 6);
    }

    // interpretation — what would the car do?
    const counts = {};
    dets.forEach((d) => { if (d.road_object) counts[d.label] = (counts[d.label] || 0) + 1; });
    const inPath = dets.filter((d) => d.in_path && d.road_object);
    let verdict, why;
    if (inPath.some((d) => d.label === "person")) {
      verdict = "STOP / SLOW DOWN";
      why = "A pedestrian is directly in the car's path — the car must slow down or stop until the road is clear.";
    } else if (inPath.some((d) => ["car", "bus", "truck"].includes(d.label))) {
      verdict = "SLOW DOWN";
      why = "A vehicle is directly ahead — the car must keep a safe following distance and be ready to brake.";
    } else if (dets.some((d) => d.label === "traffic light")) {
      verdict = "CHECK LIGHT";
      why = "A traffic light is visible — the car reads its colour and stops on red, slows on yellow, goes on green.";
    } else if (dets.some((d) => d.label === "stop sign")) {
      verdict = "STOP";
      why = "A stop sign is visible — the car must come to a full stop.";
    } else if (Object.keys(counts).length) {
      verdict = "PROCEED WITH CAUTION";
      why = "Objects detected on the road, but none directly in the car's path — the car keeps driving and keeps watching.";
    } else {
      verdict = "ROAD CLEAR";
      why = "No road objects detected — the car can drive at normal speed.";
    }
    const parts = Object.entries(counts).sort((a, b) => b[1] - a[1])
      .map(([k, n]) => n + " " + k + (n > 1 ? "s" : ""));
    $("verdict").textContent = verdict;
    $("verdict").style.color = verdictColor(verdict);
    $("verdictWhy").textContent = why;
    $("detectSummary").textContent = "Detected " + (parts.join(", ") || "nothing") +
      " (" + dets.length + " objects in total).";
    $("detTableBody").innerHTML = dets.map((d) =>
      `<tr><td>${d.label}</td><td>${(d.confidence * 100).toFixed(0)}%</td>` +
      `<td>${d.in_path ? "⚠️ Yes — in path" : "No"}</td></tr>`).join("") ||
      `<tr><td colspan="3">No objects detected.</td></tr>`;
    $("detectResults").hidden = false;
    $("detectStatus").textContent = "";
  } catch (e) {
    $("detectStatus").textContent = "Detection failed: " + e.message;
  }
}

function loadImageFromFile(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = URL.createObjectURL(file);
  });
}
$("imageInput").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (f) runDetection(await loadImageFromFile(f), f.name);
});
$("sampleBtn").addEventListener("click", async () => {
  const img = new Image();
  img.onload = () => runDetection(img, "sample_street.jpg");
  img.src = "sample.jpg";
});

/* ---------- SIMULATOR (sim-core.js, runs in the browser) ---------- */
const use3D = SDC3D.init($("sim3d"));
if (!use3D) { $("sim3d").hidden = true; document.querySelector(".cam-btns").hidden = true; $("simCanvas").hidden = false; }
let sim = null, frameIdx = 0, timer = null, playing = false;

const GRID_W = 24, GRID_H = 14, CELL = 34;
const H_ROADS = [3, 7, 11], V_ROADS = [4, 11, 18];
const ctx = $("simCanvas").getContext("2d");

function isRoad(x, y) { return H_ROADS.includes(y) || V_ROADS.includes(x); }

function drawFrame2D(f) {
  ctx.clearRect(0, 0, 816, 476);
  for (let y = 0; y < GRID_H; y++)
    for (let x = 0; x < GRID_W; x++)
      if (!isRoad(x, y)) { ctx.fillStyle = "#16233d"; ctx.fillRect(x * CELL, y * CELL, CELL, CELL); }
  ctx.fillStyle = "#2a2f3a";
  H_ROADS.forEach((y) => ctx.fillRect(0, y * CELL, 816, CELL));
  V_ROADS.forEach((x) => ctx.fillRect(x * CELL, 0, CELL, 476));
  ctx.strokeStyle = "#6b7280"; ctx.setLineDash([8, 10]); ctx.lineWidth = 1.5;
  H_ROADS.forEach((y) => { ctx.beginPath(); ctx.moveTo(0, y * CELL + CELL / 2); ctx.lineTo(816, y * CELL + CELL / 2); ctx.stroke(); });
  V_ROADS.forEach((x) => { ctx.beginPath(); ctx.moveTo(x * CELL + CELL / 2, 0); ctx.lineTo(x * CELL + CELL / 2, 476); ctx.stroke(); });
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(255,255,255,0.55)";
  [8, 15].forEach((x) => { for (let i = 0; i < 4; i++) ctx.fillRect(x * CELL + 4 + i * 8, 7 * CELL + 3, 4, CELL - 6); });
  for (let i = 0; i < 4; i++) ctx.fillRect(11 * CELL + 3, 3 * CELL + 4 + i * 8, CELL - 6, 4);
  if (sim && sim.route) {
    ctx.strokeStyle = "rgba(34,211,238,0.45)"; ctx.lineWidth = 2; ctx.setLineDash([3, 5]);
    ctx.beginPath();
    sim.route.forEach(([x, y], i) => { const px = x * CELL + CELL / 2, py = y * CELL + CELL / 2; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
    ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.font = "bold 11px sans-serif";
  ctx.fillStyle = "#22d3ee"; ctx.textAlign = "left";
  ctx.fillText("START", 3, 7 * CELL - 6);
  ctx.fillStyle = "#34d399"; ctx.textAlign = "right";
  ctx.fillText("🏁 GOAL", 815, 11 * CELL - 6);
  ctx.textAlign = "center";
  Object.entries(f.lights).forEach(([key, state]) => {
    const [x, y] = key.split(",").map(Number);
    ctx.fillStyle = "#0f1a30";
    ctx.fillRect(x * CELL + CELL - 12, y * CELL + 2, 10, 26);
    ctx.fillStyle = state === "red" ? "#ef4444" : state === "yellow" ? "#facc15" : "#22c55e";
    ctx.beginPath(); ctx.arc(x * CELL + CELL - 7, y * CELL + 15, 4.5, 0, 7); ctx.fill();
  });
  f.pedestrians.forEach((p) => {
    ctx.fillStyle = "#f472b6"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(p.x * CELL + CELL / 2, p.y * CELL + CELL / 2, 6, 0, 7); ctx.fill(); ctx.stroke();
  });
  f.cars.forEach((c) => {
    ctx.fillStyle = c.waiting ? "#f97316" : "#fbbf24";
    ctx.fillRect(c.x * CELL + 6, c.y * CELL + 6, CELL - 12, CELL - 12);
    ctx.strokeStyle = "#78350f"; ctx.strokeRect(c.x * CELL + 6, c.y * CELL + 6, CELL - 12, CELL - 12);
  });
  const car = f.car;
  const cx = car.x * CELL + CELL / 2, cy = car.y * CELL + CELL / 2;
  ctx.fillStyle = "rgba(34,211,238,0.12)";
  ctx.beginPath(); ctx.moveTo(cx, cy);
  const [hx, hy] = car.heading;
  ctx.lineTo(cx + hx * 150 - hy * 40, cy + hy * 150 - hx * 40);
  ctx.lineTo(cx + hx * 150 + hy * 40, cy + hy * 150 + hx * 40);
  ctx.closePath(); ctx.fill();
  ctx.fillStyle = "#22d3ee"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx, cy, 12, 0, 7); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#0b1220"; ctx.font = "bold 11px sans-serif";
  ctx.fillText("YOU", cx, cy + 4);
}

function renderFrame(f) {
  if (use3D) SDC3D.showFrame(f, sim && sim.route); else drawFrame2D(f);
  $("roTick").textContent = f.t;
  $("roSpeed").textContent = Math.round(f.car.speed * 36) + " km/h";
  const badge = $("roAction");
  badge.textContent = f.decision.action;
  badge.className = "action-badge " +
    (f.decision.action === "STOP" ? "STOP" :
     f.decision.action === "ARRIVED" ? "ARRIVED" :
     f.decision.action === "SLOW DOWN" ? "SLOW" :
     f.decision.action === "CAUTION" ? "CAUTION" : "GO");
  document.querySelectorAll("#decisionLog li[data-t]").forEach((li) => {
    li.classList.toggle("latest", +li.dataset.t <= f.t &&
      (+li.dataset.next === 9999 || +li.dataset.next > f.t));
  });
}

function showFrame(i) {
  if (!sim) return;
  frameIdx = Math.max(0, Math.min(i, sim.frames.length - 1));
  renderFrame(sim.frames[frameIdx]);
}

function stopTimer() { if (timer) { clearInterval(timer); timer = null; } playing = false; $("playBtn").textContent = "▶ Play"; }
function startTimer() {
  stopTimer();
  const interval = 300 / parseFloat($("speedSel").value);
  playing = true; $("playBtn").textContent = "⏸ Pause";
  timer = setInterval(() => {
    if (frameIdx >= sim.frames.length - 1) { stopTimer(); return; }
    showFrame(frameIdx + 1);
  }, interval);
}

$("runSimBtn").addEventListener("click", () => {
  $("simStatus").textContent = "Running simulation…";
  sim = SDC.runSimulation($("trafficSel").value, +$("seedInput").value || 7, 1.0);
  stopTimer();
  $("decisionLog").innerHTML = sim.decisions.map((x, i) =>
    `<li data-t="${x.t}" data-next="${i + 1 < sim.decisions.length ? sim.decisions[i + 1].t : 9999}">` +
    `<span class="t">t=${x.t}</span> <b>${x.action}</b> — ${x.reason}</li>`).join("");
  const s = sim.summary;
  $("simSummary").hidden = false;
  const distM = sim.route ? (sim.route.length - 1) * 5 : 0;
  $("simSummary").innerHTML =
    `<b>Trip ${s.arrived ? "complete ✅" : "incomplete"}</b> — ${s.ticks} ticks · ${distM} m trip · ` +
    `${s.stops} full stops · ${s.slow_downs} slow-downs/cautions · ${s.decisions_count} decision changes. ` +
    `Change the seed for a different traffic scenario.`;
  $("simStatus").textContent = "";
  $("playBtn").disabled = false;
  showFrame(0);
  startTimer();
});
$("playBtn").addEventListener("click", () => { playing ? stopTimer() : startTimer(); });
$("speedSel").addEventListener("change", () => { if (playing) startTimer(); });
renderFrame({ t: 0, car: { x: 0, y: 7, heading: [1, 0], speed: 0 },
  cars: [], pedestrians: [], lights: {}, decision: { action: "—" } });

/* ---------- DECISION LAB (same engine as the simulator) ---------- */
function bindRange(id, valId, fmt) {
  $(id).addEventListener("input", (e) => { $(valId).textContent = fmt(parseFloat(e.target.value)); });
}
bindRange("labPedDist", "labPedDistVal", (v) => (v * 5) + " m");
bindRange("labLightDist", "labLightDistVal", (v) => (v * 5) + " m");
bindRange("labVehDist", "labVehDistVal", (v) => (v * 5) + " m");
bindRange("labInterDist", "labInterDistVal", (v) => (v * 5) + " m");
bindRange("labSpeed", "labSpeedVal", (v) => Math.round(v * 36) + " km/h");

$("decideBtn").addEventListener("click", () => {
  const [action, reason] = SDC.decide({
    pedestrian_ahead: $("labPed").checked, pedestrian_dist: +$("labPedDist").value,
    light_ahead: $("labLight").value || null, light_dist: +$("labLightDist").value,
    vehicle_ahead: $("labVeh").checked, vehicle_dist: +$("labVehDist").value,
    intersection_ahead: $("labInter").checked, intersection_dist: +$("labInterDist").value,
    rain: $("labRain").checked, speed: +$("labSpeed").value, speed_limit: 1.0,
  });
  $("labAction").textContent = action;
  $("labAction").style.color = verdictColor(action);
  $("labReason").textContent = reason;
});
