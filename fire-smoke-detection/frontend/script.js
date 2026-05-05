/* ═══════════════════════════════════════════════════════════════
   FireSight – script.js
   Full client logic: tabs, drag-drop, image/video/webcam inference
═══════════════════════════════════════════════════════════════ */

const API = "http://localhost:5000";   // change if backend is deployed elsewhere

/* ─── Background canvas (floating embers) ───────────────────── */
(function initCanvas() {
  const canvas = document.getElementById("bgCanvas");
  const ctx    = canvas.getContext("2d");
  let W, H, particles = [];

  function resize() {
    W = canvas.width  = window.innerWidth;
    H = canvas.height = window.innerHeight;
  }

  function Particle() {
    this.reset = function() {
      this.x    = Math.random() * W;
      this.y    = H + Math.random() * 100;
      this.r    = Math.random() * 2 + 0.5;
      this.speed = Math.random() * 0.6 + 0.2;
      this.drift = (Math.random() - 0.5) * 0.4;
      this.alpha = Math.random() * 0.6 + 0.2;
      this.hue  = Math.random() * 30 + 10;   // 10–40° = fire
    };
    this.reset();
    this.y = Math.random() * H;  // scatter on init
  }

  for (let i = 0; i < 80; i++) particles.push(new Particle());

  function draw() {
    ctx.clearRect(0, 0, W, H);
    particles.forEach(p => {
      p.y    -= p.speed;
      p.x    += p.drift;
      p.alpha -= 0.001;
      if (p.y < -10 || p.alpha <= 0) p.reset();

      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `hsla(${p.hue}, 100%, 55%, ${p.alpha})`;
      ctx.fill();
    });
    requestAnimationFrame(draw);
  }

  window.addEventListener("resize", resize);
  resize();
  draw();
})();

/* ─── Health check ──────────────────────────────────────────── */
const dot        = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");

async function checkHealth() {
  try {
    const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(4000) });
    if (r.ok) {
      dot.className = "dot online";
      statusText.textContent = "API online";
      return true;
    }
  } catch (_) {}
  dot.className = "dot offline";
  statusText.textContent = "API offline";
  return false;
}
checkHealth();
setInterval(checkHealth, 8000);

/* ─── Toast ─────────────────────────────────────────────────── */
let toastTimer;
function toast(msg, type = "info") {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.className = `toast show ${type === "error" ? "err" : type === "ok" ? "ok" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 3500);
}

/* ─── Tabs ──────────────────────────────────────────────────── */
document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    stopWebcam();
  });
});

/* ─── Confidence slider ─────────────────────────────────────── */
const confSlider = document.getElementById("confSlider");
const confVal    = document.getElementById("confVal");
confSlider.addEventListener("input", () => {
  confVal.textContent = confSlider.value + "%";
});
function getConf() { return parseInt(confSlider.value) / 100; }

/* ─── Detection feed ────────────────────────────────────────── */
const feedSection = document.getElementById("feedSection");
const feedList    = document.getElementById("feedList");

function addFeedItem(detections, source) {
  feedSection.hidden = false;
  const time = new Date().toLocaleTimeString();

  if (!detections || detections.length === 0) {
    const el = document.createElement("div");
    el.className = "feed-item";
    el.innerHTML = `
      <span class="tag tag-none">NONE</span>
      <span style="color:var(--muted)">No fire or smoke detected in ${source}</span>
      <span class="ts">${time}</span>`;
    feedList.prepend(el);
    return;
  }

  detections.forEach(d => {
    const el  = document.createElement("div");
    el.className = "feed-item";
    const cls = d.label.toLowerCase() === "fire" ? "fire" : "smoke";
    el.innerHTML = `
      <span class="tag tag-${cls}">${d.label.toUpperCase()}</span>
      <span>BBox [${d.bbox.join(", ")}]</span>
      <span class="conf-val">${(d.confidence * 100).toFixed(1)}% conf</span>
      <span style="color:var(--muted);font-size:11px">${source}</span>
      <span class="ts">${time}</span>`;
    feedList.prepend(el);
  });

  // keep feed at 100 items max
  while (feedList.children.length > 100) feedList.removeChild(feedList.lastChild);
}

/* ─── Stats box builder ─────────────────────────────────────── */
function buildStats(detections, ms, extra = "") {
  if (!detections || detections.length === 0) {
    return `<span class="det-none">✓  No fire or smoke detected</span>  
            <span class="det-time"> · ${ms} ms</span>${extra}`;
  }
  const fire  = detections.filter(d => d.label.toLowerCase() === "fire");
  const smoke = detections.filter(d => d.label.toLowerCase() === "smoke");
  let html = "";
  if (fire.length)  html += `<span class="det-fire">🔥 Fire  ×${fire.length}  (${fire.map(d=>(d.confidence*100).toFixed(0)+"%").join(", ")})</span><br/>`;
  if (smoke.length) html += `<span class="det-smoke">💨 Smoke ×${smoke.length}  (${smoke.map(d=>(d.confidence*100).toFixed(0)+"%").join(", ")})</span><br/>`;
  html += `<span class="det-time">⏱ ${ms} ms inference</span>${extra}`;
  return html;
}

/* ═══════════════════════════════════════════════════════════════
   IMAGE DETECTION
═══════════════════════════════════════════════════════════════ */
const imgDropZone   = document.getElementById("imgDropZone");
const imgInput      = document.getElementById("imgInput");
const imgOriginal   = document.getElementById("imgOriginal");
const imgResult     = document.getElementById("imgResult");
const imgPreviewRow = document.getElementById("imgPreviewRow");
const imgRunBtn     = document.getElementById("imgRunBtn");
const imgLoader     = document.getElementById("imgLoader");
const imgStats      = document.getElementById("imgStats");
let   imgFile       = null;

imgDropZone.addEventListener("click",  () => imgInput.click());
imgDropZone.addEventListener("dragover",  e => { e.preventDefault(); imgDropZone.classList.add("drag-over"); });
imgDropZone.addEventListener("dragleave", () => imgDropZone.classList.remove("drag-over"));
imgDropZone.addEventListener("drop",  e => {
  e.preventDefault();
  imgDropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) loadImageFile(file);
});
imgInput.addEventListener("change", () => { if (imgInput.files[0]) loadImageFile(imgInput.files[0]); });

function loadImageFile(file) {
  imgFile = file;
  const url = URL.createObjectURL(file);
  imgOriginal.src = url;
  imgResult.src   = "";
  imgPreviewRow.hidden = false;
  imgRunBtn.hidden     = false;
  imgStats.hidden      = true;
  toast(`Image loaded: ${file.name}`, "ok");
}

imgRunBtn.addEventListener("click", async () => {
  if (!imgFile) return toast("No image selected", "error");

  imgLoader.hidden = false;
  imgRunBtn.hidden = true;
  imgStats.hidden  = true;

  const fd = new FormData();
  fd.append("file", imgFile);
  fd.append("conf", getConf());

  try {
    const r    = await fetch(`${API}/predict-image`, { method: "POST", body: fd });
    const data = await r.json();

    if (data.error) throw new Error(data.error);

    imgResult.src       = `data:image/png;base64,${data.image_b64}`;
    imgStats.innerHTML  = buildStats(data.detections, data.inference_ms);
    imgStats.hidden     = false;
    addFeedItem(data.detections, imgFile.name);
    toast("Detection complete!", "ok");
  } catch (e) {
    toast(`Error: ${e.message}`, "error");
  } finally {
    imgLoader.hidden = false;
    imgLoader.hidden = true;
    imgRunBtn.hidden = false;
  }
});

/* ═══════════════════════════════════════════════════════════════
   VIDEO DETECTION
═══════════════════════════════════════════════════════════════ */
const vidDropZone   = document.getElementById("vidDropZone");
const vidInput      = document.getElementById("vidInput");
const vidResult     = document.getElementById("vidResult");
const vidPreviewRow = document.getElementById("vidPreviewRow");
const vidRunBtn     = document.getElementById("vidRunBtn");
const vidLoader     = document.getElementById("vidLoader");
const vidStats      = document.getElementById("vidStats");
let   vidFile       = null;

vidDropZone.addEventListener("click",  () => vidInput.click());
vidDropZone.addEventListener("dragover",  e => { e.preventDefault(); vidDropZone.classList.add("drag-over"); });
vidDropZone.addEventListener("dragleave", () => vidDropZone.classList.remove("drag-over"));
vidDropZone.addEventListener("drop",  e => {
  e.preventDefault();
  vidDropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) loadVideoFile(file);
});
vidInput.addEventListener("change", () => { if (vidInput.files[0]) loadVideoFile(vidInput.files[0]); });

function loadVideoFile(file) {
  vidFile = file;
  vidRunBtn.hidden     = false;
  vidStats.hidden      = true;
  vidPreviewRow.hidden = true;
  toast(`Video loaded: ${file.name} (${(file.size/1024/1024).toFixed(1)} MB)`, "ok");
}

vidRunBtn.addEventListener("click", async () => {
  if (!vidFile) return toast("No video selected", "error");
  vidResult.src = "";
  vidLoader.hidden     = false;
  vidRunBtn.hidden     = true;
  vidStats.hidden      = true;
  vidPreviewRow.hidden = true;

  toast("Processing video… this may take a while ☕", "info");

  const fd = new FormData();
  fd.append("file", vidFile);
  fd.append("conf", getConf());
  fd.append("max_frames", 300);

  try {
    const r    = await fetch(`${API}/predict-video`, { method: "POST", body: fd });
    const data = await r.json();

    if (data.error) throw new Error(data.error);

    if (data.video_b64) {
      const blob = b64ToBlob(data.video_b64, "video/mp4");
      vidResult.src = URL.createObjectURL(blob);
    } else if (data.video_url) {
      vidResult.src = `${API}${data.video_url}?t=${Date.now()}`;
      vidResult.type = "video/mp4";
    }
    vidPreviewRow.hidden = false;

    const extra = `<br/><span style="color:var(--muted)">Frames: ${data.frame_count}  ·  FPS: ${data.fps}</span>`;
    // Flatten all detections for stats
    const allDets = (data.detections_per_frame || []).flat();
    const dedup   = deduplicateByLabel(allDets);
    vidStats.innerHTML = buildStats(dedup, data.total_ms, extra) +
      `<br/><span style="color:var(--muted)">🔥 Total fire detections: ${data.total_fire_detections} · 💨 Smoke: ${data.total_smoke_detections}</span>`;
    vidStats.hidden = false;

    addFeedItem(dedup, vidFile.name);
    toast("Video analysis complete!", "ok");
  } catch (e) {
    toast(`Error: ${e.message}`, "error");
  } finally {
    vidLoader.hidden = true;
    vidRunBtn.hidden = false;
  }
});

function deduplicateByLabel(dets) {
  const map = {};
  dets.forEach(d => {
    if (!map[d.label] || d.confidence > map[d.label].confidence) map[d.label] = d;
  });
  return Object.values(map);
}

function b64ToBlob(b64, mime) {
  const binary = atob(b64);
  const arr    = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) arr[i] = binary.charCodeAt(i);
  return new Blob([arr], { type: mime });
}

/* ═══════════════════════════════════════════════════════════════
   WEBCAM DETECTION
═══════════════════════════════════════════════════════════════ */
const webcamFeed     = document.getElementById("webcamFeed");
const webcamResult   = document.getElementById("webcamResult");
const webcamStartBtn = document.getElementById("webcamStartBtn");
const webcamStopBtn  = document.getElementById("webcamStopBtn");
const webcamLoader   = document.getElementById("webcamLoader");
const webcamStats    = document.getElementById("webcamStats");

let   webcamStream   = null;
let   webcamRunning  = false;
const offscreen      = document.createElement("canvas");
const FPS_INTERVAL   = 1000 / 8;   // ~8 fps to backend
let   lastFrameTime  = 0;

webcamStartBtn.addEventListener("click", startWebcam);
webcamStopBtn.addEventListener("click",  stopWebcam);

async function startWebcam() {
  const alive = await checkHealth();
  if (!alive) return toast("Backend is offline. Start the Flask server first.", "error");

  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    webcamFeed.srcObject = webcamStream;
    await webcamFeed.play();
    webcamRunning = true;
    webcamStartBtn.hidden = true;
    webcamStopBtn.hidden  = false;
    toast("Webcam started", "ok");
    requestAnimationFrame(webcamLoop);
  } catch (e) {
    toast(`Camera error: ${e.message}`, "error");
  }
}

function stopWebcam() {
  webcamRunning = false;
  if (webcamStream) {
    webcamStream.getTracks().forEach(t => t.stop());
    webcamStream = null;
  }
  webcamFeed.srcObject = null;
  webcamStartBtn.hidden = false;
  webcamStopBtn.hidden  = true;
}

async function webcamLoop(timestamp) {
  if (!webcamRunning) return;

  if (timestamp - lastFrameTime >= FPS_INTERVAL) {
    lastFrameTime = timestamp;

    // Capture frame from video
    offscreen.width  = webcamFeed.videoWidth  || 640;
    offscreen.height = webcamFeed.videoHeight || 480;
    const ctx = offscreen.getContext("2d");
    ctx.drawImage(webcamFeed, 0, 0);

    const b64 = offscreen.toDataURL("image/jpeg", 0.75).split(",")[1];

    try {
      const r    = await fetch(`${API}/predict-webcam`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frame: b64, conf: getConf() }),
        signal: AbortSignal.timeout(3000),
      });
      const data = await r.json();

      if (data.image_b64) {
        webcamResult.src = `data:image/png;base64,${data.image_b64}`;
      }

      if (data.detections && data.detections.length > 0) {
        const fire  = data.detections.filter(d => d.label.toLowerCase() === "fire");
        const smoke = data.detections.filter(d => d.label.toLowerCase() === "smoke");
        let html = "";
        if (fire.length)  html += `<span class="det-fire">🔥 Fire  ×${fire.length}</span><br/>`;
        if (smoke.length) html += `<span class="det-smoke">💨 Smoke ×${smoke.length}</span><br/>`;
        webcamStats.innerHTML = html;
        webcamStats.hidden    = false;
        addFeedItem(data.detections, "webcam");
      } else {
        webcamStats.innerHTML = `<span class="det-none">No detection</span>`;
        webcamStats.hidden    = false;
      }
    } catch (_) {
      // silently skip dropped frames
    }
  }

  requestAnimationFrame(webcamLoop);
}
