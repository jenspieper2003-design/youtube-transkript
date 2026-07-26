// Steuert die Schleife: Frame greifen -> an das KI-Backend schicken ->
// Punktwolke rendern -> Modell wachsen lassen.
import { Viewer } from './viewer.js';
import { CameraSource } from './camera.js';

const el = (id) => document.getElementById(id);
const ui = {
  backend: el('backend-name'), hint: el('hint'), error: el('error'),
  device: el('device'), start: el('start'), capture: el('capture'), rec: el('rec'),
  mode: el('view-mode'), size: el('point-size'), scale: el('scale'), fps: el('fps'),
  follow: el('follow'), reset: el('reset'),
  points: el('stat-points'), frames: el('stat-frames'),
  ms: el('stat-ms'), rate: el('stat-fps'),
};

const state = {
  capturing: false,
  running: false,
  notice: '',
  since: 0,
  scale: 1,
  targetFps: 8,
  tracksPose: false,
  rateWindow: [],
};

const camera = new CameraSource(el('video'));
let viewer;

/** Fehler anzeigen; ohne Argument bleibt ein dauerhafter Hinweis stehen. */
function showError(message) {
  const text = message || state.notice || '';
  ui.error.hidden = !text;
  ui.error.textContent = text;
}

function b64ToBytes(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

const toFloats = (b64) => new Float32Array(b64ToBytes(b64).buffer);

async function init() {
  const status = await fetch('/api/status').then((r) => r.json());
  const backend = status.backend;
  state.tracksPose = backend.tracks_pose;

  viewer = new Viewer(el('viewer'), status.settings.max_points);
  camera.setSize(backend.input_width, backend.input_height);

  ui.backend.textContent = backend.name;
  ui.backend.title = backend.description;
  ui.hint.textContent = backend.tracks_pose
    ? 'Bewege dich langsam durch den Raum – das Modell wächst mit.'
    : 'Ohne Pose-Tracking: Frames werden aus fester Kameraposition zusammengesetzt.';
  ui.points.textContent = status.points.toLocaleString('de-DE');

  if (backend.name === 'demo') {
    state.notice = 'Backend "demo" aktiv: grobe Heuristik statt KI-Modell. Für echte '
      + 'Rekonstruktion mit LingBot-Map starten:\n'
      + 'python run_kamera3d.py --backend lingbot --model-path ./ckpt/lingbot-map.pt';
    showError('');
  }
  await refreshDevices();
}

async function refreshDevices() {
  const cameras = await CameraSource.listCameras();
  ui.device.innerHTML = '';
  cameras.forEach((device, index) => {
    const option = document.createElement('option');
    option.value = device.deviceId;
    option.textContent = device.label || `Kamera ${index + 1}`;
    ui.device.append(option);
  });
  ui.device.disabled = cameras.length === 0;
}

async function startCamera() {
  try {
    showError('');
    await camera.start(ui.device.value || undefined);
    await refreshDevices();
    state.running = true;
    ui.start.textContent = 'Kamera stoppen';
    ui.capture.disabled = false;
    loop();
  } catch (err) {
    showError(`Kamera konnte nicht gestartet werden: ${err.message}`);
  }
}

function stopCamera() {
  camera.stop();
  state.running = false;
  setCapturing(false);
  ui.start.textContent = 'Kamera starten';
  ui.capture.disabled = true;
}

function setCapturing(on) {
  state.capturing = on;
  ui.capture.textContent = on ? 'Aufnahme stoppen' : 'Aufnahme starten';
  ui.capture.classList.toggle('active', on);
  ui.rec.hidden = !on;
}

async function sendFrame(rgb) {
  const params = new URLSearchParams({
    w: camera.width,
    h: camera.height,
    fov: camera.fieldOfView().toFixed(1),
    scale: state.scale,
    accumulate: state.capturing ? '1' : '0',
    since: state.since,
  });
  const response = await fetch(`/api/frame?${params}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: rgb,
  });
  const data = await response.json();
  if (data.error) throw new Error(data.error);
  return data;
}

function applyResult(data) {
  if (data.busy) return;

  if (data.live?.count) {
    viewer.setLive(toFloats(data.live.positions), b64ToBytes(data.live.colors));
  }
  if (data.map?.count) {
    viewer.appendMap(toFloats(data.map.positions), b64ToBytes(data.map.colors));
  }
  if (data.map) {
    state.since = data.map.seq;
    ui.points.textContent = data.map.total.toLocaleString('de-DE');
  }
  if (state.tracksPose && data.pose) {
    viewer.setPose(data.pose, ui.follow.checked);
  }
  ui.frames.textContent = data.frames;
  ui.ms.textContent = `${data.ms} ms`;

  const now = performance.now();
  state.rateWindow.push(now);
  while (state.rateWindow.length > 1 && now - state.rateWindow[0] > 3000) {
    state.rateWindow.shift();
  }
  if (state.rateWindow.length > 1) {
    const span = (now - state.rateWindow[0]) / 1000;
    ui.rate.textContent = `${((state.rateWindow.length - 1) / span).toFixed(1)} fps`;
  }
}

async function loop() {
  while (state.running) {
    const started = performance.now();
    try {
      const rgb = camera.grab();
      if (rgb) applyResult(await sendFrame(rgb));
    } catch (err) {
      showError(`Fehler bei der Verarbeitung: ${err.message}`);
      await new Promise((r) => setTimeout(r, 1000));
    }
    // Auf die Ziel-Framerate drosseln; ist die Inferenz langsamer, läuft es
    // einfach so schnell wie möglich weiter.
    const wait = 1000 / state.targetFps - (performance.now() - started);
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
  }
}

ui.start.addEventListener('click', () => (state.running ? stopCamera() : startCamera()));
ui.capture.addEventListener('click', () => setCapturing(!state.capturing));
ui.mode.addEventListener('change', () => viewer.setMode(ui.mode.value));
ui.size.addEventListener('input', () => viewer.setPointSize(Number(ui.size.value)));
ui.scale.addEventListener('input', () => { state.scale = Number(ui.scale.value); });
ui.fps.addEventListener('input', () => { state.targetFps = Number(ui.fps.value); });
ui.device.addEventListener('change', () => { if (state.running) startCamera(); });

ui.reset.addEventListener('click', async () => {
  const status = await fetch('/api/reset', { method: 'POST' }).then((r) => r.json());
  state.since = 0;
  viewer.clearMap();
  ui.points.textContent = '0';
  ui.frames.textContent = status.frames ?? 0;
});

window.addEventListener('beforeunload', () => camera.stop());

init().catch((err) => showError(`Start fehlgeschlagen: ${err.message}`));
