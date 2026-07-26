// 3D-Ansicht: Live-Punktwolke des aktuellen Frames + wachsendes Modell.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export class Viewer {
  constructor(container, capacity = 600000) {
    this.capacity = capacity;
    this.mapCount = 0;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0d1117);
    this.scene.fog = new THREE.Fog(0x0d1117, 12, 45);

    this.camera = new THREE.PerspectiveCamera(60, 1, 0.01, 200);
    this.camera.position.set(0, 1.1, 3.2);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.set(0, 0, -1.5);

    const grid = new THREE.GridHelper(20, 40, 0x30363d, 0x1c2128);
    grid.position.y = -1.2;
    this.scene.add(grid, new THREE.AxesHelper(0.35));

    this.live = this.#makePoints(0.02, 0.55);
    this.map = this.#makePoints(0.02, 1.0, capacity);
    this.scene.add(this.live, this.map);

    // Zeigt an, wo die Kamera gerade steht (nur bei Backends mit Pose-Tracking).
    this.frustum = new THREE.CameraHelper(new THREE.PerspectiveCamera(60, 4 / 3, 0.12, 0.5));
    this.frustum.visible = false;
    this.scene.add(this.frustum);
    this.trail = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([]),
      new THREE.LineBasicMaterial({ color: 0x58a6ff }),
    );
    this.scene.add(this.trail);
    this.trailPoints = [];

    this.#observeResize(container);
    this.renderer.setAnimationLoop(() => {
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    });
  }

  #makePoints(size, opacity, capacity = 0) {
    const geometry = new THREE.BufferGeometry();
    if (capacity > 0) {
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(capacity * 3), 3));
      geometry.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(capacity * 3), 3, true));
      geometry.setDrawRange(0, 0);
    }
    const material = new THREE.PointsMaterial({
      size,
      vertexColors: true,
      sizeAttenuation: true,
      transparent: opacity < 1,
      opacity,
    });
    const points = new THREE.Points(geometry, material);
    points.frustumCulled = false;
    return points;
  }

  #observeResize(container) {
    const resize = () => {
      const { clientWidth: w, clientHeight: h } = container;
      if (!w || !h) return;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
    };
    new ResizeObserver(resize).observe(container);
    resize();
  }

  /** Punktwolke des aktuellen Frames ersetzen. */
  setLive(positions, colors) {
    const geometry = this.live.geometry;
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3, true));
    geometry.computeBoundingSphere();
  }

  /** Neue Modellpunkte anhängen (Delta vom Server). */
  appendMap(positions, colors) {
    const count = Math.min(positions.length / 3, this.capacity - this.mapCount);
    if (count <= 0) return;
    const geometry = this.map.geometry;
    const pos = geometry.getAttribute('position');
    const col = geometry.getAttribute('color');
    const offset = this.mapCount * 3;
    pos.array.set(positions.subarray(0, count * 3), offset);
    col.array.set(colors.subarray(0, count * 3), offset);
    this.mapCount += count;

    // Nur den neu beschriebenen Bereich hochladen, nicht den ganzen Puffer.
    for (const attribute of [pos, col]) {
      attribute.clearUpdateRanges?.();
      attribute.addUpdateRange?.(offset, count * 3);
      attribute.needsUpdate = true;
    }
    geometry.setDrawRange(0, this.mapCount);
  }

  clearMap() {
    this.mapCount = 0;
    this.map.geometry.setDrawRange(0, 0);
    this.trailPoints = [];
    this.trail.geometry.setFromPoints([]);
    this.frustum.visible = false;
  }

  /** Kamerapose (4x4, zeilenweise) anzeigen und optional verfolgen. */
  setPose(pose, follow = false) {
    if (!pose || pose.length < 16) return;
    const m = new THREE.Matrix4().set(...pose);
    const cam = this.frustum.camera;
    m.decompose(cam.position, cam.quaternion, new THREE.Vector3());
    cam.updateMatrixWorld(true);
    this.frustum.visible = true;
    this.frustum.update();

    const p = cam.position.clone();
    const last = this.trailPoints[this.trailPoints.length - 1];
    if (!last || last.distanceTo(p) > 0.02) {
      this.trailPoints.push(p);
      if (this.trailPoints.length > 2000) this.trailPoints.shift();
      this.trail.geometry.setFromPoints(this.trailPoints);
    }
    if (follow) {
      this.controls.target.lerp(p, 0.25);
    }
  }

  setPointSize(size) {
    this.live.material.size = size;
    this.map.material.size = size;
  }

  setMode(mode) {
    this.live.visible = mode === 'live' || mode === 'both';
    this.map.visible = mode === 'map' || mode === 'both';
  }
}
