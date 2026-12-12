/**
 * app/static/js/charts/pitch3d.js
 * Terrain tactique 3D Three.js (éclairage studio, pelouse rayée, nœuds de rôles GMM interactifs).
 */

import { getPalette, onThemeChange } from "../theme.js";

let scene, camera, renderer, pitchGroup, turfMesh;
let roleNodes = [];
let activeRing = null;
let selectedClusterId = null;

function createTurfTexture(colorA, colorB) {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext("2d");
  const stripes = 12;
  const w = c.width / stripes;
  for (let i = 0; i < stripes; i++) {
    ctx.fillStyle = i % 2 === 0 ? colorA : colorB;
    ctx.fillRect(i * w, 0, w, c.height);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = 4;
  return tex;
}

function makeLine(pts, material) {
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  return new THREE.Line(geo, material);
}

function makeCircle(cx, cz, radius, segments, material) {
  const pts = [];
  for (let i = 0; i <= segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    pts.push(new THREE.Vector3(cx + Math.cos(a) * radius, 0.04, cz + Math.sin(a) * radius));
  }
  return makeLine(pts, material);
}

export function initPitch3D(containerId, roles, onSelectRole) {
  const container = document.getElementById(containerId);
  if (!container || typeof THREE === "undefined") return;

  const pal = getPalette();
  const width = container.clientWidth || 720;
  const height = container.clientHeight || 460;

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);

  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(width, height);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(pal.pitchClear, 1);

  container.querySelectorAll("canvas").forEach((c) => c.remove());
  container.insertBefore(renderer.domElement, container.firstChild);

  // Studio lights
  scene.add(new THREE.AmbientLight(0xffffff, 0.72));
  const dir1 = new THREE.DirectionalLight(0xffffff, 0.85);
  dir1.position.set(10, 18, 12);
  scene.add(dir1);
  const dir2 = new THREE.DirectionalLight(0x60a5fa, 0.35);
  dir2.position.set(-10, 10, -10);
  scene.add(dir2);

  pitchGroup = new THREE.Group();
  scene.add(pitchGroup);

  const W = 14.0;
  const D = 9.0;

  // Base plinth
  const base = new THREE.Mesh(
    new THREE.BoxGeometry(W + 0.8, 0.28, D + 0.8),
    new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.7, metalness: 0.2 })
  );
  base.position.y = -0.16;
  pitchGroup.add(base);

  // Turf surface
  turfMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(W, D),
    new THREE.MeshStandardMaterial({
      map: createTurfTexture(pal.grassA, pal.grassB),
      roughness: 0.88,
      metalness: 0.04,
    })
  );
  turfMesh.rotation.x = -Math.PI / 2;
  turfMesh.position.y = 0.01;
  pitchGroup.add(turfMesh);

  // Tactical white lines
  const lm = new THREE.LineBasicMaterial({ color: pal.lineColor, transparent: true, opacity: 0.72 });
  const hx = W / 2;
  const hz = D / 2;
  pitchGroup.add(
    makeLine(
      [
        new THREE.Vector3(-hx, 0.04, -hz),
        new THREE.Vector3(hx, 0.04, -hz),
        new THREE.Vector3(hx, 0.04, hz),
        new THREE.Vector3(-hx, 0.04, hz),
        new THREE.Vector3(-hx, 0.04, -hz),
      ],
      lm
    )
  );
  pitchGroup.add(makeLine([new THREE.Vector3(0, 0.04, -hz), new THREE.Vector3(0, 0.04, hz)], lm));
  pitchGroup.add(makeCircle(0, 0, 1.35, 48, lm));

  // Penalty boxes
  const boxW = 2.25;
  const boxD = 4.6;
  [-1, 1].forEach((side) => {
    const x0 = side * hx;
    const x1 = side * (hx - boxW);
    pitchGroup.add(
      makeLine(
        [
          new THREE.Vector3(x0, 0.04, -boxD / 2),
          new THREE.Vector3(x1, 0.04, -boxD / 2),
          new THREE.Vector3(x1, 0.04, boxD / 2),
          new THREE.Vector3(x0, 0.04, boxD / 2),
        ],
        lm
      )
    );
  });

  // Role nodes
  roleNodes = [];
  roles.forEach((role) => {
    const px = (role.pitch_pos?.x || 0) * (hx - 1.1);
    const pz = (role.pitch_pos?.z || 0) * (hz - 0.9);
    const col = new THREE.Color(role.color || "#3b82f6");

    const stem = new THREE.Mesh(
      new THREE.CylinderGeometry(0.035, 0.035, 0.72, 12),
      new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.6 })
    );
    stem.position.set(px, 0.37, pz);
    pitchGroup.add(stem);

    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.38, 28, 28),
      new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: 0.25,
        roughness: 0.25,
        metalness: 0.2,
      })
    );
    sphere.position.set(px, 0.85, pz);
    sphere.userData = { role };
    pitchGroup.add(sphere);

    const halo = new THREE.Mesh(
      new THREE.RingGeometry(0.42, 0.54, 32),
      new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.45 })
    );
    halo.rotation.x = -Math.PI / 2;
    halo.position.set(px, 0.05, pz);
    pitchGroup.add(halo);

    roleNodes.push({ sphere, halo, role, baseY: 0.85 });
  });

  // Selection ring
  activeRing = new THREE.Mesh(
    new THREE.RingGeometry(0.56, 0.70, 36),
    new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
  );
  activeRing.rotation.x = -Math.PI / 2;
  activeRing.visible = false;
  pitchGroup.add(activeRing);

  // Orbit camera state
  let theta = 0.22;
  let phi = 0.82;
  let radius = 15.8;
  let dragging = false;
  let moved = false;
  let prevX = 0;
  let prevY = 0;

  function updateCamera() {
    camera.position.set(
      radius * Math.sin(phi) * Math.sin(theta),
      radius * Math.cos(phi),
      radius * Math.sin(phi) * Math.cos(theta)
    );
    camera.lookAt(0, 0.25, 0);
  }
  updateCamera();

  const dom = renderer.domElement;
  dom.addEventListener("pointerdown", (e) => {
    dragging = true;
    moved = false;
    prevX = e.clientX;
    prevY = e.clientY;
  });
  window.addEventListener("pointerup", () => {
    dragging = false;
  });
  window.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - prevX;
    const dy = e.clientY - prevY;
    if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
    theta -= dx * 0.006;
    phi = Math.max(0.35, Math.min(1.32, phi - dy * 0.005));
    prevX = e.clientX;
    prevY = e.clientY;
    updateCamera();
  });
  dom.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      radius = Math.max(10.5, Math.min(23.0, radius + e.deltaY * 0.008));
      updateCamera();
    },
    { passive: false }
  );

  // Raycast click
  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  dom.addEventListener("click", (e) => {
    if (moved) return;
    const rect = dom.getBoundingClientRect();
    mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObjects(roleNodes.map((n) => n.sphere));
    if (hits.length > 0 && onSelectRole) {
      const r = hits[0].object.userData.role;
      highlightPitchRole(r.cluster_id);
      onSelectRole(r.cluster_id);
    }
  });

  // Responsive resize
  const ro = new ResizeObserver(() => {
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (w > 0 && h > 0) {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
  });
  ro.observe(container);

  // Theme sync
  onThemeChange((_id, nextPal) => {
    if (!renderer || !turfMesh) return;
    renderer.setClearColor(nextPal.pitchClear, 1);
    turfMesh.material.map = createTurfTexture(nextPal.grassA, nextPal.grassB);
    turfMesh.material.needsUpdate = true;
  });

  // Gentle animation loop
  let t = 0;
  function animate() {
    requestAnimationFrame(animate);
    t += 0.016;
    roleNodes.forEach((n, i) => {
      const isSel = n.role.cluster_id === selectedClusterId;
      n.sphere.position.y = n.baseY + Math.sin(t * 2 + i) * 0.05 + (isSel ? 0.16 : 0);
      n.sphere.scale.setScalar(isSel ? 1.24 : 1.0);
    });
    if (!dragging) {
      theta += 0.0012;
      updateCamera();
    }
    renderer.render(scene, camera);
  }
  animate();
}

export function highlightPitchRole(clusterId) {
  selectedClusterId = clusterId;
  const node = roleNodes.find((n) => n.role.cluster_id === clusterId);
  if (node && activeRing) {
    activeRing.position.set(node.sphere.position.x, 0.06, node.sphere.position.z);
    activeRing.visible = true;
  }
}
