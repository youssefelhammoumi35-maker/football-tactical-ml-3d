import { useEffect, useRef } from "react";
import * as THREE from "three";
import { useTheme } from "@/context/ThemeContext";
import type { RoleSummary } from "@/types/api";

interface Pitch3DProps {
  roles: RoleSummary[];
  selectedRoleId: number;
  onSelectRole: (clusterId: number) => void;
}

function makeTurfTexture(colorA: string, colorB: string): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext("2d")!;
  const stripes = 12;
  const w = canvas.width / stripes;
  for (let i = 0; i < stripes; i++) {
    ctx.fillStyle = i % 2 === 0 ? colorA : colorB;
    ctx.fillRect(i * w, 0, w, canvas.height);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.anisotropy = 4;
  return tex;
}

export function Pitch3D({ roles, selectedRoleId, onSelectRole }: Pitch3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const selectedRef = useRef(selectedRoleId);
  const callbackRef = useRef(onSelectRole);
  const { palette } = useTheme();

  selectedRef.current = selectedRoleId;
  callbackRef.current = onSelectRole;

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 440;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(palette.pitchClear, 1);

    container.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0xffffff, 0.78));
    const dir = new THREE.DirectionalLight(0xffffff, 0.8);
    dir.position.set(10, 18, 12);
    scene.add(dir);

    const group = new THREE.Group();
    scene.add(group);

    const W = 14;
    const D = 9;
    const hx = W / 2;
    const hz = D / 2;

    const base = new THREE.Mesh(
      new THREE.BoxGeometry(W + 0.7, 0.25, D + 0.7),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.75 })
    );
    base.position.y = -0.15;
    group.add(base);

    const turfTex = makeTurfTexture(palette.grassA, palette.grassB);
    const turf = new THREE.Mesh(
      new THREE.PlaneGeometry(W, D),
      new THREE.MeshStandardMaterial({ map: turfTex, roughness: 0.9 })
    );
    turf.rotation.x = -Math.PI / 2;
    turf.position.y = 0.01;
    group.add(turf);

    const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.78 });
    const addLine = (pts: THREE.Vector3[]) =>
      group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), lineMat));

    addLine([
      new THREE.Vector3(-hx, 0.04, -hz),
      new THREE.Vector3(hx, 0.04, -hz),
      new THREE.Vector3(hx, 0.04, hz),
      new THREE.Vector3(-hx, 0.04, hz),
      new THREE.Vector3(-hx, 0.04, -hz),
    ]);
    addLine([new THREE.Vector3(0, 0.04, -hz), new THREE.Vector3(0, 0.04, hz)]);

    const circlePts: THREE.Vector3[] = [];
    for (let i = 0; i <= 48; i++) {
      const a = (i / 48) * Math.PI * 2;
      circlePts.push(new THREE.Vector3(Math.cos(a) * 1.35, 0.04, Math.sin(a) * 1.35));
    }
    addLine(circlePts);

    [-1, 1].forEach((side) => {
      const x0 = side * hx;
      const x1 = side * (hx - 2.25);
      addLine([
        new THREE.Vector3(x0, 0.04, -2.3),
        new THREE.Vector3(x1, 0.04, -2.3),
        new THREE.Vector3(x1, 0.04, 2.3),
        new THREE.Vector3(x0, 0.04, 2.3),
      ]);
    });

    const nodes: Array<{ sphere: THREE.Mesh; role: RoleSummary; baseY: number }> = [];
    roles.forEach((role) => {
      const px = (role.pitch_pos?.x ?? 0) * (hx - 1.1);
      const pz = (role.pitch_pos?.z ?? 0) * (hz - 0.9);
      const col = new THREE.Color(role.color || "#2563eb");

      const stem = new THREE.Mesh(
        new THREE.CylinderGeometry(0.035, 0.035, 0.72, 12),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.65 })
      );
      stem.position.set(px, 0.37, pz);
      group.add(stem);

      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.38, 28, 28),
        new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.2, roughness: 0.28 })
      );
      sphere.position.set(px, 0.85, pz);
      sphere.userData = { roleId: role.cluster_id };
      group.add(sphere);

      const halo = new THREE.Mesh(
        new THREE.RingGeometry(0.42, 0.54, 32),
        new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.48 })
      );
      halo.rotation.x = -Math.PI / 2;
      halo.position.set(px, 0.05, pz);
      group.add(halo);

      nodes.push({ sphere, role, baseY: 0.85 });
    });

    const activeRing = new THREE.Mesh(
      new THREE.RingGeometry(0.56, 0.7, 36),
      new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, transparent: true, opacity: 0.92 })
    );
    activeRing.rotation.x = -Math.PI / 2;
    group.add(activeRing);

    let theta = 0.24;
    let phi = 0.82;
    let radius = 15.6;
    let dragging = false;
    let moved = false;
    let prevX = 0;
    let prevY = 0;

    const updateCamera = () => {
      camera.position.set(
        radius * Math.sin(phi) * Math.sin(theta),
        radius * Math.cos(phi),
        radius * Math.sin(phi) * Math.cos(theta)
      );
      camera.lookAt(0, 0.25, 0);
    };
    updateCamera();

    const dom = renderer.domElement;
    const onDown = (e: PointerEvent) => {
      dragging = true;
      moved = false;
      prevX = e.clientX;
      prevY = e.clientY;
    };
    const onUp = () => {
      dragging = false;
    };
    const onMove = (e: PointerEvent) => {
      if (!dragging) return;
      const dx = e.clientX - prevX;
      const dy = e.clientY - prevY;
      if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
      theta -= dx * 0.006;
      phi = Math.max(0.35, Math.min(1.32, phi - dy * 0.005));
      prevX = e.clientX;
      prevY = e.clientY;
      updateCamera();
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      radius = Math.max(10.5, Math.min(23, radius + e.deltaY * 0.008));
      updateCamera();
    };
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();
    const onClick = (e: MouseEvent) => {
      if (moved) return;
      const rect = dom.getBoundingClientRect();
      mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(mouse, camera);
      const hits = raycaster.intersectObjects(nodes.map((n) => n.sphere));
      if (hits.length > 0) {
        callbackRef.current(hits[0].object.userData.roleId as number);
      }
    };

    dom.addEventListener("pointerdown", onDown);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointermove", onMove);
    dom.addEventListener("wheel", onWheel, { passive: false });
    dom.addEventListener("click", onClick);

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

    let rafId = 0;
    let t = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      t += 0.016;
      const sel = selectedRef.current;
      nodes.forEach((n, i) => {
        const isSel = n.role.cluster_id === sel;
        n.sphere.position.y = n.baseY + Math.sin(t * 2 + i) * 0.04 + (isSel ? 0.16 : 0);
        n.sphere.scale.setScalar(isSel ? 1.24 : 1.0);
        if (isSel) {
          activeRing.position.set(n.sphere.position.x, 0.06, n.sphere.position.z);
        }
      });
      if (!dragging) {
        theta += 0.001;
        updateCamera();
      }
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      dom.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointermove", onMove);
      dom.removeEventListener("wheel", onWheel);
      dom.removeEventListener("click", onClick);
      turfTex.dispose();
      renderer.dispose();
      dom.remove();
    };
  }, [roles, palette]);

  return (
    <div ref={containerRef} className="pitch-box">
      <div className="pitch-hint">Glisser pour pivoter • Molette pour zoomer • Cliquer un rôle GMM</div>
    </div>
  );
}
