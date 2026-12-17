import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { DROP_MAX_MM, fieldColor } from "../field.js";

// The solver's settled Cusick drape (glTF from pinnal.export.write_glb, y-up, metres) on the
// 180 mm support disc, painted as a field: each vertex coloured by how far it hangs below the
// disc (mm), on a scale shared by all fabrics. Slow turntable rotation stops when you drag.
export default function DrapeViewer({ url }) {
  const host = useRef(null);
  const [state, setState] = useState("loading");

  useEffect(() => {
    const el = host.current;
    if (!el || !url) return undefined;
    setState("loading");
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x0b0d10);
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 10);
    camera.position.set(0.32, 0.24, 0.32);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, -0.045, 0);
    controls.enableDamping = true;
    controls.autoRotate = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    controls.autoRotateSpeed = 0.8;
    controls.minDistance = 0.18;
    controls.maxDistance = 0.9;
    // Until the user drags or zooms, keep the whole specimen in frame at any canvas shape: the
    // 300 mm cloth plus margin across, and its projected height (about 0.3 m from this elevated view) top to bottom.
    let userMoved = false;
    controls.addEventListener("start", () => { controls.autoRotate = false; userMoved = true; });
    const VIEW_DIR = new THREE.Vector3(0.32, 0.24, 0.32).normalize();
    const frame = () => {
      const tanV = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      const dist = Math.max(0.11 / tanV, 0.18 / (tanV * camera.aspect)); // half-height, half-width (m)
      camera.position.copy(controls.target).addScaledVector(VIEW_DIR, Math.min(controls.maxDistance, Math.max(controls.minDistance, dist)));
    };

    scene.add(new THREE.HemisphereLight(0xffffff, 0x3a3d42, 1.1));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(0.4, 0.8, 0.3);
    scene.add(sun);

    // support disc (180 mm) and pedestal, as in the drapemeter
    const metal = new THREE.MeshStandardMaterial({ color: 0x5a616b, metalness: 0.5, roughness: 0.5 });
    const grid = new THREE.PolarGridHelper(0.2, 8, 6, 64, 0x2a3038, 0x1c2128);
    grid.position.y = -0.2;
    scene.add(grid);
    const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 0.006, 64), metal);
    disc.position.y = -0.0035;
    scene.add(disc);
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.2, 24), metal);
    post.position.y = -0.105;
    scene.add(post);

    let mesh = null;
    new GLTFLoader().load(
      url,
      (gltf) => {
        mesh = gltf.scene;
        mesh.traverse((o) => {
          if (!o.isMesh) return;
          const pos = o.geometry.getAttribute("position");
          const colors = new Float32Array(pos.count * 3);
          for (let i = 0; i < pos.count; i++) {
            const dropMm = Math.max(0, -pos.getY(i) * 1000);
            colors.set(fieldColor(dropMm / DROP_MAX_MM), 3 * i);
          }
          o.geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
          o.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85,
                                                        side: THREE.DoubleSide });
        });
        scene.add(mesh);
        setState("ready");
      },
      undefined,
      () => setState("error"),
    );

    let size = "";
    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      if (!w || !h || `${w}x${h}` === size) return; // ignore repeat notifications: nothing changed
      size = `${w}x${h}`;
      renderer.setSize(w, h, false); // buffer only; CSS sizes the canvas
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
      if (!userMoved) frame();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    resize();
    let raf = 0;
    const loop = () => { controls.update(); renderer.render(scene, camera); raf = requestAnimationFrame(loop); };
    loop();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      scene.traverse((o) => { o.geometry?.dispose?.(); o.material?.dispose?.(); });
      el.removeChild(renderer.domElement);
    };
  }, [url]);

  return (
    <div className="viewer" ref={host}>
      <span className="hint">
        {state === "loading" && "Loading the simulated drape…"}
        {state === "error" && "This fabric's drape hasn't been precomputed yet."}
        {state === "ready" && "Drag to turn · scroll to zoom · 300 mm specimen on a 180 mm disc"}
      </span>
    </div>
  );
}
