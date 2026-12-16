import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RotateCcw, Play, Pause } from 'lucide-react';

interface NodeMeta {
  label: string;
  formula: string;
  role: string;
}

const NODE_SPECS: NodeMeta[] = [
  { label: 'Input Tensor x ∈ ℝ^d', formula: 'x = [days_cover, cv, lead_time, ...]', role: 'Standardized FMCG & numerical features' },
  { label: 'Covariance Eigenspace', formula: 'Σv = λv', role: 'Principal variance axes & spectral geometry' },
  { label: 'Gradient Manifold', formula: 'θ ← θ − η∇L(θ)', role: 'First-order descent trajectory' },
  { label: 'Max-Margin Hyperplane', formula: 'wᵀφ(x) + b = 0', role: 'Support vector separation boundary' },
  { label: 'Bootstrap Tree Ensemble', formula: 'P̂(y=1|x) = (1/B) Σ h_b(x)', role: 'Random Forest majority consensus' },
  { label: 'Bayesian Posterior', formula: 'P(Y|x) ∝ P(x|Y)P(Y)', role: 'Calibrated uncertainty update' },
];

function detectSoftwareWebGL(renderer: THREE.WebGLRenderer): boolean {
  try {
    const gl = renderer.getContext();
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    if (!dbg) return false;
    const raw = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) ?? '');
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(raw);
  } catch {
    return false;
  }
}

export const HeroScene3D: React.FC = () => {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const mountRef = useRef<HTMLDivElement | null>(null);
  const resetFnRef = useRef<(() => void) | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const autoRotateRef = useRef<boolean>(true);
  const visibleRef = useRef<boolean>(true);
  const [autoRotate, setAutoRotate] = useState<boolean>(true);
  const [selectedNode, setSelectedNode] = useState<NodeMeta>(NODE_SPECS[4]);
  const [webglError, setWebglError] = useState<string | null>(null);

  useEffect(() => {
    autoRotateRef.current = autoRotate;
    if (controlsRef.current) controlsRef.current.autoRotate = autoRotate;
  }, [autoRotate]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglError('WebGL is unavailable in this browser context.');
      return;
    }

    const isSoftwareGl = detectSoftwareWebGL(renderer);
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth || 520, container.clientHeight || 400);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;

    container.innerHTML = '';
    container.appendChild(renderer.domElement);
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x060b17);

    // RoomEnvironment for crisp metallic/glass reflections
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
    scene.environment = envRT.texture;
    pmrem.dispose();

    const width = container.clientWidth || 520;
    const height = container.clientHeight || 400;
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(0, 1.6, 6.4);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.enablePan = false;
    controls.minDistance = 4.2;
    controls.maxDistance = 10.5;
    controls.autoRotate = autoRotateRef.current;
    controls.autoRotateSpeed = 1.05;
    controlsRef.current = controls;

    resetFnRef.current = () => {
      camera.position.set(0, 1.6, 6.4);
      controls.target.set(0, 0, 0);
      controls.update();
    };

    // Lighting rig
    const keyLight = new THREE.DirectionalLight(0x38bdf8, 2.2);
    keyLight.position.set(4, 6, 5);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x8b5cf6, 1.8);
    rimLight.position.set(-5, -3, -4);
    scene.add(rimLight);

    const ambient = new THREE.AmbientLight(0x1e293b, 0.9);
    scene.add(ambient);

    // Composite multi-part scientific tensor-ensemble assembly
    const rootGroup = new THREE.Group();
    scene.add(rootGroup);

    // 1. Inner metallic core icosahedron + wireframe lattice
    const coreGeo = new THREE.IcosahedronGeometry(0.92, 1);
    const coreMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      metalness: 0.85,
      roughness: 0.22,
      emissive: 0x083344,
      emissiveIntensity: 0.5,
    });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    rootGroup.add(coreMesh);

    const wireGeo = new THREE.IcosahedronGeometry(1.06, 1);
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      wireframe: true,
      transparent: true,
      opacity: 0.45,
    });
    const wireMesh = new THREE.Mesh(wireGeo, wireMat);
    rootGroup.add(wireMesh);

    // 2. Three calibrated orbital torus rings (eigen-planes)
    const ringColors = [0x22d3ee, 0x3b82f6, 0x8b5cf6];
    const rings: THREE.Mesh[] = [];
    ringColors.forEach((hex, idx) => {
      const rGeo = new THREE.TorusGeometry(1.75 + idx * 0.36, 0.022, 16, 96);
      const rMat = new THREE.MeshStandardMaterial({
        color: hex,
        emissive: hex,
        emissiveIntensity: 0.35,
        metalness: 0.6,
        roughness: 0.25,
      });
      const ring = new THREE.Mesh(rGeo, rMat);
      ring.rotation.x = Math.PI * (0.28 + idx * 0.24);
      ring.rotation.y = Math.PI * (0.18 * idx);
      rootGroup.add(ring);
      rings.push(ring);
    });

    // 3. Interactive scientific nodes placed on orbital shells + connecting filaments
    const interactiveMeshes: THREE.Mesh[] = [];
    const nodePositions: THREE.Vector3[] = [];
    const nodeGeo = new THREE.OctahedronGeometry(0.18, 1);

    NODE_SPECS.forEach((spec, idx) => {
      const phi = (idx / NODE_SPECS.length) * Math.PI * 2;
      const radius = idx % 2 === 0 ? 2.15 : 2.55;
      const y = Math.sin(phi * 1.5) * 0.85;
      const pos = new THREE.Vector3(Math.cos(phi) * radius, y, Math.sin(phi) * radius);
      nodePositions.push(pos);

      const mat = new THREE.MeshStandardMaterial({
        color: idx % 3 === 0 ? 0x22d3ee : idx % 3 === 1 ? 0x3b82f6 : 0xa78bfa,
        emissive: idx % 3 === 0 ? 0x06b6d4 : idx % 3 === 1 ? 0x1d4ed8 : 0x7c3aed,
        emissiveIntensity: 0.55,
        metalness: 0.45,
        roughness: 0.2,
      });
      const nodeMesh = new THREE.Mesh(nodeGeo, mat);
      nodeMesh.position.copy(pos);
      nodeMesh.userData = { spec, baseScale: 1 };
      rootGroup.add(nodeMesh);
      interactiveMeshes.push(nodeMesh);

      // Filament to core
      const lineGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), pos]);
      const lineMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.28,
      });
      rootGroup.add(new THREE.Line(lineGeo, lineMat));
    });

    // Cross-synaptic connections between adjacent nodes
    const linkPoints: THREE.Vector3[] = [];
    for (let i = 0; i < nodePositions.length; i++) {
      const next = nodePositions[(i + 1) % nodePositions.length];
      linkPoints.push(nodePositions[i], next);
    }
    const linkGeo = new THREE.BufferGeometry().setFromPoints(linkPoints);
    const linkMat = new THREE.LineBasicMaterial({ color: 0x8b5cf6, transparent: true, opacity: 0.24 });
    rootGroup.add(new THREE.LineSegments(linkGeo, linkMat));

    // 4. Subtle deterministic feature-space starfield (BufferGeometry Points)
    const particleCount = 160;
    const positions = new Float32Array(particleCount * 3);
    let seed = 461;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < particleCount; i++) {
      const r = 2.8 + rand() * 3.0;
      const theta = rand() * Math.PI * 2;
      const phi = Math.acos(2 * rand() - 1);
      positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      positions[i * 3 + 1] = r * Math.cos(phi) * 0.72;
      positions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0x67e8f9,
      size: 0.045,
      transparent: true,
      opacity: 0.65,
    });
    const stars = new THREE.Points(starGeo, starMat);
    scene.add(stars);

    // Raycaster for mouse/touch hover & selection
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let hoveredMesh: THREE.Mesh | null = null;
    let lastCheck = 0;

    const updatePointer = (clientX: number, clientY: number) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    };

    const handlePointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastCheck < 45) return;
      lastCheck = now;
      updatePointer(e.clientX, e.clientY);
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(interactiveMeshes, false);
      if (hoveredMesh) {
        hoveredMesh.scale.setScalar(1);
      }
      if (hits.length > 0) {
        hoveredMesh = hits[0].object as THREE.Mesh;
        hoveredMesh.scale.setScalar(1.38);
        renderer.domElement.style.cursor = 'pointer';
        const spec = hoveredMesh.userData.spec as NodeMeta | undefined;
        if (spec) setSelectedNode(spec);
      } else {
        hoveredMesh = null;
        renderer.domElement.style.cursor = 'grab';
      }
    };

    const handleClick = (e: MouseEvent) => {
      updatePointer(e.clientX, e.clientY);
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(interactiveMeshes, false);
      if (hits.length > 0) {
        const spec = hits[0].object.userData.spec as NodeMeta | undefined;
        if (spec) setSelectedNode(spec);
      }
    };

    renderer.domElement.addEventListener('pointermove', handlePointerMove);
    renderer.domElement.addEventListener('click', handleClick);

    // Resize observer
    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth || 520;
      const h = container.clientHeight || 400;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    // Software-WebGL-safe frame pacing using fenceSync when available
    const gl = renderer.getContext();
    let disposed = false;
    let rafId = 0;
    const clock = new THREE.Clock();

    const afterDraw = (fn: () => void) => {
      if (disposed) return;
      if (isSoftwareGl && gl instanceof WebGL2RenderingContext) {
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (sync) {
          gl.flush();
          const poll = () => {
            if (disposed) {
              gl.deleteSync(sync);
              return;
            }
            const status = gl.clientWaitSync(sync, 0, 0);
            if (status === gl.TIMEOUT_EXPIRED) {
              setTimeout(poll, 16);
            } else {
              gl.deleteSync(sync);
              rafId = requestAnimationFrame(fn);
            }
          };
          setTimeout(poll, 16);
          return;
        }
      }
      rafId = requestAnimationFrame(fn);
    };

    // Viewport auto-pause for smooth battery/GPU efficiency
    const io = new IntersectionObserver(
      (entries) => {
        visibleRef.current = entries.some((e) => e.isIntersecting);
      },
      { threshold: 0.05 }
    );
    if (wrapperRef.current) io.observe(wrapperRef.current);

    const tick = () => {
      if (disposed) return;
      const dt = Math.min(0.05, clock.getDelta());
      if (visibleRef.current && document.visibilityState === 'visible') {
        if (autoRotateRef.current) {
          coreMesh.rotation.y += dt * 0.25;
          wireMesh.rotation.y -= dt * 0.18;
          wireMesh.rotation.x += dt * 0.1;
          rings[0].rotation.z += dt * 0.22;
          rings[1].rotation.z -= dt * 0.16;
          rings[2].rotation.x += dt * 0.14;
          stars.rotation.y += dt * 0.03;
        }
        controls.autoRotate = autoRotateRef.current;
        controls.update();
        renderer.render(scene, camera);
      }
      afterDraw(tick);
    };

    tick();

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      io.disconnect();
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointermove', handlePointerMove);
      renderer.domElement.removeEventListener('click', handleClick);
      controls.dispose();
      envRT.dispose();
      scene.traverse((obj) => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        const mat = (obj as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
      renderer.dispose();
    };
  }, []);

  if (webglError) {
    return (
      <div className="nx-panel p-6 flex flex-col items-center justify-center min-h-[380px] text-center">
        <p className="text-sm text-cyan-300 font-medium">{webglError}</p>
        <p className="text-xs text-slate-400 mt-1">All 2D Plotly laboratories and ML algorithms remain fully operational.</p>
      </div>
    );
  }

  return (
    <div ref={wrapperRef} className="nx-panel overflow-hidden flex flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-slate-800/80 bg-[#080F20]">
        <div className="flex items-center gap-2 text-xs text-slate-300">
          <span className="font-mono text-cyan-400">WEBGL 3D</span>
          <span className="text-slate-600">/</span>
          <span>Interactive Tensor &amp; Ensemble Model</span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            className={`inline-flex items-center gap-1 text-xs px-2 py-1 rounded border transition-colors ${
              autoRotate
                ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-200'
                : 'border-slate-700/80 text-slate-300 hover:border-cyan-500/50'
            }`}
            aria-label={autoRotate ? 'Pause hero 3D auto-rotation' : 'Play hero 3D auto-rotation'}
          >
            {autoRotate ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            <span>{autoRotate ? 'Pause' : 'Rotate'}</span>
          </button>
          <button
            type="button"
            onClick={() => resetFnRef.current?.()}
            className="inline-flex items-center gap-1.5 text-xs text-slate-300 hover:text-cyan-300 px-2 py-1 rounded border border-slate-700/80 hover:border-cyan-500/50 transition-colors"
            aria-label="Reset 3D camera"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset View
          </button>
        </div>
      </div>

      {/* Isolated WebGL canvas container (no backdrop-filter overlays on top of canvas) */}
      <div
        ref={mountRef}
        className="w-full h-[340px] sm:h-[390px] bg-[#060B17] touch-none"
        role="img"
        aria-label="Interactive 3D scientific neural-tensor orbital model; drag to rotate, scroll to zoom, hover or click nodes to inspect ML concepts"
      />

      {/* Opaque readout bar below canvas */}
      <div className="px-4 py-3 border-t border-slate-800/80 bg-[#091224] flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div>
          <div className="text-xs font-semibold text-cyan-300">{selectedNode.label}</div>
          <div className="text-xs text-slate-400">{selectedNode.role}</div>
        </div>
        <code className="text-xs font-mono text-violet-300 bg-slate-900/90 px-2.5 py-1 rounded border border-slate-800">
          {selectedNode.formula}
        </code>
      </div>
    </div>
  );
};
