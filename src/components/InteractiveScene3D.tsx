import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Play, Pause, RotateCcw, Box, Info } from 'lucide-react';
import { SeededRNG } from '../lib/rng';
import { jacobiEigenSymmetric, solveLinearSystem } from '../lib/linalg';
import { runKMeans } from '../algorithms/kmeans/engine';
import { PND_SYNTHETIC_SKUS, type PndSkuRecord } from '../data/nexoraData';
import { engineerPndFeatures } from '../lib/pndEngine';

export type SceneVariant =
  | 'decision-space'
  | 'linear-regression'
  | 'logistic-regression'
  | 'svm-hyperplane'
  | 'pca-projection'
  | 'kmeans-clusters'
  | 'decision-tree-rf'
  | 'neural-network'
  | 'xgboost-boosting'
  | 'knn-neighborhood'
  | 'naive-bayes-gaussians'
  | 'gradient-descent'
  | 'loss-manifold'
  | 'linear-algebra-transform'
  | 'probability-bayes'
  | 'distance-metrics'
  | 'bias-variance'
  | 'rl-gridworld'
  | 'pnd-stockout-surface'
  | 'confusion-3d'
  | 'roc-3d-volume'
  | 'custom-scatter-3d';

export interface CustomScatterPoint3D {
  x: number;
  y: number;
  z: number;
  label: string;
  classId: number;
}

export interface InteractiveScene3DProps {
  variant: SceneVariant;
  title?: string;
  p1?: number;
  p2?: number;
  p3?: number;
  height?: number;
  axisLabels?: [string, string, string];
  limitationNote?: string;
  customPoints?: CustomScatterPoint3D[];
  confusionCounts?: { tp: number; fp: number; fn: number; tn: number };
  pndRecords?: Array<{ record: PndSkuRecord; probability: number; riskTier: 'Low' | 'Medium' | 'High' }>;
  onTelemetry?: (text: string) => void;
  className?: string;
}

interface LegendEntry {
  color: string;
  label: string;
}

interface AnimatedRig {
  update: (elapsed: number, dt: number) => void;
}

function detectSoftwareGl(renderer: THREE.WebGLRenderer): boolean {
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (!ext) return false;
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(
      String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? '')
    );
  } catch {
    return false;
  }
}

function createTextSprite(text: string, color = '#93c5fd'): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = 'rgba(6, 11, 23, 0.78)';
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(12, 10, 232, 44, 10);
    ctx.fill();
    ctx.stroke();

    ctx.font = 'bold 24px JetBrains Mono, monospace';
    ctx.fillStyle = color;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text.slice(0, 16), 128, 33);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(1.25, 0.32, 1);
  return sprite;
}

function addLabeledAxes(
  group: THREE.Group,
  labels: [string, string, string],
  halfLen = 2.65
): void {
  const origin = new THREE.Vector3(-halfLen, -1.65, -halfLen);
  const axisLen = halfLen * 2;
  const specs: Array<{ dir: THREE.Vector3; color: number; label: string; hex: string }> = [
    { dir: new THREE.Vector3(1, 0, 0), color: 0x22d3ee, label: labels[0], hex: '#22d3ee' },
    { dir: new THREE.Vector3(0, 1, 0), color: 0xa78bfa, label: labels[1], hex: '#c4b5fd' },
    { dir: new THREE.Vector3(0, 0, 1), color: 0x34d399, label: labels[2], hex: '#6ee7b7' },
  ];

  const grid = new THREE.GridHelper(axisLen, 12, 0x1e3a5f, 0x0f1a31);
  grid.position.y = -1.65;
  group.add(grid);

  specs.forEach((s) => {
    const len = s.dir.y === 1 ? 3.5 : axisLen;
    const arrow = new THREE.ArrowHelper(s.dir, origin, len, s.color, 0.2, 0.11);
    group.add(arrow);
    const sprite = createTextSprite(s.label, s.hex);
    const tip = origin.clone().add(s.dir.clone().multiplyScalar(len + 0.36));
    sprite.position.copy(tip);
    group.add(sprite);
  });
}

function getDefaultMeta(variant: SceneVariant): {
  axes: [string, string, string];
  legend: LegendEntry[];
} {
  switch (variant) {
    case 'decision-space':
      return {
        axes: ['Feature X1', 'Feature X3', 'Feature X2'],
        legend: [
          { color: '#22d3ee', label: 'Class 0' },
          { color: '#f59e0b', label: 'Class 1' },
          { color: '#8b5cf6', label: 'Decision Surface' },
        ],
      };
    case 'linear-regression':
      return {
        axes: ['X1', 'Target Y', 'X2'],
        legend: [
          { color: '#22d3ee', label: 'OLS Plane' },
          { color: '#38bdf8', label: 'Observations' },
          { color: '#f43f5e', label: 'Residual Error' },
        ],
      };
    case 'logistic-regression':
      return {
        axes: ['X1', 'P(y=1|x)', 'X2'],
        legend: [
          { color: '#22d3ee', label: 'High Prob' },
          { color: '#6366f1', label: 'Low Prob' },
          { color: '#f59e0b', label: 'P = 0.50 Boundary' },
        ],
      };
    case 'svm-hyperplane':
      return {
        axes: ['X1', 'X3', 'X2'],
        legend: [
          { color: '#22d3ee', label: 'Positive (+1)' },
          { color: '#f59e0b', label: 'Negative (-1)' },
          { color: '#8b5cf6', label: '±1 Margins' },
          { color: '#ffffff', label: 'Support Vectors' },
        ],
      };
    case 'pca-projection':
      return {
        axes: ['X1', 'X3', 'X2'],
        legend: [
          { color: '#22d3ee', label: 'PC1 Axis' },
          { color: '#8b5cf6', label: 'PC2 Axis' },
          { color: '#f59e0b', label: 'PC3 Axis' },
          { color: '#10b981', label: '2D Projected Points' },
        ],
      };
    case 'kmeans-clusters':
      return {
        axes: ['X1', 'X3', 'X2'],
        legend: [
          { color: '#22d3ee', label: 'Cluster 1' },
          { color: '#8b5cf6', label: 'Cluster 2' },
          { color: '#10b981', label: 'Cluster 3+' },
          { color: '#ffffff', label: 'Centroids μ_k' },
        ],
      };
    case 'decision-tree-rf':
      return {
        axes: ['Split Axis', 'Tree Depth', 'Feature Imp.'],
        legend: [
          { color: '#f59e0b', label: 'Root / High Impurity' },
          { color: '#8b5cf6', label: 'Internal Split' },
          { color: '#22d3ee', label: 'Pure Leaf' },
          { color: '#10b981', label: 'Importance Bar' },
        ],
      };
    case 'neural-network':
      return {
        axes: ['Layer Depth', 'Neuron Index', 'Spatial Z'],
        legend: [
          { color: '#22d3ee', label: 'Input Layer' },
          { color: '#8b5cf6', label: 'Hidden Layers' },
          { color: '#10b981', label: 'Output Layer' },
          { color: '#fde047', label: 'Live Signal Pulse' },
        ],
      };
    case 'xgboost-boosting':
      return {
        axes: ['X1', 'Boosted Margin', 'X2'],
        legend: [
          { color: '#22d3ee', label: 'Boosted Surface' },
          { color: '#10b981', label: 'Class +1' },
          { color: '#f43f5e', label: 'Residual Needles' },
        ],
      };
    case 'knn-neighborhood':
      return {
        axes: ['X1', 'X3', 'X2'],
        legend: [
          { color: '#22d3ee', label: 'Class 0' },
          { color: '#f59e0b', label: 'Class 1' },
          { color: '#f43f5e', label: 'Query Point x*' },
          { color: '#a78bfa', label: 'k-Radius Sphere' },
        ],
      };
    case 'naive-bayes-gaussians':
      return {
        axes: ['X1', 'X3', 'X2'],
        legend: [
          { color: '#22d3ee', label: 'Class 0 Gaussian' },
          { color: '#f59e0b', label: 'Class 1 Gaussian' },
          { color: '#a78bfa', label: '2σ Ellipsoid Shell' },
        ],
      };
    case 'gradient-descent':
      return {
        axes: ['w1', 'Loss L(w)', 'w2'],
        legend: [
          { color: '#3b82f6', label: 'Loss Bowl' },
          { color: '#f59e0b', label: 'Descent Path' },
          { color: '#10b981', label: 'Converged w*' },
        ],
      };
    case 'loss-manifold':
      return {
        axes: ['w1', 'Objective L', 'w2'],
        legend: [
          { color: '#22d3ee', label: 'Low Loss Basin' },
          { color: '#8b5cf6', label: 'Mid Elevation' },
          { color: '#f43f5e', label: 'High Penalty Ridge' },
        ],
      };
    case 'linear-algebra-transform':
      return {
        axes: ['e1 (X)', 'e2 (Y)', 'e3 (Z)'],
        legend: [
          { color: '#64748b', label: 'Unit Cube' },
          { color: '#22d3ee', label: 'Transformed A·Cube' },
          { color: '#f59e0b', label: 'Eigenvector v1' },
        ],
      };
    case 'probability-bayes':
      return {
        axes: ['X1', 'Density P(x)', 'X2'],
        legend: [
          { color: '#22d3ee', label: 'Peak Posterior' },
          { color: '#8b5cf6', label: 'Tail Density' },
          { color: '#10b981', label: 'Mean Vector μ' },
        ],
      };
    case 'distance-metrics':
      return {
        axes: ['Δx1', 'Δx2', 'Δx3'],
        legend: [
          { color: '#f59e0b', label: 'L1 Manhattan (Octahedron)' },
          { color: '#22d3ee', label: 'L2 Euclidean (Sphere)' },
          { color: '#8b5cf6', label: 'L∞ Chebyshev (Cube)' },
        ],
      };
    case 'bias-variance':
      return {
        axes: ['Complexity', 'Total Error', 'Noise σ'],
        legend: [
          { color: '#10b981', label: 'Optimal Sweet Spot' },
          { color: '#f59e0b', label: 'Underfit Bias Wall' },
          { color: '#f43f5e', label: 'Overfit Variance Ridge' },
        ],
      };
    case 'rl-gridworld':
      return {
        axes: ['Col X', 'Value V*(s)', 'Row Z'],
        legend: [
          { color: '#10b981', label: 'Goal Peak (+10)' },
          { color: '#22d3ee', label: 'Optimal Policy Path' },
          { color: '#f43f5e', label: 'Hazard Pit (-10)' },
        ],
      };
    case 'pnd-stockout-surface':
      return {
        axes: ['Days Cover', 'Lead Time (d)', 'Demand CV'],
        legend: [
          { color: '#10b981', label: 'Low Risk SKU' },
          { color: '#f59e0b', label: 'Medium Risk SKU' },
          { color: '#f43f5e', label: 'High Risk SKU' },
        ],
      };
    case 'confusion-3d':
      return {
        axes: ['Predicted', 'Count', 'Actual'],
        legend: [
          { color: '#10b981', label: 'TP / TN (Correct)' },
          { color: '#f59e0b', label: 'False Positive' },
          { color: '#f43f5e', label: 'False Negative' },
        ],
      };
    case 'roc-3d-volume':
      return {
        axes: ['FPR', 'TPR (Recall)', 'Threshold τ'],
        legend: [
          { color: '#22d3ee', label: '3D ROC Trajectory' },
          { color: '#8b5cf6', label: 'AUC Curtain' },
          { color: '#64748b', label: 'Random Diagonal' },
        ],
      };
    default:
      return {
        axes: ['X', 'Y', 'Z'],
        legend: [
          { color: '#22d3ee', label: 'Class 0 / Low' },
          { color: '#f59e0b', label: 'Class 1 / High' },
        ],
      };
  }
}

export const InteractiveScene3D: React.FC<InteractiveScene3DProps> = ({
  variant,
  title,
  p1 = 0.5,
  p2 = 0.5,
  p3 = 0.5,
  height = 380,
  axisLabels,
  limitationNote,
  customPoints,
  confusionCounts,
  pndRecords,
  onTelemetry,
  className = '',
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasHostRef = useRef<HTMLDivElement | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const autoRotateRef = useRef<boolean>(true);
  const isVisibleRef = useRef<boolean>(true);
  const onTelemetryRef = useRef(onTelemetry);
  onTelemetryRef.current = onTelemetry;

  const [autoRotate, setAutoRotate] = useState<boolean>(true);
  const [hoveredTip, setHoveredTip] = useState<string>('');
  const [telemetry, setTelemetry] = useState<string>('');
  const [webglError, setWebglError] = useState<string | null>(null);

  const meta = useMemo(() => getDefaultMeta(variant), [variant]);
  const resolvedAxes = axisLabels ?? meta.axes;

  useEffect(() => {
    autoRotateRef.current = autoRotate;
    if (controlsRef.current) {
      controlsRef.current.autoRotate = autoRotate;
    }
  }, [autoRotate]);

  const handleResetView = () => {
    if (cameraRef.current && controlsRef.current) {
      cameraRef.current.position.set(5.1, 3.7, 5.5);
      controlsRef.current.target.set(0, -0.1, 0);
      controlsRef.current.update();
    }
  };

  useEffect(() => {
    const wrapper = containerRef.current;
    const host = canvasHostRef.current;
    if (!wrapper || !host) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    } catch {
      setWebglError('WebGL could not be initialized on this browser.');
      return;
    }

    const isSoftwareGl = detectSoftwareGl(renderer);
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    const initW = host.clientWidth || 640;
    const initH = host.clientHeight || height;
    renderer.setSize(initW, initH);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;

    host.innerHTML = '';
    host.appendChild(renderer.domElement);
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.cursor = 'grab';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x050915);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
    scene.environment = envRT.texture;
    pmrem.dispose();

    const camera = new THREE.PerspectiveCamera(44, initW / initH, 0.1, 100);
    camera.position.set(5.1, 3.7, 5.5);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.065;
    controls.minDistance = 2.6;
    controls.maxDistance = 15;
    controls.target.set(0, -0.1, 0);
    controls.autoRotate = autoRotateRef.current;
    controls.autoRotateSpeed = 1.15;
    controlsRef.current = controls;

    // Lighting rig
    const key = new THREE.DirectionalLight(0xe0f2fe, 2.1);
    key.position.set(6, 9, 6);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0x8b5cf6, 1.3);
    fill.position.set(-6, 3, -5);
    scene.add(fill);
    scene.add(new THREE.AmbientLight(0x334155, 0.85));

    const contentGroup = new THREE.Group();
    scene.add(contentGroup);
    addLabeledAxes(contentGroup, resolvedAxes);

    const interactiveMeshes: THREE.Object3D[] = [];
    const animRigs: AnimatedRig[] = [];
    const rng = new SeededRNG(461);
    let summary = '';

    // =========================================================================
    // BESPOKE MATHEMATICAL 3D SCENE BUILDERS (22 DISTINCT VARIANTS)
    // =========================================================================
    if (variant === 'decision-space') {
      const tilt = (p1 - 0.5) * 1.1;
      const spread = 0.35 + p2 * 0.6;
      const surfGeo = new THREE.PlaneGeometry(4.8, 4.8, 20, 20);
      surfGeo.rotateX(-Math.PI / 2);
      const pos = surfGeo.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const z = pos.getZ(i);
        pos.setY(i, 0.32 * Math.sin(x * 0.9 + tilt) * Math.cos(z * 0.8) + tilt * 0.35 * x);
      }
      surfGeo.computeVertexNormals();
      contentGroup.add(
        new THREE.Mesh(
          surfGeo,
          new THREE.MeshStandardMaterial({
            color: 0x8b5cf6,
            transparent: true,
            opacity: 0.36,
            side: THREE.DoubleSide,
            roughness: 0.25,
          })
        )
      );
      contentGroup.add(
        new THREE.Mesh(
          surfGeo,
          new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true, transparent: true, opacity: 0.24 })
        )
      );

      const sphGeo = new THREE.SphereGeometry(0.09, 14, 14);
      const m0 = new THREE.MeshStandardMaterial({ color: 0x22d3ee, emissive: 0x0891b2, emissiveIntensity: 0.4 });
      const m1 = new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0xb45309, emissiveIntensity: 0.4 });
      let c0 = 0;
      let c1 = 0;
      for (let i = 0; i < 84; i++) {
        const x = (rng.next() - 0.5) * 4.2;
        const z = (rng.next() - 0.5) * 4.2;
        const boundaryY = 0.32 * Math.sin(x * 0.9 + tilt) * Math.cos(z * 0.8) + tilt * 0.35 * x;
        const cls = i % 2 === 0 ? 1 : 0;
        const y = Math.max(-1.45, Math.min(1.8, boundaryY + (cls === 1 ? 1 : -1) * (0.28 + rng.next() * spread)));
        if (cls === 0) c0++;
        else c1++;
        const mesh = new THREE.Mesh(sphGeo, cls === 0 ? m0 : m1);
        mesh.position.set(x, y, z);
        mesh.userData.tooltip = `Class ${cls} · X1=${x.toFixed(2)}, X2=${z.toFixed(2)}, X3=${y.toFixed(2)}`;
        contentGroup.add(mesh);
        interactiveMeshes.push(mesh);
      }
      summary = `3D Decision Space separating ${c0} Class-0 and ${c1} Class-1 samples across nonlinear boundary manifold.`;
    } else if (variant === 'linear-regression') {
      const slopeX1 = 0.45 + (p1 - 0.5) * 0.9;
      const noise = 0.12 + p2 * 0.65;
      const pts: Array<[number, number, number]> = [];
      for (let i = 0; i < 48; i++) {
        const x1 = (rng.next() - 0.5) * 4.0;
        const x2 = (rng.next() - 0.5) * 4.0;
        const y = 0.1 + slopeX1 * x1 - 0.38 * x2 + rng.normal(0, noise);
        pts.push([x1, Math.max(-1.45, Math.min(1.85, y)), x2]);
      }

      // Exact 3x3 OLS Normal Equation: y = w0 + w1*x1 + w2*x2
      const XtX = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ];
      const Xty = [0, 0, 0];
      for (const [x1, y, x2] of pts) {
        const row = [1, x1, x2];
        for (let r = 0; r < 3; r++) {
          Xty[r] += row[r] * y;
          for (let c = 0; c < 3; c++) XtX[r][c] += row[r] * row[c];
        }
      }
      XtX[1][1] += 1e-4;
      XtX[2][2] += 1e-4;
      const [w0, w1, w2] = solveLinearSystem(XtX, Xty);

      // Render fitted regression plane
      const planeGeo = new THREE.PlaneGeometry(4.4, 4.4, 16, 16);
      planeGeo.rotateX(-Math.PI / 2);
      const pos = planeGeo.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        const x1 = pos.getX(i);
        const x2 = pos.getZ(i);
        pos.setY(i, w0 + w1 * x1 + w2 * x2);
      }
      planeGeo.computeVertexNormals();
      contentGroup.add(
        new THREE.Mesh(
          planeGeo,
          new THREE.MeshStandardMaterial({
            color: 0x22d3ee,
            transparent: true,
            opacity: 0.38,
            side: THREE.DoubleSide,
            roughness: 0.2,
          })
        )
      );
      contentGroup.add(
        new THREE.Mesh(
          planeGeo,
          new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.25 })
        )
      );

      // Points + crimson residual vertical error needles
      const sphGeo = new THREE.SphereGeometry(0.08, 12, 12);
      const ptMat = new THREE.MeshStandardMaterial({ color: 0x67e8f9, emissive: 0x0284c7, emissiveIntensity: 0.4 });
      const residCoords: number[] = [];
      let sse = 0;
      const yMean = pts.reduce((s, p) => s + p[1], 0) / pts.length;
      let sst = 0;
      pts.forEach(([x1, y, x2], idx) => {
        const yHat = w0 + w1 * x1 + w2 * x2;
        const err = y - yHat;
        sse += err * err;
        sst += (y - yMean) ** 2;
        const mesh = new THREE.Mesh(sphGeo, ptMat);
        mesh.position.set(x1, y, x2);
        mesh.userData.tooltip = `Obs #${idx + 1} · X1=${x1.toFixed(2)}, X2=${x2.toFixed(2)}, Y=${y.toFixed(2)}, Ŷ=${yHat.toFixed(2)} (err=${err.toFixed(2)})`;
        contentGroup.add(mesh);
        interactiveMeshes.push(mesh);
        residCoords.push(x1, y, x2, x1, yHat, x2);
      });
      const residGeo = new THREE.BufferGeometry();
      residGeo.setAttribute('position', new THREE.Float32BufferAttribute(residCoords, 3));
      contentGroup.add(new THREE.LineSegments(residGeo, new THREE.LineBasicMaterial({ color: 0xf43f5e })));

      const rmse = Math.sqrt(sse / pts.length);
      const r2 = 1 - sse / Math.max(1e-8, sst);
      summary = `3D OLS Plane: Ŷ = ${w0.toFixed(2)} + ${w1.toFixed(2)}X₁ + ${w2.toFixed(2)}X₂ · RMSE=${rmse.toFixed(3)} · R²=${r2.toFixed(3)}.`;
    } else if (variant === 'logistic-regression') {
      const steepness = 0.8 + p1 * 2.4;
      const bias = (p2 - 0.5) * 2.0;
      const geo = new THREE.PlaneGeometry(4.6, 4.6, 30, 30);
      geo.rotateX(-Math.PI / 2);
      const pos = geo.attributes.position;
      const colors = new Float32Array(pos.count * 3);
      const c = new THREE.Color();
      for (let i = 0; i < pos.count; i++) {
        const x1 = pos.getX(i);
        const x2 = pos.getZ(i);
        const z = steepness * (0.85 * x1 + 0.55 * x2) + bias;
        const prob = 1 / (1 + Math.exp(-z));
        pos.setY(i, -1.2 + prob * 2.5);
        c.setHSL(0.66 - prob * 0.16, 0.88, 0.42 + prob * 0.16);
        colors[i * 3] = c.r;
        colors[i * 3 + 1] = c.g;
        colors[i * 3 + 2] = c.b;
      }
      geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      geo.computeVertexNormals();
      contentGroup.add(
        new THREE.Mesh(
          geo,
          new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.3, metalness: 0.15, side: THREE.DoubleSide })
        )
      );

      // P = 0.5 threshold plane
      const threshPlane = new THREE.Mesh(
        new THREE.PlaneGeometry(4.6, 4.6),
        new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true, transparent: true, opacity: 0.25 })
      );
      threshPlane.rotation.x = -Math.PI / 2;
      threshPlane.position.y = -1.2 + 0.5 * 2.5;
      contentGroup.add(threshPlane);

      const sphGeo = new THREE.SphereGeometry(0.08, 12, 12);
      const m0 = new THREE.MeshStandardMaterial({ color: 0x818cf8 });
      const m1 = new THREE.MeshStandardMaterial({ color: 0x22d3ee, emissive: 0x06b6d4, emissiveIntensity: 0.35 });
      for (let i = 0; i < 50; i++) {
        const x1 = (rng.next() - 0.5) * 4.0;
        const x2 = (rng.next() - 0.5) * 4.0;
        const prob = 1 / (1 + Math.exp(-(steepness * (0.85 * x1 + 0.55 * x2) + bias)));
        const cls = prob + rng.normal(0, 0.14) >= 0.5 ? 1 : 0;
        const mesh = new THREE.Mesh(sphGeo, cls === 1 ? m1 : m0);
        mesh.position.set(x1, cls === 1 ? 1.35 : -1.22, x2);
        mesh.userData.tooltip = `Observed y=${cls} · σ(z)=${(prob * 100).toFixed(1)}% at (${x1.toFixed(2)}, ${x2.toFixed(2)})`;
        contentGroup.add(mesh);
        interactiveMeshes.push(mesh);
      }
      summary = `3D Logistic Sigmoid Surface with steepness k=${steepness.toFixed(2)}, bias b=${bias.toFixed(2)}, and P=0.50 boundary plane.`;
    } else if (variant === 'svm-hyperplane') {
      const tilt = (p1 - 0.5) * 1.1;
      const marginHalf = 0.32 + p2 * 0.72;
      const planeGeo = new THREE.PlaneGeometry(4.6, 4.6);
      const mainPlane = new THREE.Mesh(
        planeGeo,
        new THREE.MeshStandardMaterial({
          color: 0x22d3ee,
          transparent: true,
          opacity: 0.42,
          side: THREE.DoubleSide,
          roughness: 0.2,
        })
      );
      mainPlane.rotation.set(Math.PI / 2 + tilt, 0.25, 0);
      contentGroup.add(mainPlane);

      const normal = new THREE.Vector3(0, 1, 0).applyEuler(mainPlane.rotation).normalize();
      [-1, 1].forEach((sign) => {
        const mPlane = new THREE.Mesh(
          planeGeo,
          new THREE.MeshBasicMaterial({ color: 0x8b5cf6, wireframe: true, transparent: true, opacity: 0.34 })
        );
        mPlane.rotation.copy(mainPlane.rotation);
        mPlane.position.copy(normal.clone().multiplyScalar(sign * marginHalf));
        contentGroup.add(mPlane);
      });

      const sphGeo = new THREE.SphereGeometry(0.09, 14, 14);
      const matA = new THREE.MeshStandardMaterial({ color: 0x22d3ee, emissive: 0x0891b2, emissiveIntensity: 0.4 });
      const matB = new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0xb45309, emissiveIntensity: 0.4 });
      const svMat = new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true });
      const halos: THREE.Mesh[] = [];
      let svCount = 0;

      for (let i = 0; i < 64; i++) {
        const cls = i < 32 ? 1 : -1;
        const u = (rng.next() - 0.5) * 3.5;
        const v = (rng.next() - 0.5) * 3.5;
        const dist = marginHalf + 0.06 + rng.next() * 1.1;
        const pt = new THREE.Vector3(u, 0, v)
          .applyEuler(new THREE.Euler(tilt, 0.25, 0))
          .add(normal.clone().multiplyScalar(cls * dist));
        const mesh = new THREE.Mesh(sphGeo, cls === 1 ? matA : matB);
        mesh.position.copy(pt);
        const isSv = dist < marginHalf + 0.26;
        mesh.userData.tooltip = `${isSv ? 'Support Vector · ' : ''}Class ${cls > 0 ? '+1' : '-1'} · Margin Dist=${dist.toFixed(2)}`;
        contentGroup.add(mesh);
        interactiveMeshes.push(mesh);
        if (isSv) {
          svCount++;
          const halo = new THREE.Mesh(new THREE.SphereGeometry(0.155, 10, 10), svMat);
          halo.position.copy(pt);
          contentGroup.add(halo);
          halos.push(halo);
        }
      }
      animRigs.push({
        update: (elapsed) => {
          const s = 1 + 0.14 * Math.sin(elapsed * 3.2);
          halos.forEach((h) => h.scale.setScalar(s));
        },
      });
      summary = `3D SVM Hyperplane · Geometric Margin = ${(2 * marginHalf).toFixed(2)} · ${svCount} active Support Vectors.`;
    } else if (variant === 'pca-projection') {
      const stretch = 1.2 + p1 * 2.0;
      const collapse = p2; // 0 = original 3D, 1 = projected onto PC1-PC2 plane
      const n = 85;
      const pts: number[][] = [];
      for (let i = 0; i < n; i++) {
        const u = rng.normal(0, stretch * 0.55);
        const v = rng.normal(0, 0.85);
        const w = rng.normal(0, 0.38);
        const x = 0.78 * u - 0.55 * v + 0.28 * w;
        const y = 0.48 * u + 0.78 * v - 0.38 * w;
        const z = 0.38 * u + 0.25 * v + 0.88 * w;
        pts.push([x, y, z]);
      }
      const mean = [0, 1, 2].map((d) => pts.reduce((s, r) => s + r[d], 0) / n);
      const cov = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ];
      for (const r of pts) {
        for (let a = 0; a < 3; a++) {
          for (let b = 0; b < 3; b++) {
            cov[a][b] += ((r[a] - mean[a]) * (r[b] - mean[b])) / (n - 1);
          }
        }
      }
      const eig = jacobiEigenSymmetric(cov);
      const totalVar = eig.eigenvalues.reduce((a, b) => a + Math.max(0, b), 0) || 1;
      const v1 = new THREE.Vector3(...eig.eigenvectors[0]).normalize();
      const v2 = new THREE.Vector3(...eig.eigenvectors[1]).normalize();
      const v3 = new THREE.Vector3(...eig.eigenvectors[2]).normalize();

      const sphGeo = new THREE.SphereGeometry(0.072, 12, 12);
      const origMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.3 });
      const projMat = new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x059669, emissiveIntensity: 0.4 });
      const dropLines: number[] = [];

      pts.forEach((p, idx) => {
        const centered = new THREE.Vector3(p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]);
        const c3 = centered.dot(v3);
        const projected = centered.clone().addScaledVector(v3, -c3);
        const posVec = centered.clone().lerp(projected, collapse);

        const mesh = new THREE.Mesh(sphGeo, collapse > 0.5 ? projMat : origMat);
        mesh.position.copy(posVec);
        mesh.userData.tooltip = `Sample #${idx + 1} · PC1=${centered.dot(v1).toFixed(2)}, PC2=${centered.dot(v2).toFixed(2)}, PC3=${c3.toFixed(2)}`;
        contentGroup.add(mesh);
        interactiveMeshes.push(mesh);

        dropLines.push(centered.x, centered.y, centered.z, projected.x, projected.y, projected.z);
      });

      const dropGeo = new THREE.BufferGeometry();
      dropGeo.setAttribute('position', new THREE.Float32BufferAttribute(dropLines, 3));
      contentGroup.add(
        new THREE.LineSegments(dropGeo, new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.35 }))
      );

      const axisColors = [0x22d3ee, 0x8b5cf6, 0xf59e0b];
      const pcNames = ['PC1', 'PC2', 'PC3'];
      [v1, v2, v3].forEach((dir, idx) => {
        const len = Math.sqrt(Math.max(0.08, eig.eigenvalues[idx])) * 1.95;
        contentGroup.add(new THREE.ArrowHelper(dir, new THREE.Vector3(0, 0, 0), len, axisColors[idx], 0.25, 0.14));
        const sp = createTextSprite(pcNames[idx], idx === 0 ? '#22d3ee' : idx === 1 ? '#c4b5fd' : '#fcd34d');
        sp.position.copy(dir.clone().multiplyScalar(len + 0.28));
        sp.scale.set(0.72, 0.22, 1);
        contentGroup.add(sp);
      });

      const normal = new THREE.Vector3().crossVectors(v1, v2).normalize();
      const subPlane = new THREE.Mesh(
        new THREE.PlaneGeometry(4.5, 3.4),
        new THREE.MeshBasicMaterial({ color: 0x8b5cf6, transparent: true, opacity: 0.18, side: THREE.DoubleSide })
      );
      subPlane.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), normal);
      contentGroup.add(subPlane);

      const ratios = eig.eigenvalues.map((v) => ((Math.max(0, v) / totalVar) * 100).toFixed(1));
      summary = `3D PCA Eigenspace · PC1=${ratios[0]}%, PC2=${ratios[1]}%, PC3=${ratios[2]}% · Projection Blend=${Math.round(collapse * 100)}%.`;
    } else if (variant === 'kmeans-clusters') {
      const K = Math.max(2, Math.min(5, Math.round(2 + p1 * 3)));
      const maxIter = Math.max(1, Math.min(12, Math.round(1 + p2 * 11)));
      const trueCenters = [
        [-1.45, 0.65, -1.0],
        [1.45, -0.35, 1.05],
        [0.15, 1.05, 1.3],
        [-1.15, -0.85, 1.15],
        [1.35, 0.9, -1.2],
      ];
      const X: number[][] = [];
      for (let i = 0; i < 90; i++) {
        const c = trueCenters[i % K];
        X.push([c[0] + rng.normal(0, 0.48), c[1] + rng.normal(0, 0.45), c[2] + rng.normal(0, 0.48)]);
      }
      const km = runKMeans(X, K, { maxIter, seed: 461 });
      const palette = [0x22d3ee, 0x8b5cf6, 0x10b981, 0xf59e0b, 0xf43f5e];
      const ptGeo = new THREE.SphereGeometry(0.08, 12, 12);
      const centGeo = new THREE.OctahedronGeometry(0.24, 0);
      const tetherPts: number[] = [];

      X.forEach((pt, idx) => {
        const cid = km.labels[idx];
        const mesh = new THREE.Mesh(
          ptGeo,
          new THREE.MeshStandardMaterial({ color: palette[cid % palette.length], roughness: 0.3 })
        );
        mesh.position.set(pt[0], pt[1], pt[2]);
        mesh.userData.tooltip = `Cluster C${cid + 1} · Point (${pt[0].toFixed(2)}, ${pt[1].toFixed(2)}, ${pt[2].toFixed(2)})`;
        contentGroup.add(mesh);
        interactiveMeshes.push(mesh);
        const cen = km.centroids[cid];
        tetherPts.push(pt[0], pt[1], pt[2], cen[0], cen[1], cen[2]);
      });

      const tetherGeo = new THREE.BufferGeometry();
      tetherGeo.setAttribute('position', new THREE.Float32BufferAttribute(tetherPts, 3));
      contentGroup.add(
        new THREE.LineSegments(tetherGeo, new THREE.LineBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.45 }))
      );

      const centMeshes: THREE.Mesh[] = [];
      km.centroids.forEach((cen, cid) => {
        const mesh = new THREE.Mesh(
          centGeo,
          new THREE.MeshStandardMaterial({
            color: 0xffffff,
            emissive: palette[cid % palette.length],
            emissiveIntensity: 0.75,
            metalness: 0.4,
            roughness: 0.2,
          })
        );
        mesh.position.set(cen[0], cen[1], cen[2]);
        mesh.userData.tooltip = `Centroid μ${cid + 1} at (${cen[0].toFixed(2)}, ${cen[1].toFixed(2)}, ${cen[2].toFixed(2)})`;
        contentGroup.add(mesh);
        interactiveMeshes.push(mesh);
        centMeshes.push(mesh);
      });
      animRigs.push({
        update: (_elapsed, dt) => {
          centMeshes.forEach((m) => {
            m.rotation.y += dt * 1.4;
          });
        },
      });
      summary = `3D K-Means (K=${K}, iter=${km.iterations}/${maxIter}) · 3D Inertia J=${km.inertia.toFixed(2)}.`;
    } else if (variant === 'decision-tree-rf') {
      const maxDepth = Math.max(2, Math.min(4, Math.round(2 + p1 * 2)));
      const numTrees = Math.max(1, Math.min(3, Math.round(1 + p2 * 2)));
      const nodeGeo = new THREE.SphereGeometry(0.145, 16, 16);
      const linePts: number[] = [];
      let totalNodes = 0;

      for (let t = 0; t < numTrees; t++) {
        const zOffset = numTrees === 1 ? 0 : (t - (numTrees - 1) / 2) * 1.15;
        const addNode = (depth: number, x: number, y: number, z: number, span: number) => {
          totalNodes++;
          const impurity = Math.max(0.02, 0.5 * (1 - depth / maxDepth));
          const col = depth === maxDepth ? (x >= 0 ? 0x22d3ee : 0x10b981) : impurity > 0.26 ? 0xf59e0b : 0x8b5cf6;
          const mesh = new THREE.Mesh(
            nodeGeo,
            new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.35, roughness: 0.25 })
          );
          mesh.position.set(x, y, z);
          mesh.userData.tooltip = `Tree #${t + 1} · Depth ${depth} · Gini=${impurity.toFixed(2)} ${depth === maxDepth ? '(Leaf Prediction)' : '(Split Node)'}`;
          contentGroup.add(mesh);
          interactiveMeshes.push(mesh);

          if (depth < maxDepth) {
            const ny = y - 0.88;
            const dx = span * 0.54;
            const dz = (depth % 2 === 0 ? 0.28 : -0.22) * span * 0.35;
            linePts.push(x, y, z, x - dx, ny, z + dz);
            linePts.push(x, y, z, x + dx, ny, z - dz);
            addNode(depth + 1, x - dx, ny, z + dz, span * 0.56);
            addNode(depth + 1, x + dx, ny, z - dz, span * 0.56);
          }
        };
        addNode(0, -0.45, 1.45, zOffset, 1.9);
      }
      const edgeGeo = new THREE.BufferGeometry();
      edgeGeo.setAttribute('position', new THREE.Float32BufferAttribute(linePts, 3));
      contentGroup.add(new THREE.LineSegments(edgeGeo, new THREE.LineBasicMaterial({ color: 0x64748b })));

      // Flanking 3D Feature Importance Towers
      const impVals = [0.34, 0.26, 0.21, 0.12, 0.07];
      const impNames = ['days_cover', 'inv_ratio', 'demand_cv', 'lead_time', 'reliability'];
      impVals.forEach((val, idx) => {
        const h = val * 6.5;
        const bar = new THREE.Mesh(
          new THREE.BoxGeometry(0.32, h, 0.32),
          new THREE.MeshStandardMaterial({
            color: idx === 0 ? 0x22d3ee : 0x10b981,
            emissive: idx === 0 ? 0x0891b2 : 0x047857,
            emissiveIntensity: 0.35,
            roughness: 0.25,
          })
        );
        bar.position.set(2.05, -1.65 + h / 2, -1.2 + idx * 0.6);
        bar.userData.tooltip = `Feature Importance · ${impNames[idx]}: ${(val * 100).toFixed(1)}%`;
        contentGroup.add(bar);
        interactiveMeshes.push(bar);
      });
      summary = `3D ${numTrees > 1 ? `Random Forest (${numTrees} Trees)` : 'Decision Tree'} · Depth=${maxDepth} (${totalNodes} nodes) + 3D Feature Importance bars.`;
    } else if (variant === 'neural-network') {
      const hiddenWidth = Math.max(3, Math.min(7, Math.round(3 + p1 * 4)));
      const hiddenLayers = Math.max(1, Math.min(3, Math.round(1 + p2 * 2)));
      const layers = [4, ...Array<number>(hiddenLayers).fill(hiddenWidth), 3];
      const xSpan = 4.8;
      const coords: THREE.Vector3[][] = [];
      const nodeGeo = new THREE.SphereGeometry(0.145, 18, 18);

      layers.forEach((count, lIdx) => {
        const x = -xSpan / 2 + (lIdx / (layers.length - 1)) * xSpan;
        const layerPts: THREE.Vector3[] = [];
        const color = lIdx === 0 ? 0x22d3ee : lIdx === layers.length - 1 ? 0x10b981 : 0x8b5cf6;
        const mat = new THREE.MeshStandardMaterial({
          color,
          emissive: color,
          emissiveIntensity: 0.4,
          metalness: 0.3,
          roughness: 0.22,
        });
        const layerLabel = lIdx === 0 ? 'Input' : lIdx === layers.length - 1 ? 'Output' : `Hidden L${lIdx}`;
        for (let n = 0; n < count; n++) {
          const y = (n - (count - 1) / 2) * 0.56;
          const z = Math.sin((n + lIdx) * 1.15) * 0.48;
          const v = new THREE.Vector3(x, y, z);
          layerPts.push(v);
          const m = new THREE.Mesh(nodeGeo, mat);
          m.position.copy(v);
          m.userData.tooltip = `${layerLabel} · Neuron #${n + 1} · Activation a=${(0.2 + rng.next() * 0.78).toFixed(2)}`;
          contentGroup.add(m);
          interactiveMeshes.push(m);
        }
        coords.push(layerPts);
      });

      const edgePairs: Array<{ a: THREE.Vector3; b: THREE.Vector3; layerIdx: number }> = [];
      let weightsCount = 0;
      for (let l = 0; l < coords.length - 1; l++) {
        const posArr: number[] = [];
        const colArr: number[] = [];
        for (const a of coords[l]) {
          for (const b of coords[l + 1]) {
            weightsCount++;
            edgePairs.push({ a, b, layerIdx: l });
            posArr.push(a.x, a.y, a.z, b.x, b.y, b.z);
            const c = rng.next() > 0.45 ? new THREE.Color(0x22d3ee) : new THREE.Color(0xf43f5e);
            colArr.push(c.r, c.g, c.b, c.r, c.g, c.b);
          }
        }
        const lineGeo = new THREE.BufferGeometry();
        lineGeo.setAttribute('position', new THREE.Float32BufferAttribute(posArr, 3));
        lineGeo.setAttribute('color', new THREE.Float32BufferAttribute(colArr, 3));
        contentGroup.add(
          new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.34 }))
        );
      }

      // Animated forward-propagation signal pulses traveling along synaptic connections!
      const pulseGeo = new THREE.SphereGeometry(0.058, 10, 10);
      const pulseMat = new THREE.MeshBasicMaterial({ color: 0xfde047 });
      const pulseCount = Math.min(26, edgePairs.length);
      const pulses: Array<{ mesh: THREE.Mesh; a: THREE.Vector3; b: THREE.Vector3; phase: number; speed: number }> = [];
      for (let i = 0; i < pulseCount; i++) {
        const edge = edgePairs[Math.floor((i / pulseCount) * edgePairs.length)];
        const mesh = new THREE.Mesh(pulseGeo, pulseMat);
        contentGroup.add(mesh);
        pulses.push({
          mesh,
          a: edge.a,
          b: edge.b,
          phase: (edge.layerIdx * 0.35 + (i % 5) * 0.2) % 1,
          speed: 0.55 + (i % 3) * 0.14,
        });
      }
      animRigs.push({
        update: (elapsed) => {
          pulses.forEach((p) => {
            const t = (elapsed * p.speed + p.phase) % 1;
            p.mesh.position.lerpVectors(p.a, p.b, t);
          });
        },
      });
      summary = `3D Neural Network [${layers.join(' → ')}] · ${weightsCount} weights with live animated forward signal propagation.`;
    } else if (variant === 'xgboost-boosting') {
      const rounds = Math.max(1, Math.min(30, Math.round(2 + p1 * 28)));
      const shrinkage = 0.1 + p2 * 0.4;
      const geo = new THREE.PlaneGeometry(4.4, 4.4, 24, 24);
      geo.rotateX(-Math.PI / 2);
      const pos = geo.attributes.position;
      const colors = new Float32Array(pos.count * 3);
      const c = new THREE.Color();
      const stepFactor = Math.min(1, (rounds * shrinkage) / 5.5);

      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const z = pos.getZ(i);
        // Piecewise tree-stepped approximation converging to curved target
        const stepX = Math.round(x * (1.2 + stepFactor * 1.4)) / (1.2 + stepFactor * 1.4);
        const stepZ = Math.round(z * (1.2 + stepFactor * 1.4)) / (1.2 + stepFactor * 1.4);
        const raw = 0.9 * Math.sin(stepX * 0.95) * Math.cos(stepZ * 0.85) + 0.35 * stepX * stepFactor;
        const y = -0.3 + raw * (0.45 + 0.75 * stepFactor);
        pos.setY(i, y);
        const hNorm = Math.max(0, Math.min(1, (y + 1.4) / 2.8));
        c.setHSL(0.52 + hNorm * 0.26, 0.85, 0.44 + hNorm * 0.16);
        colors[i * 3] = c.r;
        colors[i * 3 + 1] = c.g;
        colors[i * 3 + 2] = c.b;
      }
      geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      geo.computeVertexNormals();
      contentGroup.add(
        new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.35, side: THREE.DoubleSide }))
      );

      const sphGeo = new THREE.SphereGeometry(0.075, 12, 12);
      const residLines: number[] = [];
      for (let i = 0; i < 36; i++) {
        const x = (rng.next() - 0.5) * 3.8;
        const z = (rng.next() - 0.5) * 3.8;
        const target = -0.3 + (0.9 * Math.sin(x * 0.95) * Math.cos(z * 0.85) + 0.35 * x) * 1.15;
        const approx = -0.3 + (0.9 * Math.sin(x * 0.95) * Math.cos(z * 0.85) + 0.35 * x * stepFactor) * (0.45 + 0.75 * stepFactor);
        const mesh = new THREE.Mesh(
          sphGeo,
          new THREE.MeshStandardMaterial({ color: target > -0.3 ? 0x10b981 : 0x38bdf8 })
        );
        mesh.position.set(x, target, z);
        mesh.userData.tooltip = `Boost Residual: ${(target - approx).toFixed(3)} after ${rounds} rounds`;
        contentGroup.add(mesh);
        interactiveMeshes.push(mesh);
        residLines.push(x, target, z, x, approx, z);
      }
      const rGeo = new THREE.BufferGeometry();
      rGeo.setAttribute('position', new THREE.Float32BufferAttribute(residLines, 3));
      contentGroup.add(new THREE.LineSegments(rGeo, new THREE.LineBasicMaterial({ color: 0xf43f5e })));
      summary = `3D XGBoost Additive Tree Surface · ${rounds} Newton boosting rounds (η=${shrinkage.toFixed(2)}) shrinking residual needles.`;
    } else if (variant === 'knn-neighborhood') {
      const K = Math.max(1, Math.min(13, Math.round(1 + p1 * 12)));
      const qx = (p2 - 0.5) * 2.2;
      const query = new THREE.Vector3(qx, 0.25, 0.15);
      const pts: Array<{ pos: THREE.Vector3; cls: number; dist: number }> = [];
      for (let i = 0; i < 65; i++) {
        const cls = i % 2;
        const cx = cls === 0 ? -0.9 : 0.9;
        const v = new THREE.Vector3(cx + rng.normal(0, 0.8), rng.normal(0, 0.75), rng.normal(0, 0.8));
        pts.push({ pos: v, cls, dist: v.distanceTo(query) });
      }
      pts.sort((a, b) => a.dist - b.dist);
      const radius = pts[Math.min(K - 1, pts.length - 1)].dist;

      const sphGeo = new THREE.SphereGeometry(0.08, 12, 12);
      const m0 = new THREE.MeshStandardMaterial({ color: 0x22d3ee });
      const m1 = new THREE.MeshStandardMaterial({ color: 0xf59e0b });
      const rayCoords: number[] = [];
      let votes1 = 0;

      pts.forEach((p, idx) => {
        const isNeighbor = idx < K;
        if (isNeighbor && p.cls === 1) votes1++;
        const mesh = new THREE.Mesh(sphGeo, p.cls === 0 ? m0 : m1);
        mesh.position.copy(p.pos);
        if (isNeighbor) mesh.scale.setScalar(1.35);
        mesh.userData.tooltip = `${isNeighbor ? `Neighbor #${idx + 1} · ` : ''}Class ${p.cls} · d=${p.dist.toFixed(2)}`;
        contentGroup.add(mesh);
        interactiveMeshes.push(mesh);
        if (isNeighbor) {
          rayCoords.push(query.x, query.y, query.z, p.pos.x, p.pos.y, p.pos.z);
        }
      });

      const qMesh = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.18, 0),
        new THREE.MeshStandardMaterial({ color: 0xf43f5e, emissive: 0xe11d48, emissiveIntensity: 0.7 })
      );
      qMesh.position.copy(query);
      qMesh.userData.tooltip = `Query Point x* · Predicted Class ${votes1 > K / 2 ? 1 : 0} (${votes1}/${K} votes for Class 1)`;
      contentGroup.add(qMesh);
      interactiveMeshes.push(qMesh);

      const sphereShell = new THREE.Mesh(
        new THREE.SphereGeometry(radius, 24, 24),
        new THREE.MeshStandardMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.16, wireframe: false })
      );
      sphereShell.position.copy(query);
      contentGroup.add(sphereShell);
      const sphereWire = new THREE.Mesh(
        new THREE.SphereGeometry(radius, 18, 18),
        new THREE.MeshBasicMaterial({ color: 0xa78bfa, wireframe: true, transparent: true, opacity: 0.35 })
      );
      sphereWire.position.copy(query);
      contentGroup.add(sphereWire);

      const rayGeo = new THREE.BufferGeometry();
      rayGeo.setAttribute('position', new THREE.Float32BufferAttribute(rayCoords, 3));
      contentGroup.add(new THREE.LineSegments(rayGeo, new THREE.LineBasicMaterial({ color: 0xfde047 })));
      summary = `3D kNN Sphere (k=${K}, radius=${radius.toFixed(2)}) · Majority Vote: Class ${votes1 > K / 2 ? 1 : 0} (${votes1}/${K} Class-1 neighbors).`;
    } else if (variant === 'naive-bayes-gaussians') {
      const sep = 0.8 + p1 * 1.4;
      const sigma = 0.45 + p2 * 0.55;
      const centers = [
        { pos: new THREE.Vector3(-sep, -0.15, -0.35), col: 0x22d3ee, name: 'Class 0' },
        { pos: new THREE.Vector3(sep, 0.25, 0.35), col: 0xf59e0b, name: 'Class 1' },
      ];
      const sphGeo = new THREE.SphereGeometry(0.075, 12, 12);
      centers.forEach((c) => {
        const ellipsoid = new THREE.Mesh(
          new THREE.SphereGeometry(sigma * 1.45, 22, 22),
          new THREE.MeshStandardMaterial({ color: c.col, transparent: true, opacity: 0.16, roughness: 0.2 })
        );
        ellipsoid.scale.set(1.25, 0.85, 1.05);
        ellipsoid.position.copy(c.pos);
        contentGroup.add(ellipsoid);

        const wire = new THREE.Mesh(
          new THREE.SphereGeometry(sigma * 1.45, 14, 14),
          new THREE.MeshBasicMaterial({ color: c.col, wireframe: true, transparent: true, opacity: 0.32 })
        );
        wire.scale.copy(ellipsoid.scale);
        wire.position.copy(c.pos);
        contentGroup.add(wire);

        const mat = new THREE.MeshStandardMaterial({ color: c.col });
        for (let i = 0; i < 32; i++) {
          const pt = new THREE.Mesh(sphGeo, mat);
          pt.position.set(
            c.pos.x + rng.normal(0, sigma * 0.7),
            c.pos.y + rng.normal(0, sigma * 0.5),
            c.pos.z + rng.normal(0, sigma * 0.6)
          );
          pt.userData.tooltip = `${c.name} Gaussian sample · σ=${sigma.toFixed(2)}`;
          contentGroup.add(pt);
          interactiveMeshes.push(pt);
        }
      });
      summary = `3D Gaussian Naive Bayes class-conditional ellipsoids (separation=${(2 * sep).toFixed(2)}, σ=${sigma.toFixed(2)}).`;
    } else if (variant === 'gradient-descent') {
      const lr = 0.04 + p1 * 0.36;
      const steps = Math.max(8, Math.round(10 + p2 * 24));
      const geo = new THREE.PlaneGeometry(4.6, 4.6, 30, 30);
      geo.rotateX(-Math.PI / 2);
      const pos = geo.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const z = pos.getZ(i);
        pos.setY(i, -1.25 + 0.35 * x * x + 0.82 * z * z);
      }
      geo.computeVertexNormals();
      contentGroup.add(
        new THREE.Mesh(
          geo,
          new THREE.MeshStandardMaterial({ color: 0x2563eb, wireframe: true, transparent: true, opacity: 0.42 })
        )
      );

      let x = 2.0;
      let z = 1.55;
      const pathPts: THREE.Vector3[] = [];
      const sphGeo = new THREE.SphereGeometry(0.08, 12, 12);
      for (let t = 0; t <= steps; t++) {
        const y = -1.2 + 0.35 * x * x + 0.82 * z * z;
        const v = new THREE.Vector3(Math.max(-2.3, Math.min(2.3, x)), Math.min(3.0, y), Math.max(-2.3, Math.min(2.3, z)));
        pathPts.push(v);
        const m = new THREE.Mesh(
          sphGeo,
          new THREE.MeshStandardMaterial({
            color: t === steps ? 0x10b981 : 0x22d3ee,
            emissive: t === steps ? 0x059669 : 0x0891b2,
            emissiveIntensity: 0.6,
          })
        );
        m.position.copy(v);
        m.userData.tooltip = `Step t=${t} · w=(${x.toFixed(2)}, ${z.toFixed(2)}) · L=${(0.35 * x * x + 0.82 * z * z).toFixed(3)}`;
        contentGroup.add(m);
        interactiveMeshes.push(m);
        x -= lr * (0.7 * x);
        z -= lr * (1.64 * z);
      }
      contentGroup.add(
        new THREE.Line(new THREE.BufferGeometry().setFromPoints(pathPts), new THREE.LineBasicMaterial({ color: 0xf59e0b }))
      );

      // Animated traveling bead showing live descent flow
      const bead = new THREE.Mesh(
        new THREE.SphereGeometry(0.13, 14, 14),
        new THREE.MeshBasicMaterial({ color: 0xfde047 })
      );
      contentGroup.add(bead);
      animRigs.push({
        update: (elapsed) => {
          const u = (elapsed * 0.45) % 1;
          const fIdx = u * (pathPts.length - 1);
          const i0 = Math.floor(fIdx);
          const i1 = Math.min(pathPts.length - 1, i0 + 1);
          bead.position.lerpVectors(pathPts[i0], pathPts[i1], fIdx - i0);
        },
      });
      summary = `3D Gradient Descent · η=${lr.toFixed(2)}, ${steps} steps · Final Loss L=${(0.35 * x * x + 0.82 * z * z).toFixed(4)}.`;
    } else if (variant === 'loss-manifold') {
      const curvature = 0.12 + p1 * 0.45;
      const ripple = p2 * 0.95;
      const geo = new THREE.PlaneGeometry(4.6, 4.6, 36, 36);
      geo.rotateX(-Math.PI / 2);
      const pos = geo.attributes.position;
      const colors = new Float32Array(pos.count * 3);
      const col = new THREE.Color();
      let minH = Infinity;
      let maxH = -Infinity;
      const hs: number[] = [];
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const z = pos.getZ(i);
        const h = curvature * (x * x + z * z) + ripple * Math.sin(1.6 * x) * Math.cos(1.6 * z);
        hs.push(h);
        if (h < minH) minH = h;
        if (h > maxH) maxH = h;
      }
      for (let i = 0; i < pos.count; i++) {
        const hn = (hs[i] - minH) / Math.max(1e-6, maxH - minH);
        pos.setY(i, -1.25 + hn * 2.5);
        col.setHSL(0.54 + hn * 0.3, 0.88, 0.44 + hn * 0.18);
        colors[i * 3] = col.r;
        colors[i * 3 + 1] = col.g;
        colors[i * 3 + 2] = col.b;
      }
      geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      geo.computeVertexNormals();
      contentGroup.add(
        new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.32, side: THREE.DoubleSide }))
      );
      contentGroup.add(
        new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0x050915, wireframe: true, transparent: true, opacity: 0.22 }))
      );
      summary = `3D Loss Manifold · Curvature a=${curvature.toFixed(2)}, Non-convexity b=${ripple.toFixed(2)} · Range [${minH.toFixed(2)}, ${maxH.toFixed(2)}].`;
    } else if (variant === 'linear-algebra-transform') {
      const a11 = 0.6 + p1 * 1.4;
      const shear = (p2 - 0.5) * 1.4;
      // Unit reference cube wireframe
      contentGroup.add(
        new THREE.Mesh(
          new THREE.BoxGeometry(1.5, 1.5, 1.5),
          new THREE.MeshBasicMaterial({ color: 0x64748b, wireframe: true, transparent: true, opacity: 0.45 })
        )
      );
      // Transformed parallelepiped via Matrix4
      const mat4 = new THREE.Matrix4().set(
        a11, shear, 0.15, 0,
        shear * 0.45, 1.05, 0.1, 0,
        0.1, 0.12, 0.95, 0,
        0, 0, 0, 1
      );
      const transGeo = new THREE.BoxGeometry(1.5, 1.5, 1.5);
      transGeo.applyMatrix4(mat4);
      contentGroup.add(
        new THREE.Mesh(
          transGeo,
          new THREE.MeshStandardMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.32, roughness: 0.2 })
        )
      );
      contentGroup.add(new THREE.Mesh(transGeo, new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true })));

      // Basis vectors after transformation + leading eigenvector arrow
      const e1 = new THREE.Vector3(a11, shear * 0.45, 0.1);
      const e2 = new THREE.Vector3(shear, 1.05, 0.12);
      const e3 = new THREE.Vector3(0.15, 0.1, 0.95);
      contentGroup.add(new THREE.ArrowHelper(e1.clone().normalize(), new THREE.Vector3(), e1.length() * 1.2, 0x22d3ee, 0.22, 0.12));
      contentGroup.add(new THREE.ArrowHelper(e2.clone().normalize(), new THREE.Vector3(), e2.length() * 1.2, 0x8b5cf6, 0.22, 0.12));
      contentGroup.add(new THREE.ArrowHelper(e3.clone().normalize(), new THREE.Vector3(), e3.length() * 1.2, 0x10b981, 0.22, 0.12));
      const eigDir = new THREE.Vector3(a11 + shear, shear * 0.45 + 1.05, 0.25).normalize();
      contentGroup.add(new THREE.ArrowHelper(eigDir, new THREE.Vector3(), 2.2, 0xf59e0b, 0.28, 0.15));
      const det = mat4.determinant();
      summary = `3D Linear Transformation A · Volume scaling |det(A)| = ${Math.abs(det).toFixed(2)} · Orange arrow marks dominant direction.`;
    } else if (variant === 'probability-bayes') {
      const rho = (p1 - 0.5) * 1.4; // correlation in [-0.7, 0.7]
      const spread = 0.55 + p2 * 0.75;
      const geo = new THREE.PlaneGeometry(4.6, 4.6, 36, 36);
      geo.rotateX(-Math.PI / 2);
      const pos = geo.attributes.position;
      const colors = new Float32Array(pos.count * 3);
      const c = new THREE.Color();
      const denom = Math.max(0.25, 1 - rho * rho);
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i) / spread;
        const z = pos.getZ(i) / spread;
        const quad = (x * x - 2 * rho * x * z + z * z) / denom;
        const pdf = Math.exp(-0.5 * quad);
        pos.setY(i, -1.35 + pdf * 2.75);
        c.setHSL(0.68 - pdf * 0.2, 0.88, 0.38 + pdf * 0.24);
        colors[i * 3] = c.r;
        colors[i * 3 + 1] = c.g;
        colors[i * 3 + 2] = c.b;
      }
      geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      geo.computeVertexNormals();
      contentGroup.add(
        new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.28, side: THREE.DoubleSide }))
      );
      summary = `3D Bivariate Gaussian Joint/Posterior Density Surface · Correlation ρ=${rho.toFixed(2)}, Spread σ=${spread.toFixed(2)}.`;
    } else if (variant === 'distance-metrics') {
      const r = 1.45;
      // L1 Octahedron (Manhattan)
      const l1 = new THREE.Mesh(
        new THREE.OctahedronGeometry(r, 0),
        new THREE.MeshStandardMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.42, roughness: 0.25 })
      );
      l1.userData.tooltip = 'L1 Manhattan Unit Ball: |x1| + |x2| + |x3| = 1 (Octahedron)';
      contentGroup.add(l1);
      interactiveMeshes.push(l1);
      contentGroup.add(new THREE.Mesh(new THREE.OctahedronGeometry(r, 0), new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true })));

      // L2 Sphere (Euclidean)
      const l2 = new THREE.Mesh(
        new THREE.SphereGeometry(r, 26, 26),
        new THREE.MeshStandardMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.2, roughness: 0.2 })
      );
      l2.userData.tooltip = 'L2 Euclidean Unit Ball: x1² + x2² + x3² = 1 (Sphere)';
      contentGroup.add(l2);
      interactiveMeshes.push(l2);
      contentGroup.add(new THREE.Mesh(new THREE.SphereGeometry(r, 16, 16), new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true, transparent: true, opacity: 0.35 })));

      // L-infinity Cube (Chebyshev)
      const linf = new THREE.Mesh(
        new THREE.BoxGeometry(r * 2, r * 2, r * 2),
        new THREE.MeshBasicMaterial({ color: 0x8b5cf6, wireframe: true, transparent: true, opacity: 0.55 })
      );
      contentGroup.add(linf);
      summary = '3D Minkowski Norm Unit Balls: L₁ Octahedron ⊂ L₂ Euclidean Sphere ⊂ L∞ Chebyshev Cube.';
    } else if (variant === 'bias-variance') {
      const geo = new THREE.PlaneGeometry(4.6, 4.6, 30, 30);
      geo.rotateX(-Math.PI / 2);
      const pos = geo.attributes.position;
      const colors = new Float32Array(pos.count * 3);
      const c = new THREE.Color();
      for (let i = 0; i < pos.count; i++) {
        const comp = (pos.getX(i) + 2.3) / 4.6; // 0..1 complexity
        const noise = (pos.getZ(i) + 2.3) / 4.6; // 0..1 noise
        const biasSq = Math.pow(1 - comp, 2.4) * 1.7;
        const variance = Math.pow(comp, 2.6) * (0.8 + noise * 1.4);
        const total = biasSq + variance + 0.35 * noise;
        const y = -1.35 + Math.min(2.8, total * 1.15);
        pos.setY(i, y);
        const norm = Math.min(1, total / 2.2);
        c.setHSL(0.38 - norm * 0.36, 0.88, 0.45);
        colors[i * 3] = c.r;
        colors[i * 3 + 1] = c.g;
        colors[i * 3 + 2] = c.b;
      }
      geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      geo.computeVertexNormals();
      contentGroup.add(
        new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.3, side: THREE.DoubleSide }))
      );
      summary = '3D Bias-Variance Tradeoff Valley: E[(y-f̂)²] = Bias² + Variance + σ² across model complexity & noise.';
    } else if (variant === 'rl-gridworld') {
      const gamma = 0.65 + p1 * 0.3;
      const size = 4;
      for (let r = 0; r < size; r++) {
        for (let col = 0; col < size; col++) {
          const isGoal = r === 0 && col === size - 1;
          const isHazard = (r === 1 && col === 1) || (r === 2 && col === 2);
          const dist = Math.abs(r - 0) + Math.abs(col - (size - 1));
          const val = isGoal ? 10 : isHazard ? -6 : 10 * Math.pow(gamma, dist);
          const h = Math.max(0.22, ((val + 6) / 16) * 2.5);
          const color = isGoal ? 0x10b981 : isHazard ? 0xf43f5e : 0x22d3ee;
          const bar = new THREE.Mesh(
            new THREE.BoxGeometry(0.88, h, 0.88),
            new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: isGoal || isHazard ? 0.5 : 0.2, roughness: 0.3 })
          );
          bar.position.set(-1.5 + col * 1.0, -1.65 + h / 2, -1.5 + r * 1.0);
          bar.userData.tooltip = `State (${r},${col}) · V*(s)=${val.toFixed(2)} ${isGoal ? '[GOAL]' : isHazard ? '[HAZARD]' : ''}`;
          contentGroup.add(bar);
          interactiveMeshes.push(bar);
        }
      }
      summary = `3D Reinforcement Learning Gridworld Value Terrain V*(s) with discount factor γ=${gamma.toFixed(2)}.`;
    } else if (variant === 'pnd-stockout-surface') {
      const items =
        pndRecords && pndRecords.length > 0
          ? pndRecords
          : PND_SYNTHETIC_SKUS.map((record) => ({
              record,
              probability: record.stockout_risk_label === 1 ? 0.82 : 0.16,
              riskTier: (record.stockout_risk_label === 1 ? 'High' : 'Low') as 'Low' | 'Medium' | 'High',
            }));

      // Translucent risk boundary threshold surface (low Days Cover + high CV/LeadTime)
      const surfGeo = new THREE.PlaneGeometry(4.4, 4.4, 16, 16);
      surfGeo.rotateX(-Math.PI / 2);
      const spos = surfGeo.attributes.position;
      for (let i = 0; i < spos.count; i++) {
        const x = spos.getX(i); // Days cover mapped
        const z = spos.getZ(i); // Demand CV mapped
        spos.setY(i, -0.15 + 0.35 * x - 0.35 * z);
      }
      surfGeo.computeVertexNormals();
      contentGroup.add(
        new THREE.Mesh(
          surfGeo,
          new THREE.MeshStandardMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.2, side: THREE.DoubleSide })
        )
      );

      const sphGeo = new THREE.SphereGeometry(0.135, 16, 16);
      items.forEach(({ record, probability, riskTier }) => {
        const eng = engineerPndFeatures(record);
        const x = Math.max(-2.1, Math.min(2.1, (eng.days_cover / 12) * 4.2 - 2.1));
        const y = Math.max(-1.4, Math.min(1.6, ((record.lead_time_days - 3) / 5) * 3.0 - 1.4));
        const z = Math.max(-2.1, Math.min(2.1, (eng.demand_cv / 0.35) * 4.2 - 2.1));
        const color = riskTier === 'High' ? 0xf43f5e : riskTier === 'Medium' ? 0xf59e0b : 0x10b981;
        const m = new THREE.Mesh(
          sphGeo,
          new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.45, roughness: 0.22 })
        );
        m.position.set(x, y, z);
        m.userData.tooltip = `${record.product_name} · RF Risk ${(probability * 100).toFixed(1)}% (${riskTier}) · Cover=${eng.days_cover.toFixed(1)}d, CV=${(eng.demand_cv * 100).toFixed(0)}%, Lead=${record.lead_time_days}d`;
        contentGroup.add(m);
        interactiveMeshes.push(m);
      });
      summary = `3D PND FMCG Stockout Risk Space (Synthetic Demo · ${items.length} SKUs) mapped by Days Cover × Lead Time × Demand CV.`;
    } else if (variant === 'confusion-3d') {
      const cm = confusionCounts ?? { tp: 42, fp: 6, fn: 4, tn: 48 };
      const maxC = Math.max(1, cm.tp, cm.fp, cm.fn, cm.tn);
      const cells = [
        { name: 'True Negative (TN)', val: cm.tn, x: -1.0, z: -1.0, col: 0x10b981 },
        { name: 'False Positive (FP)', val: cm.fp, x: 1.0, z: -1.0, col: 0xf59e0b },
        { name: 'False Negative (FN)', val: cm.fn, x: -1.0, z: 1.0, col: 0xf43f5e },
        { name: 'True Positive (TP)', val: cm.tp, x: 1.0, z: 1.0, col: 0x22d3ee },
      ];
      cells.forEach((cell) => {
        const h = Math.max(0.25, (cell.val / maxC) * 2.8);
        const bar = new THREE.Mesh(
          new THREE.BoxGeometry(1.35, h, 1.35),
          new THREE.MeshStandardMaterial({ color: cell.col, emissive: cell.col, emissiveIntensity: 0.35, roughness: 0.25 })
        );
        bar.position.set(cell.x, -1.65 + h / 2, cell.z);
        bar.userData.tooltip = `${cell.name}: ${cell.val} samples`;
        contentGroup.add(bar);
        interactiveMeshes.push(bar);

        const sp = createTextSprite(`${cell.val}`, '#f8fafc');
        sp.position.set(cell.x, -1.65 + h + 0.32, cell.z);
        sp.scale.set(0.75, 0.22, 1);
        contentGroup.add(sp);
      });
      const acc = (cm.tp + cm.tn) / Math.max(1, cm.tp + cm.fp + cm.fn + cm.tn);
      summary = `3D Confusion Matrix Towers · TP=${cm.tp}, TN=${cm.tn}, FP=${cm.fp}, FN=${cm.fn} · Accuracy=${(acc * 100).toFixed(1)}%.`;
    } else if (variant === 'roc-3d-volume') {
      const skill = 0.22 + (1 - p1) * 0.6;
      const pts: THREE.Vector3[] = [];
      const curtainVerts: number[] = [];
      for (let i = 0; i <= 32; i++) {
        const fpr = i / 32;
        const tpr = Math.pow(fpr, skill);
        const tau = 1 - fpr;
        const x = -2.0 + fpr * 4.0;
        const y = -1.5 + tpr * 3.0;
        const z = -2.0 + tau * 4.0;
        pts.push(new THREE.Vector3(x, y, z));
        curtainVerts.push(x, -1.5, z, x, y, z);
      }
      contentGroup.add(
        new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x22d3ee }))
      );
      const curtGeo = new THREE.BufferGeometry();
      curtGeo.setAttribute('position', new THREE.Float32BufferAttribute(curtainVerts, 3));
      contentGroup.add(
        new THREE.LineSegments(curtGeo, new THREE.LineBasicMaterial({ color: 0x8b5cf6, transparent: true, opacity: 0.5 }))
      );
      // Random baseline diagonal
      contentGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-2, -1.5, 2), new THREE.Vector3(2, 1.5, -2)]),
          new THREE.LineBasicMaterial({ color: 0x64748b })
        )
      );
      const auc = 1 / (skill + 1);
      summary = `3D ROC-Threshold Trajectory (FPR × TPR × Threshold τ) · Analytical AUC = ${auc.toFixed(3)}.`;
    } else {
      // custom-scatter-3d
      const data =
        customPoints && customPoints.length > 0
          ? customPoints
          : Array.from({ length: 70 }, (_, i) => {
              const cls = i % 2;
              return {
                x: (cls === 0 ? -1.0 : 1.0) + rng.normal(0, 0.7),
                y: rng.normal(cls === 0 ? -0.3 : 0.4, 0.65),
                z: rng.normal(0, 0.8),
                label: `Row #${i + 1}`,
                classId: cls,
              };
            });

      const xs = data.map((d) => d.x);
      const ys = data.map((d) => d.y);
      const zs = data.map((d) => d.z);
      const norm = (v: number, arr: number[], minOut: number, maxOut: number) => {
        const lo = Math.min(...arr);
        const hi = Math.max(...arr);
        if (Math.abs(hi - lo) < 1e-9) return 0;
        return minOut + ((v - lo) / (hi - lo)) * (maxOut - minOut);
      };
      const palette = [0x22d3ee, 0xf59e0b, 0x10b981, 0x8b5cf6, 0xf43f5e];
      const sphGeo = new THREE.SphereGeometry(0.09, 12, 12);
      data.slice(0, 260).forEach((d) => {
        const col = palette[Math.abs(d.classId) % palette.length];
        const m = new THREE.Mesh(
          sphGeo,
          new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.35 })
        );
        m.position.set(norm(d.x, xs, -2.1, 2.1), norm(d.y, ys, -1.4, 1.5), norm(d.z, zs, -2.1, 2.1));
        m.userData.tooltip = `${d.label} · (${d.x.toFixed(2)}, ${d.y.toFixed(2)}, ${d.z.toFixed(2)})`;
        contentGroup.add(m);
        interactiveMeshes.push(m);
      });
      summary = `3D Feature Scatter Space · Rendering ${Math.min(260, data.length)} live records across [${resolvedAxes.join(', ')}].`;
    }

    setTelemetry(summary);
    onTelemetryRef.current?.(summary);

    // Raycaster hover inspection
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let lastCheck = 0;

    const handlePointerMove = (e: PointerEvent) => {
      const now = performance.now();
      if (now - lastCheck < 50 || interactiveMeshes.length === 0) return;
      lastCheck = now;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(interactiveMeshes, false);
      if (hits.length > 0) {
        const tip = hits[0].object.userData.tooltip as string | undefined;
        if (tip) setHoveredTip(tip);
        renderer.domElement.style.cursor = 'pointer';
      } else {
        setHoveredTip('');
        renderer.domElement.style.cursor = 'grab';
      }
    };
    renderer.domElement.addEventListener('pointermove', handlePointerMove);

    // Viewport IntersectionObserver + Page Visibility auto-pause for smooth multi-section performance
    const io = new IntersectionObserver(
      (entries) => {
        isVisibleRef.current = entries.some((entry) => entry.isIntersecting);
      },
      { threshold: 0.05 }
    );
    io.observe(wrapper);

    const onVisibility = () => {
      isVisibleRef.current = document.visibilityState === 'visible';
    };
    document.addEventListener('visibilitychange', onVisibility);

    const ro = new ResizeObserver(() => {
      const w = host.clientWidth || 640;
      const h = host.clientHeight || height;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(host);

    const gl = renderer.getContext();
    let disposed = false;
    let rafId = 0;
    const clock = new THREE.Clock();
    let elapsed = 0;

    const scheduleNext = (fn: () => void) => {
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
            if (gl.clientWaitSync(sync, 0, 0) === gl.TIMEOUT_EXPIRED) {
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

    const animate = () => {
      if (disposed) return;
      const dt = Math.min(0.05, clock.getDelta());
      if (isVisibleRef.current && document.visibilityState === 'visible') {
        elapsed += dt;
        controls.autoRotate = autoRotateRef.current;
        if (autoRotateRef.current) {
          // Subtle alive elevation breathing for true 3D depth perception
          contentGroup.rotation.x = Math.sin(elapsed * 0.55) * 0.045;
        }
        animRigs.forEach((rig) => rig.update(elapsed, dt));
        controls.update();
        renderer.render(scene, camera);
      }
      scheduleNext(animate);
    };

    renderer.render(scene, camera);
    animate();

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      io.disconnect();
      ro.disconnect();
      document.removeEventListener('visibilitychange', onVisibility);
      renderer.domElement.removeEventListener('pointermove', handlePointerMove);
      controls.dispose();
      envRT.dispose();
      scene.traverse((obj) => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        const mat = (obj as THREE.Mesh).material;
        const disposeMat = (m: THREE.Material) => {
          const spriteMat = m as THREE.SpriteMaterial;
          if (spriteMat.map) spriteMat.map.dispose();
          m.dispose();
        };
        if (Array.isArray(mat)) mat.forEach(disposeMat);
        else if (mat) disposeMat(mat);
      });
      renderer.dispose();
    };
  }, [variant, p1, p2, p3, height, customPoints, confusionCounts, pndRecords, resolvedAxes[0], resolvedAxes[1], resolvedAxes[2]]);

  return (
    <div ref={containerRef} className={`nx-panel overflow-hidden flex flex-col ${className}`}>
      {/* Control Toolbar (above canvas, never using backdrop-filter over WebGL) */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 border-b border-slate-800 bg-[#080F20]">
        <div className="flex items-center gap-2 text-xs text-slate-200 font-medium min-w-0">
          <Box className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
          <span className="truncate">{title ?? 'Interactive 3D Scientific Visualization'}</span>
          <span className="hidden md:inline text-[11px] text-slate-500">
            · Drag to rotate · Scroll/pinch to zoom · Right-drag to pan
          </span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded text-[11px] font-medium border transition-colors ${
              autoRotate
                ? 'bg-cyan-500/15 border-cyan-400/60 text-cyan-200'
                : 'bg-slate-900 border-slate-700 text-slate-300 hover:border-cyan-500/50'
            }`}
            aria-label={autoRotate ? 'Pause 3D auto-rotation' : 'Play 3D auto-rotation'}
          >
            {autoRotate ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            <span>{autoRotate ? 'Pause Rotation' : 'Auto-Rotate'}</span>
          </button>

          <button
            type="button"
            onClick={handleResetView}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-[11px] font-medium border border-slate-700 bg-slate-900 text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200 transition-colors"
            aria-label="Reset 3D camera view"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Reset View</span>
          </button>
        </div>
      </div>

      {/* Pure WebGL Canvas Container */}
      {webglError ? (
        <div style={{ height }} className="flex items-center justify-center p-6 text-sm text-amber-300 bg-[#050915]">
          {webglError}
        </div>
      ) : (
        <div
          ref={canvasHostRef}
          style={{ height }}
          className="w-full bg-[#050915] touch-none"
          role="img"
          aria-label={`Interactive auto-rotating 3D WebGL model: ${title ?? variant}`}
        />
      )}

      {/* Legend, Hover Tooltip Readout & Mathematical Limitation Note */}
      <div className="px-3.5 py-2.5 border-t border-slate-800 bg-[#091224] space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-3">
            {meta.legend.map((item) => (
              <span key={item.label} className="inline-flex items-center gap-1.5 text-slate-300">
                <span className="w-2.5 h-2.5 rounded-full inline-block" style={{ backgroundColor: item.color }} />
                {item.label}
              </span>
            ))}
          </div>
          <span className="font-mono text-cyan-300 truncate max-w-full">
            {hoveredTip || telemetry}
          </span>
        </div>

        {limitationNote && (
          <div className="flex items-start gap-1.5 text-[11px] text-slate-400 pt-1 border-t border-slate-800/70">
            <Info className="w-3.5 h-3.5 text-violet-400 shrink-0 mt-0.5" />
            <span>{limitationNote}</span>
          </div>
        )}
      </div>
    </div>
  );
};
