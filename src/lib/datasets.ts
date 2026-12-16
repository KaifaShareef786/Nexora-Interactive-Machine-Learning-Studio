/**
 * Documented synthetic dataset generators and CSV parsing utilities.
 * Every synthetic generator uses SeededRNG (Mulberry32) and is explicitly labelled "synthetic".
 * Real datasets are loaded from /public/data CSV files with full source attribution.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import { SeededRNG } from './rng';

export interface ClassificationDataset {
  name: string;
  kind: 'synthetic' | 'real';
  X: number[][];
  y: number[];
  featureNames: string[];
  classNames: string[];
  description: string;
}

export interface RegressionDataset {
  name: string;
  kind: 'synthetic' | 'real';
  X: number[][];
  y: number[];
  featureNames: string[];
  targetName: string;
  description: string;
}

export interface ManifoldDataset {
  name: string;
  kind: 'synthetic';
  X: number[][];
  colorParam: number[];
  description: string;
}

/** Synthetic Gaussian blobs (2D or 3D). */
export function makeBlobs(
  nSamples = 120,
  numClusters = 3,
  clusterStd = 0.75,
  seed = 42,
  dim: 2 | 3 = 2
): ClassificationDataset {
  const rng = new SeededRNG(seed);
  const presetCenters2D = [
    [-2.4, -1.6],
    [2.4, -1.2],
    [0.0, 2.5],
    [-2.5, 2.4],
    [2.7, 2.3],
    [0.0, -3.1],
  ];
  const presetCenters3D = [
    [-2.3, -1.8, -1.4],
    [2.3, -1.5, 1.6],
    [0.2, 2.4, -1.2],
    [-2.2, 2.1, 2.0],
    [2.5, 2.0, -2.0],
    [0.0, -2.6, 2.4],
  ];

  const X: number[][] = [];
  const y: number[] = [];
  const k = Math.max(2, Math.min(6, numClusters));

  for (let i = 0; i < nSamples; i++) {
    const c = i % k;
    const center = dim === 3 ? presetCenters3D[c] : presetCenters2D[c];
    const point = center.map((coord) => coord + rng.normal(0, clusterStd));
    X.push(point);
    y.push(c);
  }

  return {
    name: `Synthetic Gaussian Blobs (${k} clusters, ${dim}D)`,
    kind: 'synthetic',
    X,
    y,
    featureNames: dim === 3 ? ['x₁', 'x₂', 'x₃'] : ['x₁', 'x₂'],
    classNames: Array.from({ length: k }, (_, i) => `Class ${i}`),
    description: `Synthetic isotropic Gaussian clusters generated via Box-Muller with σ = ${clusterStd.toFixed(2)} and seed = ${seed}.`,
  };
}

/** Synthetic two interleaving half-moons (non-linear boundary). */
export function makeMoons(nSamples = 140, noise = 0.16, seed = 42): ClassificationDataset {
  const rng = new SeededRNG(seed);
  const X: number[][] = [];
  const y: number[] = [];
  const n0 = Math.floor(nSamples / 2);
  const n1 = nSamples - n0;

  for (let i = 0; i < n0; i++) {
    const t = (Math.PI * i) / Math.max(1, n0 - 1);
    X.push([Math.cos(t) + rng.normal(0, noise), Math.sin(t) + rng.normal(0, noise)]);
    y.push(0);
  }
  for (let i = 0; i < n1; i++) {
    const t = (Math.PI * i) / Math.max(1, n1 - 1);
    X.push([1 - Math.cos(t) + rng.normal(0, noise), 0.5 - Math.sin(t) + rng.normal(0, noise)]);
    y.push(1);
  }

  return {
    name: 'Synthetic Two Moons',
    kind: 'synthetic',
    X,
    y,
    featureNames: ['x₁', 'x₂'],
    classNames: ['Upper Moon (0)', 'Lower Moon (1)'],
    description: `Synthetic non-linearly separable half-moons (noise σ = ${noise.toFixed(2)}, seed = ${seed}).`,
  };
}

/** Synthetic concentric circles (ideal for RBF kernel SVM / feature lifting). */
export function makeCircles(
  nSamples = 140,
  noise = 0.09,
  factor = 0.45,
  seed = 42
): ClassificationDataset {
  const rng = new SeededRNG(seed);
  const X: number[][] = [];
  const y: number[] = [];
  const nInner = Math.floor(nSamples / 2);
  const nOuter = nSamples - nInner;

  for (let i = 0; i < nOuter; i++) {
    const t = (2 * Math.PI * i) / nOuter;
    X.push([Math.cos(t) + rng.normal(0, noise), Math.sin(t) + rng.normal(0, noise)]);
    y.push(0);
  }
  for (let i = 0; i < nInner; i++) {
    const t = (2 * Math.PI * i) / nInner;
    X.push([
      factor * Math.cos(t) + rng.normal(0, noise),
      factor * Math.sin(t) + rng.normal(0, noise),
    ]);
    y.push(1);
  }

  return {
    name: 'Synthetic Concentric Circles',
    kind: 'synthetic',
    X,
    y,
    featureNames: ['x₁', 'x₂'],
    classNames: ['Outer Ring (0)', 'Inner Ring (1)'],
    description: `Synthetic concentric rings with radius ratio ${factor} and Gaussian noise σ = ${noise.toFixed(2)}.`,
  };
}

/** Synthetic XOR quadrants (linear classifier failure case). */
export function makeXOR(nSamples = 140, noise = 0.35, seed = 42): ClassificationDataset {
  const rng = new SeededRNG(seed);
  const X: number[][] = [];
  const y: number[] = [];
  const corners = [
    [-1.6, -1.6, 0],
    [1.6, 1.6, 0],
    [-1.6, 1.6, 1],
    [1.6, -1.6, 1],
  ];
  for (let i = 0; i < nSamples; i++) {
    const [cx, cy, cls] = corners[i % 4];
    X.push([cx + rng.normal(0, noise), cy + rng.normal(0, noise)]);
    y.push(cls);
  }
  return {
    name: 'Synthetic XOR Quadrants',
    kind: 'synthetic',
    X,
    y,
    featureNames: ['x₁', 'x₂'],
    classNames: ['Diagonal Same (0)', 'Diagonal Opposite (1)'],
    description: `Synthetic XOR parity pattern demonstrating failure of purely linear boundaries (σ = ${noise.toFixed(2)}).`,
  };
}

/** Synthetic stretched/anisotropic clusters (failure case for spherical k-Means). */
export function makeAnisotropic(nSamples = 150, seed = 42): ClassificationDataset {
  const base = makeBlobs(nSamples, 3, 0.55, seed, 2);
  // Apply shear/stretch transformation
  const X = base.X.map(([a, b]) => [0.6 * a - 0.6 * b, -0.4 * a + 0.8 * b]);
  return {
    name: 'Synthetic Anisotropic Blobs',
    kind: 'synthetic',
    X,
    y: base.y,
    featureNames: ['x₁', 'x₂'],
    classNames: ['Cluster 0', 'Cluster 1', 'Cluster 2'],
    description: 'Synthetic linearly sheared elliptical clusters showing k-Means spherical-cluster bias.',
  };
}

/** Synthetic unscaled features (failure case for unnormalized kNN / PCA). */
export function makeUnscaledBlobs(nSamples = 120, seed = 42): ClassificationDataset {
  const base = makeBlobs(nSamples, 2, 0.65, seed, 2);
  // x1 has tiny informative separation, x2 has 100x larger scale noise
  const rng = new SeededRNG(seed + 101);
  const X = base.X.map(([a], i) => [
    base.y[i] === 0 ? -0.9 + a * 0.15 : 0.9 + a * 0.15,
    rng.normal(0, 60),
  ]);
  return {
    name: 'Synthetic Unscaled Features (100× scale mismatch)',
    kind: 'synthetic',
    X,
    y: base.y,
    featureNames: ['Informative x₁ (scale ~1)', 'Noisy x₂ (scale ~100)'],
    classNames: ['Class 0', 'Class 1'],
    description: 'Synthetic dataset where x₂ has 60× larger standard deviation than informative x₁, swamping unscaled Euclidean distance.',
  };
}

/** Synthetic noisy linear (or quadratic) regression dataset in 1D or 2D. */
export function makeLinearRegressionData(
  nSamples = 60,
  noise = 1.2,
  seed = 42,
  mode: '1d-linear' | '1d-nonlinear' | '2d-plane' = '1d-linear'
): RegressionDataset {
  const rng = new SeededRNG(seed);
  const X: number[][] = [];
  const y: number[] = [];

  if (mode === '2d-plane') {
    for (let i = 0; i < nSamples; i++) {
      const x1 = rng.uniform(-3, 3);
      const x2 = rng.uniform(-3, 3);
      const val = 1.8 * x1 - 1.1 * x2 + 2.5 + rng.normal(0, noise);
      X.push([x1, x2]);
      y.push(val);
    }
    return {
      name: 'Synthetic 2D Linear Plane',
      kind: 'synthetic',
      X,
      y,
      featureNames: ['x₁', 'x₂'],
      targetName: 'y',
      description: `Synthetic plane y = 1.8x₁ - 1.1x₂ + 2.5 + ε with ε ~ N(0, ${noise.toFixed(2)}²).`,
    };
  }

  for (let i = 0; i < nSamples; i++) {
    const x = -3 + (6 * i) / Math.max(1, nSamples - 1) + rng.uniform(-0.08, 0.08);
    const clean =
      mode === '1d-nonlinear'
        ? 0.55 * x * x * x - 1.4 * x + 1.0
        : 2.2 * x + 1.5;
    X.push([x]);
    y.push(clean + rng.normal(0, noise));
  }

  return {
    name: mode === '1d-nonlinear' ? 'Synthetic Cubic Curve' : 'Synthetic Noisy Line',
    kind: 'synthetic',
    X,
    y,
    featureNames: ['x'],
    targetName: 'y',
    description:
      mode === '1d-nonlinear'
        ? `Synthetic cubic y = 0.55x³ - 1.4x + 1 + ε (σ = ${noise.toFixed(2)}) for underfitting/polynomial analysis.`
        : `Synthetic linear trend y = 2.2x + 1.5 + ε (σ = ${noise.toFixed(2)}).`,
  };
}

/** Synthetic 3D Swiss Roll manifold. */
export function makeSwissRoll(nSamples = 180, noise = 0.25, seed = 42): ManifoldDataset {
  const rng = new SeededRNG(seed);
  const X: number[][] = [];
  const colorParam: number[] = [];
  for (let i = 0; i < nSamples; i++) {
    const t = 1.5 * Math.PI * (1 + 2 * rng.next());
    const height = 12 * rng.next();
    const x = t * Math.cos(t) + rng.normal(0, noise);
    const y = height + rng.normal(0, noise);
    const z = t * Math.sin(t) + rng.normal(0, noise);
    X.push([x, y, z]);
    colorParam.push(t);
  }
  return {
    name: 'Synthetic 3D Swiss Roll',
    kind: 'synthetic',
    X,
    colorParam,
    description: `Synthetic 2D manifold rolled in ℝ³: (t cos t, h, t sin t) + ε (σ = ${noise.toFixed(2)}).`,
  };
}

/** Synthetic 3D S-Curve manifold. */
export function makeSCurve(nSamples = 180, noise = 0.08, seed = 42): ManifoldDataset {
  const rng = new SeededRNG(seed);
  const X: number[][] = [];
  const colorParam: number[] = [];
  for (let i = 0; i < nSamples; i++) {
    const t = 3 * Math.PI * (rng.next() - 0.5);
    const height = 2.0 * rng.next();
    const x = Math.sin(t) + rng.normal(0, noise);
    const y = height + rng.normal(0, noise);
    const z = Math.sign(t) * (Math.cos(t) - 1) + rng.normal(0, noise);
    X.push([x, y, z]);
    colorParam.push(t);
  }
  return {
    name: 'Synthetic 3D S-Curve',
    kind: 'synthetic',
    X,
    colorParam,
    description: `Synthetic 2D S-curve manifold embedded in ℝ³ (σ = ${noise.toFixed(2)}).`,
  };
}

/** Simple RFC-4180-tolerant CSV parser for client-side dataset loading. */
export function parseCSV(csvText: string): { headers: string[]; rows: string[][] } {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length === 0) return { headers: [], rows: [] };
  const splitLine = (line: string): string[] => {
    const cells: string[] = [];
    let current = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        inQuotes = !inQuotes;
      } else if (ch === ',' && !inQuotes) {
        cells.push(current.trim());
        current = '';
      } else {
        current += ch;
      }
    }
    cells.push(current.trim());
    return cells;
  };
  const headers = splitLine(lines[0]);
  const rows = lines.slice(1).map(splitLine);
  return { headers, rows };
}
