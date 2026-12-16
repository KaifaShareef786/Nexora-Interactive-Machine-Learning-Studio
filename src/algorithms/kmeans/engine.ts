/**
 * From-scratch k-Means Clustering engine (Lloyd's algorithm + k-Means++ initialization).
 * Records every assignment and centroid-update step for deterministic animation.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import { euclideanDistance } from '../../lib/linalg';
import { computeInertia, silhouetteScore } from '../../lib/metrics';
import { SeededRNG } from '../../lib/rng';

export type KMeansInit = 'kmeans++' | 'random';

export interface KMeansStep {
  iteration: number;
  phase: 'init' | 'assign' | 'update' | 'converged';
  centroids: number[][];
  labels: number[];
  inertia: number;
  maxShift: number;
  note: string;
}

export interface KMeansResult {
  k: number;
  init: KMeansInit;
  centroids: number[][];
  labels: number[];
  inertia: number;
  silhouette: number;
  iterations: number;
  converged: boolean;
  steps: KMeansStep[];
}

function assignLabels(X: readonly (readonly number[])[], centroids: readonly (readonly number[])[]): number[] {
  return X.map((pt) => {
    let bestC = 0;
    let bestD = Infinity;
    for (let c = 0; c < centroids.length; c++) {
      let d2 = 0;
      for (let j = 0; j < pt.length; j++) {
        const diff = pt[j] - centroids[c][j];
        d2 += diff * diff;
      }
      if (d2 < bestD) {
        bestD = d2;
        bestC = c;
      }
    }
    return bestC;
  });
}

function initCentroids(
  X: readonly (readonly number[])[],
  k: number,
  init: KMeansInit,
  rng: SeededRNG
): number[][] {
  const n = X.length;
  const kSafe = Math.max(1, Math.min(k, n));

  if (init === 'random') {
    const idxs = rng.sampleIndices(n, kSafe);
    return idxs.map((idx) => [...X[idx]]);
  }

  // k-Means++ (Arthur & Vassilvitskii, 2007)
  const centroids: number[][] = [];
  const firstIdx = rng.randint(0, n);
  centroids.push([...X[firstIdx]]);

  while (centroids.length < kSafe) {
    const distSq = X.map((pt) => {
      let minD2 = Infinity;
      for (const c of centroids) {
        let d2 = 0;
        for (let j = 0; j < pt.length; j++) {
          const diff = pt[j] - c[j];
          d2 += diff * diff;
        }
        if (d2 < minD2) minD2 = d2;
      }
      return minD2;
    });

    const total = distSq.reduce((a, b) => a + b, 0);
    if (total <= 1e-12) {
      centroids.push([...X[rng.randint(0, n)]]);
      continue;
    }

    const r = rng.next() * total;
    let cum = 0;
    let chosen = n - 1;
    for (let i = 0; i < n; i++) {
      cum += distSq[i];
      if (cum >= r) {
        chosen = i;
        break;
      }
    }
    centroids.push([...X[chosen]]);
  }
  return centroids;
}

export function runKMeans(
  X: readonly (readonly number[])[],
  k: number,
  options: { init?: KMeansInit; maxIter?: number; tol?: number; seed?: number; initialCentroids?: number[][] } = {}
): KMeansResult {
  const init = options.init ?? 'kmeans++';
  const maxIter = options.maxIter ?? 30;
  const tol = options.tol ?? 1e-5;
  const seed = options.seed ?? 42;
  const n = X.length;
  const dim = X[0]?.length ?? 2;
  const kSafe = Math.max(1, Math.min(k, n));
  const rng = new SeededRNG(seed);

  let centroids = options.initialCentroids
    ? options.initialCentroids.map((c) => [...c])
    : initCentroids(X, kSafe, init, rng);

  let labels = assignLabels(X, centroids);
  let curInertia = computeInertia(X, labels, centroids);
  const steps: KMeansStep[] = [
    {
      iteration: 0,
      phase: 'init',
      centroids: centroids.map((c) => [...c]),
      labels: [...labels],
      inertia: curInertia,
      maxShift: 0,
      note: `Initialized ${kSafe} centroids using ${init === 'kmeans++' ? 'k-Means++ D²-weighted seeding' : 'uniform random sampling'}.`,
    },
  ];

  let converged = false;
  let iter = 0;

  for (iter = 1; iter <= maxIter; iter++) {
    // E-step / Assignment
    labels = assignLabels(X, centroids);
    const assignInertia = computeInertia(X, labels, centroids);
    steps.push({
      iteration: iter,
      phase: 'assign',
      centroids: centroids.map((c) => [...c]),
      labels: [...labels],
      inertia: assignInertia,
      maxShift: 0,
      note: `Iteration ${iter} (Assign): Assigned every point to its nearest centroid by Euclidean distance. WCSS = ${assignInertia.toFixed(3)}.`,
    });

    // M-step / Update centroids
    const nextCentroids: number[][] = Array.from({ length: kSafe }, () => Array<number>(dim).fill(0));
    const counts = Array<number>(kSafe).fill(0);
    for (let i = 0; i < n; i++) {
      const c = labels[i];
      counts[c]++;
      for (let j = 0; j < dim; j++) nextCentroids[c][j] += X[i][j];
    }

    let maxShift = 0;
    for (let c = 0; c < kSafe; c++) {
      if (counts[c] > 0) {
        for (let j = 0; j < dim; j++) nextCentroids[c][j] /= counts[c];
      } else {
        // Re-seed empty cluster to farthest point from its current centroid
        nextCentroids[c] = [...X[rng.randint(0, n)]];
      }
      const shift = euclideanDistance(centroids[c], nextCentroids[c]);
      if (shift > maxShift) maxShift = shift;
    }

    centroids = nextCentroids;
    curInertia = computeInertia(X, labels, centroids);

    if (maxShift <= tol) {
      converged = true;
      steps.push({
        iteration: iter,
        phase: 'converged',
        centroids: centroids.map((c) => [...c]),
        labels: [...labels],
        inertia: curInertia,
        maxShift,
        note: `Converged at iteration ${iter}: maximum centroid shift ${maxShift.toExponential(2)} ≤ ${tol}.`,
      });
      break;
    }

    steps.push({
      iteration: iter,
      phase: 'update',
      centroids: centroids.map((c) => [...c]),
      labels: [...labels],
      inertia: curInertia,
      maxShift,
      note: `Iteration ${iter} (Update): Recomputed cluster means. Max centroid shift = ${maxShift.toFixed(4)}, WCSS = ${curInertia.toFixed(3)}.`,
    });
  }

  const sil = kSafe >= 2 ? silhouetteScore(X, labels) : 0;

  return {
    k: kSafe,
    init,
    centroids,
    labels,
    inertia: curInertia,
    silhouette: sil,
    iterations: iter,
    converged,
    steps,
  };
}

export interface ElbowPoint {
  k: number;
  inertia: number;
  silhouette: number;
}

export function computeElbowAndSilhouette(
  X: readonly (readonly number[])[],
  maxK = 7,
  init: KMeansInit = 'kmeans++',
  seed = 42
): ElbowPoint[] {
  const upper = Math.min(maxK, Math.max(2, X.length - 1));
  const out: ElbowPoint[] = [];
  for (let k = 1; k <= upper; k++) {
    const res = runKMeans(X, k, { init, seed });
    out.push({ k, inertia: res.inertia, silhouette: k >= 2 ? res.silhouette : 0 });
  }
  return out;
}
