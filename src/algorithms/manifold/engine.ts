/**
 * From-scratch Manifold Learning engines:
 * 1. Classical Multidimensional Scaling (MDS)
 * 2. Isomap (symmetric kNN graph + Dijkstra all-pairs geodesic distances + Classical MDS)
 * 3. Locally Linear Embedding (LLE — constrained local least squares + bottom eigenvectors)
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import {
  jacobiEigenSymmetric,
  pairwiseEuclideanMatrix,
  solveLinearSystem,
  zeros,
} from '../../lib/linalg';
import { trustworthinessScore } from '../../lib/metrics';

export interface ManifoldEmbeddingResult {
  method: 'mds' | 'isomap' | 'lle';
  embedding: number[][]; // n x 2
  trustworthiness: number;
  disconnectedPairs?: number;
  edges?: Array<[number, number]>;
  note: string;
}

/** Classical MDS from a symmetric pairwise distance matrix D. */
export function classicalMDSFromDistances(D: readonly (readonly number[])[], outDim = 2): number[][] {
  const n = D.length;
  if (n === 0) return [];

  const D2 = zeros(n, n);
  const rowMeans = Array<number>(n).fill(0);
  let grandMean = 0;

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = D[i][j] * D[i][j];
      D2[i][j] = v;
      rowMeans[i] += v;
      grandMean += v;
    }
    rowMeans[i] /= n;
  }
  grandMean /= n * n;

  // Double-centered Gram matrix B = -0.5 * H * D^(2) * H
  const B = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      const val = -0.5 * (D2[i][j] - rowMeans[i] - rowMeans[j] + grandMean);
      B[i][j] = val;
      B[j][i] = val;
    }
  }

  const { eigenvalues, eigenvectors } = jacobiEigenSymmetric(B, 80, 1e-8);
  const emb = zeros(n, outDim);
  for (let c = 0; c < outDim; c++) {
    const scale = Math.sqrt(Math.max(0, eigenvalues[c] ?? 0));
    const vec = eigenvectors[c];
    if (!vec) continue;
    for (let i = 0; i < n; i++) {
      emb[i][c] = vec[i] * scale;
    }
  }
  return emb;
}

export function runClassicalMDS(X: readonly (readonly number[])[]): ManifoldEmbeddingResult {
  const D = pairwiseEuclideanMatrix(X);
  const embedding = classicalMDSFromDistances(D, 2);
  const trust = trustworthinessScore(X, embedding, 7);
  return {
    method: 'mds',
    embedding,
    trustworthiness: trust,
    note: 'Classical MDS preserves straight-line Euclidean distances (equivalent to linear PCA on Euclidean matrices).',
  };
}

/** Build symmetric k-nearest-neighbour adjacency list & edge list. */
function buildKNNGraph(D: readonly (readonly number[])[], k: number) {
  const n = D.length;
  const kSafe = Math.max(2, Math.min(k, n - 1));
  const adj: Array<Map<number, number>> = Array.from({ length: n }, () => new Map());
  const neighbourLists: number[][] = [];

  for (let i = 0; i < n; i++) {
    const order = Array.from({ length: n }, (_, j) => j)
      .filter((j) => j !== i)
      .sort((a, b) => D[i][a] - D[i][b])
      .slice(0, kSafe);
    neighbourLists.push(order);
    for (const nb of order) {
      adj[i].set(nb, D[i][nb]);
      adj[nb].set(i, D[i][nb]);
    }
  }

  const edges: Array<[number, number]> = [];
  for (let i = 0; i < n; i++) {
    for (const j of adj[i].keys()) {
      if (i < j) edges.push([i, j]);
    }
  }
  return { adj, neighbourLists, edges };
}

/** Dijkstra shortest paths from source s on symmetric adjacency graph. */
function dijkstraFrom(adj: readonly Map<number, number>[], source: number): number[] {
  const n = adj.length;
  const dist = Array<number>(n).fill(Infinity);
  const visited = Array<boolean>(n).fill(false);
  dist[source] = 0;

  for (let step = 0; step < n; step++) {
    let u = -1;
    let best = Infinity;
    for (let i = 0; i < n; i++) {
      if (!visited[i] && dist[i] < best) {
        best = dist[i];
        u = i;
      }
    }
    if (u === -1 || !Number.isFinite(best)) break;
    visited[u] = true;

    for (const [v, w] of adj[u].entries()) {
      const alt = dist[u] + w;
      if (alt < dist[v]) dist[v] = alt;
    }
  }
  return dist;
}

export function runIsomap(
  X: readonly (readonly number[])[],
  k = 8
): ManifoldEmbeddingResult {
  const n = X.length;
  const D = pairwiseEuclideanMatrix(X);
  const { adj, edges } = buildKNNGraph(D, k);

  const G = zeros(n, n);
  let maxFinite = 0;
  let disconnectedPairs = 0;

  for (let i = 0; i < n; i++) {
    const dists = dijkstraFrom(adj, i);
    for (let j = 0; j < n; j++) {
      G[i][j] = dists[j];
      if (Number.isFinite(dists[j]) && dists[j] > maxFinite) {
        maxFinite = dists[j];
      }
    }
  }

  const fallbackDist = maxFinite > 0 ? maxFinite * 1.5 : 10;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (!Number.isFinite(G[i][j])) {
        G[i][j] = fallbackDist;
        disconnectedPairs++;
      }
    }
  }

  const embedding = classicalMDSFromDistances(G, 2);
  const trust = trustworthinessScore(X, embedding, 7);

  let note = `Isomap computed geodesic shortest paths on the ${k}-NN graph (${edges.length} edges).`;
  if (disconnectedPairs > 0) {
    note += ` Warning: ${Math.floor(disconnectedPairs / 2)} disconnected pairs occurred because k = ${k} is too small; increase k to connect the manifold.`;
  } else if (k >= 16) {
    note += ` Caution: large k = ${k} can create short-circuit edges across folds of the Swiss roll, collapsing the manifold.`;
  }

  return {
    method: 'isomap',
    embedding,
    trustworthiness: trust,
    disconnectedPairs: Math.floor(disconnectedPairs / 2),
    edges,
    note,
  };
}

/** Locally Linear Embedding (Roweis & Saul, 2000). */
export function runLLE(
  X: readonly (readonly number[])[],
  k = 8,
  reg = 1e-3
): ManifoldEmbeddingResult {
  const n = X.length;
  const d = X[0]?.length ?? 3;
  const D = pairwiseEuclideanMatrix(X);
  const { neighbourLists, edges } = buildKNNGraph(D, k);

  // Step 1: Solve local reconstruction weights W_ij minimizing ||x_i - sum_j W_ij x_j||^2 s.t. sum_j W_ij = 1
  const W = zeros(n, n);
  for (let i = 0; i < n; i++) {
    const nbs = neighbourLists[i];
    const m = nbs.length;
    const Z = nbs.map((j) => Array.from({ length: d }, (_, dim) => X[j][dim] - X[i][dim]));

    // Local Gram matrix C = Z Z^T (m x m)
    const C = zeros(m, m);
    let trace = 0;
    for (let a = 0; a < m; a++) {
      for (let b = a; b < m; b++) {
        let s = 0;
        for (let dim = 0; dim < d; dim++) s += Z[a][dim] * Z[b][dim];
        C[a][b] = s;
        C[b][a] = s;
      }
      trace += C[a][a];
    }
    const eps = reg * (trace > 1e-12 ? trace : 1);
    for (let a = 0; a < m; a++) C[a][a] += eps;

    const ones = Array<number>(m).fill(1);
    const wLocal = solveLinearSystem(C, ones);
    const wSum = wLocal.reduce((a, b) => a + b, 0);
    const normFactor = Math.abs(wSum) > 1e-12 ? wSum : 1;

    for (let a = 0; a < m; a++) {
      W[i][nbs[a]] = wLocal[a] / normFactor;
    }
  }

  // Step 2: Build M = (I - W)^T (I - W)
  const IminusW = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      IminusW[i][j] = (i === j ? 1 : 0) - W[i][j];
    }
  }

  const M = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      for (let r = 0; r < n; r++) s += IminusW[r][i] * IminusW[r][j];
      M[i][j] = s;
      M[j][i] = s;
    }
  }

  // Step 3: Bottom 2 non-trivial eigenvectors (smallest eigenvalues excluding the constant λ_0 ≈ 0)
  const { eigenvectors } = jacobiEigenSymmetric(M, 70, 1e-7);
  // jacobiEigenSymmetric returns descending order; smallest are at the end: n-1 (constant), n-2, n-3
  const v1 = eigenvectors[Math.max(0, n - 2)] ?? Array<number>(n).fill(0);
  const v2 = eigenvectors[Math.max(0, n - 3)] ?? Array<number>(n).fill(0);

  const embedding = Array.from({ length: n }, (_, i) => [v1[i], v2[i]]);
  const trust = trustworthinessScore(X, embedding, 7);

  return {
    method: 'lle',
    embedding,
    trustworthiness: trust,
    edges,
    note: `LLE solved local linear weights (k = ${k}, reg = ${reg}) and extracted the bottom two non-trivial eigenvectors of M = (I − W)ᵀ(I − W).`,
  };
}
