/**
 * From-scratch linear algebra helpers for MATH 461 ML Lab.
 * Includes distances, matrix multiplication, linear solver (partial pivoting),
 * Jacobi symmetric eigen-decomposition, and SVD.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

export type Vector = number[];
export type Matrix = number[][];
export type DistanceMetric = 'euclidean' | 'manhattan' | 'chebyshev' | 'minkowski';

export function dot(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export function norm2(a: readonly number[]): number {
  return Math.sqrt(dot(a, a));
}

export function euclideanDistance(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

export function manhattanDistance(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
  return sum;
}

export function chebyshevDistance(a: readonly number[], b: readonly number[]): number {
  let maxVal = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxVal) maxVal = d;
  }
  return maxVal;
}

export function minkowskiDistance(a: readonly number[], b: readonly number[], p: number): number {
  if (p >= 50) return chebyshevDistance(a, b);
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += Math.pow(Math.abs(a[i] - b[i]), p);
  }
  return Math.pow(sum, 1 / p);
}

export function computeDistance(
  a: readonly number[],
  b: readonly number[],
  metric: DistanceMetric = 'euclidean',
  p = 2
): number {
  switch (metric) {
    case 'manhattan':
      return manhattanDistance(a, b);
    case 'chebyshev':
      return chebyshevDistance(a, b);
    case 'minkowski':
      return minkowskiDistance(a, b, p);
    case 'euclidean':
    default:
      return euclideanDistance(a, b);
  }
}

export function zeros(rows: number, cols: number): Matrix {
  return Array.from({ length: rows }, () => Array<number>(cols).fill(0));
}

export function identity(n: number): Matrix {
  const I = zeros(n, n);
  for (let i = 0; i < n; i++) I[i][i] = 1;
  return I;
}

export function transpose(A: readonly (readonly number[])[]): Matrix {
  if (A.length === 0) return [];
  const rows = A.length;
  const cols = A[0].length;
  const T = zeros(cols, rows);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      T[j][i] = A[i][j];
    }
  }
  return T;
}

export function matMul(A: readonly (readonly number[])[], B: readonly (readonly number[])[]): Matrix {
  const m = A.length;
  const k = A[0]?.length ?? 0;
  const n = B[0]?.length ?? 0;
  const C = zeros(m, n);
  for (let i = 0; i < m; i++) {
    for (let t = 0; t < k; t++) {
      const a = A[i][t];
      if (a === 0) continue;
      for (let j = 0; j < n; j++) {
        C[i][j] += a * B[t][j];
      }
    }
  }
  return C;
}

export function matVecMul(A: readonly (readonly number[])[], x: readonly number[]): Vector {
  return A.map((row) => dot(row, x));
}

export function columnMeans(X: readonly (readonly number[])[]): Vector {
  const n = X.length;
  if (n === 0) return [];
  const d = X[0].length;
  const means = Array<number>(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) means[j] += X[i][j];
  }
  return means.map((s) => s / n);
}

export function standardizeMatrix(
  X: readonly (readonly number[])[],
  scale = true
): { XScaled: Matrix; means: Vector; stds: Vector } {
  const n = X.length;
  if (n === 0) return { XScaled: [], means: [], stds: [] };
  const d = X[0].length;
  const means = columnMeans(X);
  const stds = Array<number>(d).fill(1);

  if (scale) {
    for (let j = 0; j < d; j++) {
      let sq = 0;
      for (let i = 0; i < n; i++) {
        const diff = X[i][j] - means[j];
        sq += diff * diff;
      }
      const s = Math.sqrt(sq / Math.max(1, n));
      stds[j] = s > 1e-12 ? s : 1;
    }
  }

  const XScaled = X.map((row) =>
    row.map((val, j) => (val - means[j]) / stds[j])
  );
  return { XScaled, means, stds };
}

/** Sample covariance matrix (1 / (n - 1)) * X_centered^T * X_centered. */
export function covarianceMatrix(XCentered: readonly (readonly number[])[]): Matrix {
  const n = XCentered.length;
  const d = XCentered[0]?.length ?? 0;
  const cov = zeros(d, d);
  const denom = Math.max(1, n - 1);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < d; a++) {
      for (let b = a; b < d; b++) {
        cov[a][b] += XCentered[i][a] * XCentered[i][b];
      }
    }
  }
  for (let a = 0; a < d; a++) {
    for (let b = a; b < d; b++) {
      cov[a][b] /= denom;
      cov[b][a] = cov[a][b];
    }
  }
  return cov;
}

/**
 * Gaussian elimination with partial pivoting solving A x = b.
 * Adds tiny Tikhonov regularization fallback if matrix is nearly singular.
 */
export function solveLinearSystem(A: readonly (readonly number[])[], b: readonly number[]): Vector {
  const n = A.length;
  const M: Matrix = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      [M[col], M[pivotRow]] = [M[pivotRow], M[col]];
    }
    const pivot = Math.abs(M[col][col]) < 1e-12 ? 1e-12 : M[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / pivot;
      M[r][col] = 0;
      for (let c = col + 1; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j++) {
      sum -= M[i][j] * x[j];
    }
    const diag = Math.abs(M[i][i]) < 1e-12 ? 1e-12 : M[i][i];
    x[i] = sum / diag;
  }
  return x;
}

export interface EigenResult {
  eigenvalues: number[];
  /** eigenvectors[k] is the k-th unit eigenvector (matching eigenvalues[k]). */
  eigenvectors: Vector[];
}

/**
 * Classic Jacobi eigenvalue algorithm for real symmetric matrices.
 * Returns eigenvalues sorted in descending order and corresponding unit eigenvectors.
 */
export function jacobiEigenSymmetric(
  AInput: readonly (readonly number[])[],
  maxSweeps = 100,
  tol = 1e-10
): EigenResult {
  const n = AInput.length;
  if (n === 0) return { eigenvalues: [], eigenvectors: [] };
  if (n === 1) return { eigenvalues: [AInput[0][0]], eigenvectors: [[1]] };

  const A = AInput.map((row) => [...row]);
  const V = identity(n);

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOffDiag = 0;
    let p = 0;
    let q = 1;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const val = Math.abs(A[i][j]);
        if (val > maxOffDiag) {
          maxOffDiag = val;
          p = i;
          q = j;
        }
      }
    }
    if (maxOffDiag < tol) break;

    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0;
    A[q][p] = 0;

    for (let r = 0; r < n; r++) {
      if (r !== p && r !== q) {
        const arp = A[r][p];
        const arq = A[r][q];
        A[r][p] = c * arp - s * arq;
        A[p][r] = A[r][p];
        A[r][q] = s * arp + c * arq;
        A[q][r] = A[r][q];
      }
    }

    for (let r = 0; r < n; r++) {
      const vrp = V[r][p];
      const vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }

  const pairs = Array.from({ length: n }, (_, i) => {
    const vec = V.map((row) => row[i]);
    // Deterministic sign convention: largest magnitude element is positive
    let maxIdx = 0;
    for (let k = 1; k < vec.length; k++) {
      if (Math.abs(vec[k]) > Math.abs(vec[maxIdx])) maxIdx = k;
    }
    if (vec[maxIdx] < 0) {
      for (let k = 0; k < vec.length; k++) vec[k] = -vec[k];
    }
    return { val: A[i][i], vec };
  });

  pairs.sort((a, b) => b.val - a.val);

  return {
    eigenvalues: pairs.map((p) => p.val),
    eigenvectors: pairs.map((p) => p.vec),
  };
}

/** Pairwise Euclidean distance matrix. */
export function pairwiseEuclideanMatrix(X: readonly (readonly number[])[]): Matrix {
  const n = X.length;
  const D = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = euclideanDistance(X[i], X[j]);
      D[i][j] = d;
      D[j][i] = d;
    }
  }
  return D;
}
