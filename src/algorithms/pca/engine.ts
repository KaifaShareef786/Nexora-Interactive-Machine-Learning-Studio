/**
 * From-scratch Principal Component Analysis (PCA) engine.
 * Computes standardization (toggleable), sample covariance matrix, Jacobi eigen-decomposition,
 * SVD singular values relation (sigma_k = sqrt((n - 1) * lambda_k)), projections,
 * inverse reconstruction, and reconstruction MSE.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import {
  covarianceMatrix,
  dot,
  jacobiEigenSymmetric,
  standardizeMatrix,
} from '../../lib/linalg';

export interface PCAResult {
  standardized: boolean;
  means: number[];
  stds: number[];
  XProcessed: number[][];
  covariance: number[][];
  eigenvalues: number[];
  singularValues: number[];
  components: number[][]; // components[k] is the k-th principal direction (length d)
  explainedVarianceRatio: number[];
  cumulativeVarianceRatio: number[];
  scores: number[][]; // Full projection onto all d PCs
  reconstructed: number[][]; // Reconstructed in processed space using nComponents
  reconstructedOriginal: number[][]; // Reconstructed in original feature scale
  reconstructionMSE: number;
  nComponents: number;
}

export function fitPCA(
  X: readonly (readonly number[])[],
  nComponents = 2,
  standardize = true
): PCAResult {
  const n = X.length;
  const d = X[0]?.length ?? 1;
  const kSafe = Math.max(1, Math.min(nComponents, d));

  const { XScaled: XProcessed, means, stds } = standardizeMatrix(X, standardize);
  const covariance = covarianceMatrix(XProcessed);
  const { eigenvalues: rawEigs, eigenvectors: components } = jacobiEigenSymmetric(covariance);

  const eigenvalues = rawEigs.map((v) => Math.max(0, v));
  const totalVar = eigenvalues.reduce((a, b) => a + b, 0);
  const explainedVarianceRatio =
    totalVar > 1e-12 ? eigenvalues.map((v) => v / totalVar) : eigenvalues.map(() => 0);

  const cumulativeVarianceRatio: number[] = [];
  let acc = 0;
  for (const r of explainedVarianceRatio) {
    acc += r;
    cumulativeVarianceRatio.push(acc);
  }

  // Exact mathematical identity between covariance eigenvalues and SVD singular values:
  // lambda_k = sigma_k^2 / (n - 1)  =>  sigma_k = sqrt((n - 1) * lambda_k)
  const singularValues = eigenvalues.map((lam) => Math.sqrt(Math.max(0, (n - 1) * lam)));

  // Project onto all principal axes
  const scores = XProcessed.map((row) => components.map((vec) => dot(row, vec)));

  // Reconstruct using top kSafe components
  const reconstructed = scores.map((z) => {
    const out = Array<number>(d).fill(0);
    for (let c = 0; c < kSafe; c++) {
      for (let j = 0; j < d; j++) {
        out[j] += z[c] * components[c][j];
      }
    }
    return out;
  });

  const reconstructedOriginal = reconstructed.map((row) =>
    row.map((val, j) => val * stds[j] + means[j])
  );

  // Reconstruction MSE in processed space (equals sum of discarded eigenvalues * (n-1)/n)
  let mseSum = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const diff = XProcessed[i][j] - reconstructed[i][j];
      mseSum += diff * diff;
    }
  }
  const reconstructionMSE = mseSum / Math.max(1, n);

  return {
    standardized: standardize,
    means,
    stds,
    XProcessed,
    covariance,
    eigenvalues,
    singularValues,
    components,
    explainedVarianceRatio,
    cumulativeVarianceRatio,
    scores,
    reconstructed,
    reconstructedOriginal,
    reconstructionMSE,
    nComponents: kSafe,
  };
}
