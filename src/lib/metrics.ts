/**
 * Classification, regression, clustering, and manifold-embedding evaluation metrics.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import { euclideanDistance, pairwiseEuclideanMatrix } from './linalg';

export function accuracyScore(yTrue: readonly number[], yPred: readonly number[]): number {
  if (yTrue.length === 0) return 0;
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === yPred[i]) correct++;
  }
  return correct / yTrue.length;
}

export function confusionMatrix(
  yTrue: readonly number[],
  yPred: readonly number[],
  numClasses: number
): number[][] {
  const mat = Array.from({ length: numClasses }, () => Array<number>(numClasses).fill(0));
  for (let i = 0; i < yTrue.length; i++) {
    const t = yTrue[i];
    const p = yPred[i];
    if (t >= 0 && t < numClasses && p >= 0 && p < numClasses) {
      mat[t][p]++;
    }
  }
  return mat;
}

export interface BinaryMetrics {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  specificity: number;
}

export function binaryClassificationMetrics(
  yTrue: readonly number[],
  yPred: readonly number[]
): BinaryMetrics {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const t = yTrue[i] === 1 ? 1 : 0;
    const p = yPred[i] === 1 ? 1 : 0;
    if (t === 1 && p === 1) tp++;
    else if (t === 0 && p === 1) fp++;
    else if (t === 0 && p === 0) tn++;
    else fn++;
  }
  const total = Math.max(1, tp + fp + tn + fn);
  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  return { tp, fp, tn, fn, accuracy, precision, recall, f1, specificity };
}

export function macroF1Score(
  yTrue: readonly number[],
  yPred: readonly number[],
  numClasses: number
): number {
  const cm = confusionMatrix(yTrue, yPred, numClasses);
  let sumF1 = 0;
  for (let c = 0; c < numClasses; c++) {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    for (let i = 0; i < numClasses; i++) {
      if (i !== c) {
        fp += cm[i][c];
        fn += cm[c][i];
      }
    }
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    sumF1 += prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
  }
  return numClasses > 0 ? sumF1 / numClasses : 0;
}

export interface ROCResult {
  fpr: number[];
  tpr: number[];
  thresholds: number[];
  auc: number;
}

export function computeROC(yTrue: readonly number[], probs: readonly number[]): ROCResult {
  const pairs = yTrue.map((y, i) => ({ y: y === 1 ? 1 : 0, s: probs[i] }));
  pairs.sort((a, b) => b.s - a.s);

  const P = pairs.filter((p) => p.y === 1).length;
  const N = pairs.length - P;
  if (P === 0 || N === 0) {
    return { fpr: [0, 1], tpr: [0, 1], thresholds: [1, 0], auc: 0.5 };
  }

  const fpr: number[] = [0];
  const tpr: number[] = [0];
  const thresholds: number[] = [1.01];
  let tp = 0;
  let fp = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) tp++;
    else fp++;
    if (i === pairs.length - 1 || pairs[i].s !== pairs[i + 1].s) {
      fpr.push(fp / N);
      tpr.push(tp / P);
      thresholds.push(pairs[i].s);
    }
  }

  let auc = 0;
  for (let i = 1; i < fpr.length; i++) {
    auc += ((fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1])) / 2;
  }
  return { fpr, tpr, thresholds, auc };
}

export function mseScore(yTrue: readonly number[], yPred: readonly number[]): number {
  if (yTrue.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const d = yTrue[i] - yPred[i];
    sum += d * d;
  }
  return sum / yTrue.length;
}

export function rmseScore(yTrue: readonly number[], yPred: readonly number[]): number {
  return Math.sqrt(mseScore(yTrue, yPred));
}

export function maeScore(yTrue: readonly number[], yPred: readonly number[]): number {
  if (yTrue.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < yTrue.length; i++) sum += Math.abs(yTrue[i] - yPred[i]);
  return sum / yTrue.length;
}

export function r2Score(yTrue: readonly number[], yPred: readonly number[]): number {
  if (yTrue.length === 0) return 0;
  const mean = yTrue.reduce((a, b) => a + b, 0) / yTrue.length;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const r = yTrue[i] - yPred[i];
    const t = yTrue[i] - mean;
    ssRes += r * r;
    ssTot += t * t;
  }
  if (ssTot < 1e-12) return ssRes < 1e-12 ? 1 : 0;
  return 1 - ssRes / ssTot;
}

/** Within-Cluster Sum of Squares (inertia). */
export function computeInertia(
  X: readonly (readonly number[])[],
  labels: readonly number[],
  centroids: readonly (readonly number[])[]
): number {
  let sum = 0;
  for (let i = 0; i < X.length; i++) {
    const c = centroids[labels[i]];
    if (!c) continue;
    for (let j = 0; j < X[i].length; j++) {
      const d = X[i][j] - c[j];
      sum += d * d;
    }
  }
  return sum;
}

/** Exact mean Silhouette coefficient in [-1, 1]. */
export function silhouetteScore(
  X: readonly (readonly number[])[],
  labels: readonly number[]
): number {
  const n = X.length;
  const uniqueLabels = Array.from(new Set(labels));
  if (uniqueLabels.length < 2 || n <= uniqueLabels.length) return 0;

  let totalS = 0;
  for (let i = 0; i < n; i++) {
    const ownCluster = labels[i];
    let aSum = 0;
    let aCount = 0;
    const otherSums = new Map<number, { sum: number; count: number }>();

    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const dist = euclideanDistance(X[i], X[j]);
      if (labels[j] === ownCluster) {
        aSum += dist;
        aCount++;
      } else {
        const entry = otherSums.get(labels[j]) ?? { sum: 0, count: 0 };
        entry.sum += dist;
        entry.count++;
        otherSums.set(labels[j], entry);
      }
    }

    const a = aCount > 0 ? aSum / aCount : 0;
    let b = Infinity;
    for (const entry of otherSums.values()) {
      const meanDist = entry.sum / entry.count;
      if (meanDist < b) b = meanDist;
    }

    if (aCount === 0 || !Number.isFinite(b)) {
      totalS += 0;
    } else {
      totalS += (b - a) / Math.max(a, b, 1e-12);
    }
  }
  return totalS / n;
}

/**
 * Venna & Kaski (2006) Trustworthiness metric T(k) in [0, 1].
 * Measures how well local k-nearest neighbourhoods in the low-dimensional embedding
 * match true neighbourhoods in the original high-dimensional space.
 */
export function trustworthinessScore(
  XHigh: readonly (readonly number[])[],
  XLow: readonly (readonly number[])[],
  k = 8
): number {
  const n = XHigh.length;
  const kEff = Math.min(k, Math.max(1, Math.floor(n / 2) - 1));
  if (n <= 2 * kEff + 1) return 1;

  const dHigh = pairwiseEuclideanMatrix(XHigh);
  const dLow = pairwiseEuclideanMatrix(XLow);

  let penalty = 0;
  for (let i = 0; i < n; i++) {
    const highOrder = Array.from({ length: n }, (_, j) => j)
      .filter((j) => j !== i)
      .sort((a, b) => dHigh[i][a] - dHigh[i][b]);
    const rankHigh = new Map<number, number>();
    highOrder.forEach((idx, pos) => rankHigh.set(idx, pos + 1));

    const lowOrder = Array.from({ length: n }, (_, j) => j)
      .filter((j) => j !== i)
      .sort((a, b) => dLow[i][a] - dLow[i][b]);

    for (let pos = 0; pos < kEff; pos++) {
      const j = lowOrder[pos];
      const r = rankHigh.get(j) ?? kEff;
      if (r > kEff) {
        penalty += r - kEff;
      }
    }
  }

  const norm = n * kEff * (2 * n - 3 * kEff - 1);
  if (norm <= 0) return 1;
  return Math.max(0, Math.min(1, 1 - (2 / norm) * penalty));
}
