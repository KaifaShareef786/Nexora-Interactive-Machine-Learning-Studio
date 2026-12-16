/**
 * From-Scratch Gradient Boosted Decision Trees (XGBoost-style Newton Boosting)
 * for Binary Classification (Log-Loss with L2 Leaf Regularization λ & Split Penalty γ).
 *
 * Mathematical Formulation (Chen & Guestrin, 2016):
 *   g_i = p_i - y_i                         (first-order gradient of binary log-loss)
 *   h_i = p_i (1 - p_i)                     (second-order Hessian)
 *   w_j* = - (sum_{i in I_j} g_i) / (sum_{i in I_j} h_i + lambda)
 *   Gain = 0.5 * [ G_L^2 / (H_L + lambda) + G_R^2 / (H_R + lambda) - (G_L + G_R)^2 / (H_L + H_R + lambda) ] - gamma
 */

export interface BoostTreeNode {
  isLeaf: boolean;
  leafWeight: number;
  featureIndex?: number;
  threshold?: number;
  gain?: number;
  left?: BoostTreeNode;
  right?: BoostTreeNode;
}

export interface XGBoostOptions {
  nEstimators?: number;
  learningRate?: number; // shrinkage eta
  maxDepth?: number;
  lambda?: number; // L2 regularization on leaf weights
  gamma?: number; // minimum loss reduction required for a split
  minChildHessian?: number;
}

export interface XGBoostRoundLog {
  round: number;
  logLoss: number;
  accuracy: number;
}

export interface XGBoostModel {
  baseMargin: number;
  learningRate: number;
  lambda: number;
  gamma: number;
  trees: BoostTreeNode[];
  featureImportances: number[];
  history: XGBoostRoundLog[];
  finalAccuracy: number;
  finalLogLoss: number;
}

function sigmoid(z: number): number {
  const c = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-c));
}

function buildNewtonTree(
  X: number[][],
  indices: number[],
  g: number[],
  h: number[],
  depth: number,
  maxDepth: number,
  lambda: number,
  gamma: number,
  minChildHessian: number,
  featureGains: number[]
): BoostTreeNode {
  let G = 0;
  let H = 0;
  for (const idx of indices) {
    G += g[idx];
    H += h[idx];
  }
  const leafWeight = -G / (H + lambda);

  if (depth >= maxDepth || indices.length < 4 || H < minChildHessian * 2) {
    return { isLeaf: true, leafWeight };
  }

  const nFeatures = X[0]?.length ?? 0;
  const parentScore = (G * G) / (H + lambda);
  let bestGain = 0;
  let bestFeat = -1;
  let bestThresh = 0;
  let bestLeft: number[] = [];
  let bestRight: number[] = [];

  for (let f = 0; f < nFeatures; f++) {
    const sorted = [...indices].sort((a, b) => X[a][f] - X[b][f]);
    let GL = 0;
    let HL = 0;

    for (let i = 0; i < sorted.length - 1; i++) {
      const idx = sorted[i];
      GL += g[idx];
      HL += h[idx];
      const nextIdx = sorted[i + 1];
      if (Math.abs(X[idx][f] - X[nextIdx][f]) < 1e-10) continue;

      const GR = G - GL;
      const HR = H - HL;
      if (HL < minChildHessian || HR < minChildHessian) continue;

      const gain =
        0.5 * ((GL * GL) / (HL + lambda) + (GR * GR) / (HR + lambda) - parentScore) - gamma;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = f;
        bestThresh = 0.5 * (X[idx][f] + X[nextIdx][f]);
        bestLeft = sorted.slice(0, i + 1);
        bestRight = sorted.slice(i + 1);
      }
    }
  }

  if (bestFeat === -1 || bestGain <= 1e-9 || bestLeft.length === 0 || bestRight.length === 0) {
    return { isLeaf: true, leafWeight };
  }

  featureGains[bestFeat] += bestGain;
  return {
    isLeaf: false,
    leafWeight,
    featureIndex: bestFeat,
    threshold: bestThresh,
    gain: bestGain,
    left: buildNewtonTree(X, bestLeft, g, h, depth + 1, maxDepth, lambda, gamma, minChildHessian, featureGains),
    right: buildNewtonTree(X, bestRight, g, h, depth + 1, maxDepth, lambda, gamma, minChildHessian, featureGains),
  };
}

function predictSingleTree(node: BoostTreeNode, x: number[]): number {
  let curr = node;
  while (!curr.isLeaf && curr.featureIndex !== undefined && curr.threshold !== undefined) {
    curr = x[curr.featureIndex] <= curr.threshold ? curr.left! : curr.right!;
  }
  return curr.leafWeight;
}

export function fitXGBoost(X: number[][], y: number[], options: XGBoostOptions = {}): XGBoostModel {
  const n = X.length;
  const nFeatures = X[0]?.length ?? 0;
  const nEstimators = Math.max(1, Math.min(80, Math.round(options.nEstimators ?? 24)));
  const learningRate = Math.max(0.01, Math.min(1.0, options.learningRate ?? 0.25));
  const maxDepth = Math.max(1, Math.min(6, Math.round(options.maxDepth ?? 3)));
  const lambda = Math.max(0.01, options.lambda ?? 1.0);
  const gamma = Math.max(0, options.gamma ?? 0.05);
  const minChildHessian = Math.max(0.05, options.minChildHessian ?? 0.25);

  const posCount = y.reduce((s, v) => s + (v === 1 ? 1 : 0), 0);
  const baseProb = Math.min(0.99, Math.max(0.01, posCount / Math.max(1, n)));
  const baseMargin = Math.log(baseProb / (1 - baseProb));

  const margins = new Array<number>(n).fill(baseMargin);
  const allIndices = Array.from({ length: n }, (_, i) => i);
  const trees: BoostTreeNode[] = [];
  const featureGains = new Array<number>(nFeatures).fill(0);
  const history: XGBoostRoundLog[] = [];

  for (let round = 1; round <= nEstimators; round++) {
    const g = new Array<number>(n);
    const h = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const p = sigmoid(margins[i]);
      g[i] = p - y[i];
      h[i] = Math.max(1e-4, p * (1 - p));
    }

    const tree = buildNewtonTree(
      X,
      allIndices,
      g,
      h,
      0,
      maxDepth,
      lambda,
      gamma,
      minChildHessian,
      featureGains
    );
    trees.push(tree);

    let lossSum = 0;
    let correct = 0;
    for (let i = 0; i < n; i++) {
      margins[i] += learningRate * predictSingleTree(tree, X[i]);
      const p = Math.min(1 - 1e-12, Math.max(1e-12, sigmoid(margins[i])));
      lossSum += -(y[i] * Math.log(p) + (1 - y[i]) * Math.log(1 - p));
      if ((p >= 0.5 ? 1 : 0) === y[i]) correct++;
    }

    history.push({
      round,
      logLoss: lossSum / Math.max(1, n),
      accuracy: correct / Math.max(1, n),
    });
  }

  const totalGain = featureGains.reduce((a, b) => a + b, 0);
  const featureImportances =
    totalGain > 0
      ? featureGains.map((v) => v / totalGain)
      : featureGains.map(() => (nFeatures > 0 ? 1 / nFeatures : 0));

  const last = history[history.length - 1] ?? { accuracy: 0, logLoss: 0 };
  return {
    baseMargin,
    learningRate,
    lambda,
    gamma,
    trees,
    featureImportances,
    history,
    finalAccuracy: last.accuracy,
    finalLogLoss: last.logLoss,
  };
}

export function predictXGBoostProba(model: XGBoostModel, x: number[]): number {
  let margin = model.baseMargin;
  for (const tree of model.trees) {
    margin += model.learningRate * predictSingleTree(tree, x);
  }
  return sigmoid(margin);
}

export function predictXGBoostBatch(model: XGBoostModel, X: number[][], threshold = 0.5): number[] {
  return X.map((row) => (predictXGBoostProba(model, row) >= threshold ? 1 : 0));
}
