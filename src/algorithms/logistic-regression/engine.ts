/**
 * From-scratch Binary Logistic Regression engine.
 * Optimizes L2-regularized binary cross-entropy via gradient descent,
 * recording full convergence trace for animation and evaluation.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import { binaryClassificationMetrics, computeROC, type BinaryMetrics, type ROCResult } from '../../lib/metrics';

export function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export interface LogisticStep {
  iteration: number;
  weights: number[];
  bias: number;
  loss: number;
  accuracy: number;
}

export interface LogisticRegressionResult {
  weights: number[];
  bias: number;
  probabilities: number[];
  predictions: number[];
  loss: number;
  metrics: BinaryMetrics;
  roc: ROCResult;
  history: LogisticStep[];
}

export function predictLogisticProba(
  X: readonly (readonly number[])[],
  weights: readonly number[],
  bias: number
): number[] {
  return X.map((row) => {
    let z = bias;
    for (let j = 0; j < weights.length; j++) z += row[j] * weights[j];
    return sigmoid(z);
  });
}

export function fitLogisticRegression(
  X: readonly (readonly number[])[],
  y: readonly number[],
  options: {
    learningRate?: number;
    iterations?: number;
    l2Lambda?: number;
    threshold?: number;
    recordEvery?: number;
  } = {}
): LogisticRegressionResult {
  const lr = options.learningRate ?? 0.25;
  const iterations = options.iterations ?? 160;
  const l2 = options.l2Lambda ?? 0.01;
  const threshold = options.threshold ?? 0.5;
  const recordEvery = options.recordEvery ?? 4;

  const n = Math.max(1, X.length);
  const d = X[0]?.length ?? 1;
  const weights = Array<number>(d).fill(0);
  let bias = 0;
  const history: LogisticStep[] = [];

  const computeLoss = (w: readonly number[], b: number) => {
    let ce = 0;
    let correct = 0;
    for (let i = 0; i < n; i++) {
      let z = b;
      for (let j = 0; j < d; j++) z += X[i][j] * w[j];
      const p = Math.min(1 - 1e-12, Math.max(1e-12, sigmoid(z)));
      ce += -(y[i] * Math.log(p) + (1 - y[i]) * Math.log(1 - p));
      if ((p >= threshold ? 1 : 0) === y[i]) correct++;
    }
    const reg = 0.5 * l2 * w.reduce((acc, v) => acc + v * v, 0);
    return { loss: ce / n + reg, accuracy: correct / n };
  };

  for (let iter = 0; iter <= iterations; iter++) {
    if (iter % recordEvery === 0 || iter === iterations) {
      const snap = computeLoss(weights, bias);
      history.push({
        iteration: iter,
        weights: [...weights],
        bias,
        loss: snap.loss,
        accuracy: snap.accuracy,
      });
    }

    if (iter < iterations) {
      const gradW = Array<number>(d).fill(0);
      let gradB = 0;
      for (let i = 0; i < n; i++) {
        let z = bias;
        for (let j = 0; j < d; j++) z += X[i][j] * weights[j];
        const diff = sigmoid(z) - y[i];
        gradB += diff;
        for (let j = 0; j < d; j++) gradW[j] += diff * X[i][j];
      }
      bias -= (lr * gradB) / n;
      for (let j = 0; j < d; j++) {
        weights[j] -= lr * (gradW[j] / n + l2 * weights[j]);
      }
    }
  }

  const probabilities = predictLogisticProba(X, weights, bias);
  const predictions = probabilities.map((p) => (p >= threshold ? 1 : 0));
  const finalSnap = computeLoss(weights, bias);
  const metrics = binaryClassificationMetrics(y, predictions);
  const roc = computeROC(y, probabilities);

  return {
    weights,
    bias,
    probabilities,
    predictions,
    loss: finalSnap.loss,
    metrics,
    roc,
    history,
  };
}
