/**
 * From-scratch Linear & Polynomial Regression engine:
 * Normal Equation (closed-form OLS / Ridge) + Batch & Stochastic Gradient Descent
 * with full loss-surface trajectory recording.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import { matMul, matVecMul, solveLinearSystem, transpose } from '../../lib/linalg';
import { maeScore, mseScore, r2Score, rmseScore } from '../../lib/metrics';
import { SeededRNG } from '../../lib/rng';

export interface LinearRegressionResult {
  weights: number[]; // [bias, w1, w2, ...]
  predictions: number[];
  residuals: number[];
  mse: number;
  rmse: number;
  mae: number;
  r2: number;
}

/** Build design matrix with intercept column 1 and optional polynomial powers for 1D X. */
export function buildDesignMatrix(X: readonly (readonly number[])[], degree = 1): number[][] {
  if (X.length === 0) return [];
  const d = X[0].length;
  if (d === 1 && degree > 1) {
    return X.map(([x]) => {
      const row = [1];
      for (let p = 1; p <= degree; p++) row.push(Math.pow(x, p));
      return row;
    });
  }
  return X.map((row) => [1, ...row]);
}

/** Exact closed-form normal equation: (X^T X + lambda I) w = X^T y (bias unpenalized). */
export function fitLinearNormalEquation(
  X: readonly (readonly number[])[],
  y: readonly number[],
  degree = 1,
  ridgeLambda = 0
): LinearRegressionResult {
  const Phi = buildDesignMatrix(X, degree);
  const PhiT = transpose(Phi);
  const XtX = matMul(PhiT, Phi);
  for (let i = 1; i < XtX.length; i++) {
    XtX[i][i] += ridgeLambda + 1e-10;
  }
  const Xty = matVecMul(PhiT, y);
  const weights = solveLinearSystem(XtX, Xty);

  const predictions = Phi.map((row) => row.reduce((acc, v, j) => acc + v * weights[j], 0));
  const residuals = y.map((yi, i) => yi - predictions[i]);

  return {
    weights,
    predictions,
    residuals,
    mse: mseScore(y, predictions),
    rmse: rmseScore(y, predictions),
    mae: maeScore(y, predictions),
    r2: r2Score(y, predictions),
  };
}

export function predictLinear(
  X: readonly (readonly number[])[],
  weights: readonly number[],
  degree = 1
): number[] {
  const Phi = buildDesignMatrix(X, degree);
  return Phi.map((row) => row.reduce((acc, v, j) => acc + v * (weights[j] ?? 0), 0));
}

export interface GDStep {
  iteration: number;
  b: number;
  w: number;
  mse: number;
  gradB: number;
  gradW: number;
}

export interface LinearGDResult {
  weights: [number, number];
  history: GDStep[];
  predictions: number[];
  mse: number;
  r2: number;
  diverged: boolean;
}

/** Batch or Stochastic Gradient Descent for 1D linear regression y = w*x + b. */
export function fitLinearGradientDescent1D(
  xs: readonly number[],
  y: readonly number[],
  options: {
    learningRate?: number;
    iterations?: number;
    mode?: 'batch' | 'sgd';
    initB?: number;
    initW?: number;
    seed?: number;
  } = {}
): LinearGDResult {
  const lr = options.learningRate ?? 0.08;
  const iterations = options.iterations ?? 40;
  const mode = options.mode ?? 'batch';
  let b = options.initB ?? -2.5;
  let w = options.initW ?? -1.5;
  const n = Math.max(1, xs.length);
  const rng = new SeededRNG(options.seed ?? 42);

  const evalMSE = (cb: number, cw: number) => {
    let s = 0;
    for (let i = 0; i < n; i++) {
      const err = cb + cw * xs[i] - y[i];
      s += err * err;
    }
    return s / n;
  };

  const history: GDStep[] = [];
  let diverged = false;

  for (let iter = 0; iter <= iterations; iter++) {
    let gradB = 0;
    let gradW = 0;

    if (mode === 'batch') {
      for (let i = 0; i < n; i++) {
        const err = b + w * xs[i] - y[i];
        gradB += (2 / n) * err;
        gradW += (2 / n) * err * xs[i];
      }
    } else {
      // One mini-epoch of SGD (single random sample gradient recorded)
      const idx = rng.randint(0, n);
      const err = b + w * xs[idx] - y[idx];
      gradB = 2 * err;
      gradW = 2 * err * xs[idx];
    }

    const curMse = evalMSE(b, w);
    history.push({ iteration: iter, b, w, mse: curMse, gradB, gradW });

    if (!Number.isFinite(curMse) || curMse > 1e8) {
      diverged = true;
      break;
    }

    if (iter < iterations) {
      b -= lr * gradB;
      w -= lr * gradW;
    }
  }

  const predictions = xs.map((x) => b + w * x);
  return {
    weights: [b, w],
    history,
    predictions,
    mse: mseScore(y, predictions),
    r2: r2Score(y, predictions),
    diverged,
  };
}
