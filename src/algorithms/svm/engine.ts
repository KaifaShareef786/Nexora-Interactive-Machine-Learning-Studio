/**
 * From-scratch Soft-Margin Kernel SVM using Platt's Simplified SMO algorithm.
 * Supports Linear, Polynomial, and RBF kernels, exposes support vectors,
 * verifies KKT conditions, and records optimization steps for animation.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import { dot, norm2 } from '../../lib/linalg';
import { SeededRNG } from '../../lib/rng';

export type SVMKernel = 'linear' | 'poly' | 'rbf';

export interface SVMOptions {
  C?: number;
  kernel?: SVMKernel;
  gamma?: number;
  degree?: number;
  maxPasses?: number;
  tol?: number;
  seed?: number;
}

export interface SVMStep {
  step: number;
  alphas: number[];
  bias: number;
  supportCount: number;
  kktSatisfiedRatio: number;
  dualObjective: number;
}

export interface SVMModel {
  X: number[][];
  ySigned: number[]; // -1 or +1
  alphas: number[];
  bias: number;
  C: number;
  kernel: SVMKernel;
  gamma: number;
  degree: number;
  supportIndices: number[];
  linearWeights: number[] | null;
  marginWidth: number | null;
  kktViolations: number;
  kktSatisfiedRatio: number;
  steps: SVMStep[];
}

export function kernelValue(
  a: readonly number[],
  b: readonly number[],
  kernel: SVMKernel,
  gamma: number,
  degree: number
): number {
  if (kernel === 'linear') return dot(a, b);
  if (kernel === 'poly') return Math.pow(gamma * dot(a, b) + 1, degree);
  // RBF
  let d2 = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = a[i] - b[i];
    d2 += diff * diff;
  }
  return Math.exp(-gamma * d2);
}

export function decisionFunctionSVM(model: SVMModel, x: readonly number[]): number {
  let sum = model.bias;
  for (const i of model.supportIndices) {
    sum +=
      model.alphas[i] *
      model.ySigned[i] *
      kernelValue(model.X[i], x, model.kernel, model.gamma, model.degree);
  }
  return sum;
}

export function predictSVMBatch(model: SVMModel, XTest: readonly (readonly number[])[]): number[] {
  return XTest.map((pt) => (decisionFunctionSVM(model, pt) >= 0 ? 1 : 0));
}

function evaluateKKT(
  K: readonly (readonly number[])[],
  y: readonly number[],
  alphas: readonly number[],
  b: number,
  C: number,
  tol = 0.05
): { violations: number; ratio: number; dualObj: number } {
  const n = y.length;
  let violations = 0;
  let sumAlpha = 0;
  let quad = 0;

  for (let i = 0; i < n; i++) {
    sumAlpha += alphas[i];
    let f = b;
    for (let j = 0; j < n; j++) {
      if (alphas[j] > 1e-8) {
        f += alphas[j] * y[j] * K[j][i];
        if (alphas[i] > 1e-8) {
          quad += alphas[i] * alphas[j] * y[i] * y[j] * K[i][j];
        }
      }
    }
    const yf = y[i] * f;
    const eps = 1e-4;
    if (alphas[i] <= eps && yf < 1 - tol) violations++;
    else if (alphas[i] >= C - eps && yf > 1 + tol) violations++;
    else if (alphas[i] > eps && alphas[i] < C - eps && Math.abs(yf - 1) > tol) violations++;
  }

  return {
    violations,
    ratio: (n - violations) / Math.max(1, n),
    dualObj: sumAlpha - 0.5 * quad,
  };
}

export function fitSVM(
  XInput: readonly (readonly number[])[],
  yBinary: readonly number[],
  options: SVMOptions = {}
): SVMModel {
  const C = options.C ?? 1.5;
  const kernel: SVMKernel = options.kernel ?? 'rbf';
  const gamma = options.gamma ?? 0.7;
  const degree = options.degree ?? 3;
  const maxPasses = options.maxPasses ?? 18;
  const tol = options.tol ?? 1e-3;
  const rng = new SeededRNG(options.seed ?? 42);

  const X = XInput.map((row) => [...row]);
  const n = X.length;
  const ySigned = yBinary.map((v) => (v === 1 ? 1 : -1));

  // Precompute Gram matrix K
  const K: number[][] = Array.from({ length: n }, () => Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      const kval = kernelValue(X[i], X[j], kernel, gamma, degree);
      K[i][j] = kval;
      K[j][i] = kval;
    }
  }

  const alphas = Array<number>(n).fill(0);
  let b = 0;
  const steps: SVMStep[] = [];

  const evalF = (idx: number) => {
    let s = b;
    for (let j = 0; j < n; j++) {
      if (alphas[j] > 1e-9) s += alphas[j] * ySigned[j] * K[j][idx];
    }
    return s;
  };

  let passes = 0;
  let outerIter = 0;
  const maxOuter = 60;

  // Record initial state
  steps.push({
    step: 0,
    alphas: [...alphas],
    bias: b,
    supportCount: 0,
    kktSatisfiedRatio: 0,
    dualObjective: 0,
  });

  while (passes < maxPasses && outerIter < maxOuter) {
    let numChanged = 0;
    outerIter++;

    for (let i = 0; i < n; i++) {
      const Ei = evalF(i) - ySigned[i];
      if (
        (ySigned[i] * Ei < -tol && alphas[i] < C) ||
        (ySigned[i] * Ei > tol && alphas[i] > 0)
      ) {
        // Select j != i
        let j = rng.randint(0, Math.max(1, n - 1));
        if (j >= i) j++;
        if (j >= n) j = 0;

        const Ej = evalF(j) - ySigned[j];
        const alphaIOld = alphas[i];
        const alphaJOld = alphas[j];

        let L: number;
        let H: number;
        if (ySigned[i] !== ySigned[j]) {
          L = Math.max(0, alphaJOld - alphaIOld);
          H = Math.min(C, C + alphaJOld - alphaIOld);
        } else {
          L = Math.max(0, alphaIOld + alphaJOld - C);
          H = Math.min(C, alphaIOld + alphaJOld);
        }
        if (Math.abs(H - L) < 1e-9) continue;

        const eta = 2 * K[i][j] - K[i][i] - K[j][j];
        if (eta >= 0) continue;

        let alphaJNew = alphaJOld - (ySigned[j] * (Ei - Ej)) / eta;
        alphaJNew = Math.max(L, Math.min(H, alphaJNew));
        if (Math.abs(alphaJNew - alphaJOld) < 1e-5) continue;

        const alphaINew = alphaIOld + ySigned[i] * ySigned[j] * (alphaJOld - alphaJNew);

        const b1 =
          b -
          Ei -
          ySigned[i] * (alphaINew - alphaIOld) * K[i][i] -
          ySigned[j] * (alphaJNew - alphaJOld) * K[i][j];
        const b2 =
          b -
          Ej -
          ySigned[i] * (alphaINew - alphaIOld) * K[i][j] -
          ySigned[j] * (alphaJNew - alphaJOld) * K[j][j];

        if (alphaINew > 0 && alphaINew < C) b = b1;
        else if (alphaJNew > 0 && alphaJNew < C) b = b2;
        else b = 0.5 * (b1 + b2);

        alphas[i] = alphaINew;
        alphas[j] = alphaJNew;
        numChanged++;
      }
    }

    if (outerIter % 2 === 0 || numChanged === 0) {
      const kkt = evaluateKKT(K, ySigned, alphas, b, C);
      steps.push({
        step: steps.length,
        alphas: [...alphas],
        bias: b,
        supportCount: alphas.filter((a) => a > 1e-4).length,
        kktSatisfiedRatio: kkt.ratio,
        dualObjective: kkt.dualObj,
      });
    }

    if (numChanged === 0) passes++;
    else passes = 0;
  }

  const supportIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    if (alphas[i] > 1e-4) supportIndices.push(i);
  }

  let linearWeights: number[] | null = null;
  let marginWidth: number | null = null;
  if (kernel === 'linear' && n > 0) {
    const d = X[0].length;
    linearWeights = Array<number>(d).fill(0);
    for (const i of supportIndices) {
      for (let j = 0; j < d; j++) {
        linearWeights[j] += alphas[i] * ySigned[i] * X[i][j];
      }
    }
    const wNorm = norm2(linearWeights);
    marginWidth = wNorm > 1e-8 ? 2 / wNorm : null;
  }

  const finalKKT = evaluateKKT(K, ySigned, alphas, b, C);

  return {
    X,
    ySigned,
    alphas,
    bias: b,
    C,
    kernel,
    gamma,
    degree,
    supportIndices,
    linearWeights,
    marginWidth,
    kktViolations: finalKKT.violations,
    kktSatisfiedRatio: finalKKT.ratio,
    steps,
  };
}
