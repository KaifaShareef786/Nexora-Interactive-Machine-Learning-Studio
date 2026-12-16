/**
 * From-Scratch Multi-Layer Perceptron (Neural Network) with Forward Propagation,
 * Analytic Backpropagation, L2 Weight Decay, and Layer Activation Inspection.
 *
 * Architecture: Input (d) -> Hidden Layer 1 (h1) -> [Optional Hidden Layer 2 (h2)] -> Output Sigmoid (1)
 * Supports ReLU and Tanh hidden activations and deterministic seeded initialization.
 */

import { SeededRNG } from '../../lib/rng';

export type HiddenActivation = 'tanh' | 'relu';

export interface MLPOptions {
  hiddenUnits?: number[]; // e.g. [8] or [8, 6]
  activation?: HiddenActivation;
  learningRate?: number;
  epochs?: number;
  l2?: number;
  seed?: number;
}

export interface MLPEpochLog {
  epoch: number;
  loss: number;
  accuracy: number;
}

export interface MLPModel {
  layerSizes: number[];
  activation: HiddenActivation;
  weights: number[][][]; // weights[l][outIdx][inIdx]
  biases: number[][]; // biases[l][outIdx]
  history: MLPEpochLog[];
  finalAccuracy: number;
  finalLoss: number;
}

function sigmoid(z: number): number {
  const c = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-c));
}

function activate(z: number, act: HiddenActivation): number {
  if (act === 'relu') return z > 0 ? z : 0.01 * z; // Leaky ReLU avoids dead neurons
  return Math.tanh(z);
}

function activateDeriv(z: number, a: number, act: HiddenActivation): number {
  if (act === 'relu') return z > 0 ? 1 : 0.01;
  return 1 - a * a;
}

export function forwardMLPWithActivations(
  model: Pick<MLPModel, 'weights' | 'biases' | 'activation'>,
  x: number[]
): { activations: number[][]; preActivations: number[][]; probability: number } {
  const activations: number[][] = [x.slice()];
  const preActivations: number[][] = [];

  let current = x.slice();
  const numWeightLayers = model.weights.length;

  for (let l = 0; l < numWeightLayers; l++) {
    const W = model.weights[l];
    const b = model.biases[l];
    const isOutput = l === numWeightLayers - 1;
    const zVec: number[] = new Array<number>(W.length);
    const aVec: number[] = new Array<number>(W.length);

    for (let j = 0; j < W.length; j++) {
      let sum = b[j];
      const row = W[j];
      for (let i = 0; i < current.length; i++) {
        sum += row[i] * current[i];
      }
      zVec[j] = sum;
      aVec[j] = isOutput ? sigmoid(sum) : activate(sum, model.activation);
    }
    preActivations.push(zVec);
    activations.push(aVec);
    current = aVec;
  }

  return {
    activations,
    preActivations,
    probability: current[0] ?? 0.5,
  };
}

export function fitMLP(X: number[][], y: number[], options: MLPOptions = {}): MLPModel {
  const n = X.length;
  const inputDim = X[0]?.length ?? 2;
  const hiddenUnits = (options.hiddenUnits && options.hiddenUnits.length > 0 ? options.hiddenUnits : [8, 6]).map((u) =>
    Math.max(2, Math.min(16, Math.round(u)))
  );
  const activation: HiddenActivation = options.activation ?? 'tanh';
  const lr = Math.max(0.005, Math.min(1.5, options.learningRate ?? 0.18));
  const epochs = Math.max(10, Math.min(350, Math.round(options.epochs ?? 140)));
  const l2 = Math.max(0, options.l2 ?? 0.001);
  const rng = new SeededRNG(options.seed ?? 461);

  const layerSizes = [inputDim, ...hiddenUnits, 1];
  const weights: number[][][] = [];
  const biases: number[][] = [];

  // Xavier / He-scaled deterministic weight initialization
  for (let l = 0; l < layerSizes.length - 1; l++) {
    const fanIn = layerSizes[l];
    const fanOut = layerSizes[l + 1];
    const scale = Math.sqrt((activation === 'relu' ? 2 : 1) / Math.max(1, fanIn));
    const W: number[][] = [];
    const b: number[] = [];
    for (let j = 0; j < fanOut; j++) {
      const row: number[] = [];
      for (let i = 0; i < fanIn; i++) {
        row.push(rng.normal(0, scale));
      }
      W.push(row);
      b.push(0);
    }
    weights.push(W);
    biases.push(b);
  }

  const history: MLPEpochLog[] = [];
  const L = weights.length;

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const gradW: number[][][] = weights.map((W) => W.map((row) => new Array<number>(row.length).fill(0)));
    const gradB: number[][] = biases.map((b) => new Array<number>(b.length).fill(0));

    let lossSum = 0;
    let correct = 0;

    for (let s = 0; s < n; s++) {
      const { activations, preActivations, probability } = forwardMLPWithActivations(
        { weights, biases, activation },
        X[s]
      );
      const p = Math.min(1 - 1e-12, Math.max(1e-12, probability));
      lossSum += -(y[s] * Math.log(p) + (1 - y[s]) * Math.log(1 - p));
      if ((p >= 0.5 ? 1 : 0) === y[s]) correct++;

      // Output layer delta for binary cross-entropy + sigmoid: dL/dz = p - y
      let delta: number[] = [probability - y[s]];

      for (let l = L - 1; l >= 0; l--) {
        const prevAct = activations[l];
        for (let j = 0; j < weights[l].length; j++) {
          gradB[l][j] += delta[j];
          for (let i = 0; i < prevAct.length; i++) {
            gradW[l][j][i] += delta[j] * prevAct[i];
          }
        }

        if (l > 0) {
          const prevSize = weights[l - 1].length;
          const nextDelta = new Array<number>(prevSize).fill(0);
          for (let i = 0; i < prevSize; i++) {
            let sum = 0;
            for (let j = 0; j < weights[l].length; j++) {
              sum += weights[l][j][i] * delta[j];
            }
            nextDelta[i] = sum * activateDeriv(preActivations[l - 1][i], activations[l][i], activation);
          }
          delta = nextDelta;
        }
      }
    }

    // Batch gradient descent update with L2 weight decay
    const invN = 1 / Math.max(1, n);
    for (let l = 0; l < L; l++) {
      for (let j = 0; j < weights[l].length; j++) {
        biases[l][j] -= lr * (gradB[l][j] * invN);
        for (let i = 0; i < weights[l][j].length; i++) {
          const g = gradW[l][j][i] * invN + l2 * weights[l][j][i];
          weights[l][j][i] -= lr * g;
        }
      }
    }

    history.push({
      epoch,
      loss: lossSum * invN,
      accuracy: correct * invN,
    });
  }

  const last = history[history.length - 1] ?? { loss: 0, accuracy: 0 };
  return {
    layerSizes,
    activation,
    weights,
    biases,
    history,
    finalAccuracy: last.accuracy,
    finalLoss: last.loss,
  };
}

export function predictMLPProba(model: MLPModel, x: number[]): number {
  return forwardMLPWithActivations(model, x).probability;
}

export function predictMLPBatch(model: MLPModel, X: number[][], threshold = 0.5): number[] {
  return X.map((row) => (predictMLPProba(model, row) >= threshold ? 1 : 0));
}
