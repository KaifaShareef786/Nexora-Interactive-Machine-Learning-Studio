/**
 * From-scratch k-Nearest Neighbours (kNN) classifier engine.
 * Supports Euclidean, Manhattan, Chebyshev, and Minkowski-p distances,
 * unweighted or distance-weighted voting, decision-region grids, and 3D vote surfaces.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import { computeDistance, type DistanceMetric } from '../../lib/linalg';

export interface KNNNeighbour {
  index: number;
  point: number[];
  label: number;
  distance: number;
  weight: number;
}

export interface KNNPrediction {
  predictedClass: number;
  neighbours: KNNNeighbour[];
  allSorted: KNNNeighbour[];
  radius: number;
  votes: Record<number, number>;
  confidence: number;
}

export function predictKNNPoint(
  XTrain: readonly (readonly number[])[],
  yTrain: readonly number[],
  query: readonly number[],
  k: number,
  metric: DistanceMetric = 'euclidean',
  p = 2,
  weighted = false
): KNNPrediction {
  const kSafe = Math.max(1, Math.min(k, XTrain.length));
  const allSorted: KNNNeighbour[] = XTrain.map((pt, index) => {
    const d = computeDistance(pt, query, metric, p);
    return {
      index,
      point: [...pt],
      label: yTrain[index],
      distance: d,
      weight: weighted ? 1 / (d + 1e-6) : 1,
    };
  }).sort((a, b) => a.distance - b.distance);

  const neighbours = allSorted.slice(0, kSafe);
  const radius = neighbours[neighbours.length - 1]?.distance ?? 0;

  const votes: Record<number, number> = {};
  let totalWeight = 0;
  for (const nb of neighbours) {
    votes[nb.label] = (votes[nb.label] ?? 0) + nb.weight;
    totalWeight += nb.weight;
  }

  let predictedClass = neighbours[0]?.label ?? 0;
  let bestScore = -Infinity;
  for (const [clsStr, score] of Object.entries(votes)) {
    const cls = Number(clsStr);
    if (score > bestScore || (score === bestScore && cls < predictedClass)) {
      bestScore = score;
      predictedClass = cls;
    }
  }

  const confidence = totalWeight > 0 ? bestScore / totalWeight : 0;

  return {
    predictedClass,
    neighbours,
    allSorted,
    radius,
    votes,
    confidence,
  };
}

export function predictKNNBatch(
  XTrain: readonly (readonly number[])[],
  yTrain: readonly number[],
  XTest: readonly (readonly number[])[],
  k: number,
  metric: DistanceMetric = 'euclidean',
  p = 2,
  weighted = false
): number[] {
  return XTest.map((q) => predictKNNPoint(XTrain, yTrain, q, k, metric, p, weighted).predictedClass);
}

export interface KNNGrid {
  xs: number[];
  ys: number[];
  zClass: number[][];
  zProbClass1: number[][];
}

export function computeKNNDecisionGrid(
  XTrain: readonly (readonly number[])[],
  yTrain: readonly number[],
  k: number,
  metric: DistanceMetric,
  p: number,
  resolution = 34
): KNNGrid {
  const xsRaw = XTrain.map((pt) => pt[0]);
  const ysRaw = XTrain.map((pt) => pt[1]);
  const minX = Math.min(...xsRaw) - 0.8;
  const maxX = Math.max(...xsRaw) + 0.8;
  const minY = Math.min(...ysRaw) - 0.8;
  const maxY = Math.max(...ysRaw) + 0.8;

  const xs = Array.from({ length: resolution }, (_, i) => minX + ((maxX - minX) * i) / (resolution - 1));
  const ys = Array.from({ length: resolution }, (_, i) => minY + ((maxY - minY) * i) / (resolution - 1));

  const zClass: number[][] = [];
  const zProbClass1: number[][] = [];

  for (let r = 0; r < resolution; r++) {
    const rowC: number[] = [];
    const rowP: number[] = [];
    for (let c = 0; c < resolution; c++) {
      const pred = predictKNNPoint(XTrain, yTrain, [xs[c], ys[r]], k, metric, p);
      rowC.push(pred.predictedClass);
      const total = Object.values(pred.votes).reduce((a, b) => a + b, 0);
      rowP.push(total > 0 ? (pred.votes[1] ?? 0) / total : 0);
    }
    zClass.push(rowC);
    zProbClass1.push(rowP);
  }

  return { xs, ys, zClass, zProbClass1 };
}
