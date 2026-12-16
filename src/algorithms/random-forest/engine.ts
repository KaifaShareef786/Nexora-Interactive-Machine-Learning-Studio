/**
 * From-scratch Random Forest Classifier engine.
 * Implements bootstrap sampling (toggleable), random feature subsampling,
 * majority-vote aggregation, per-tree inspection, and Out-Of-Bag (OOB) accuracy/error.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import { SeededRNG } from '../../lib/rng';
import {
  fitDecisionTree,
  predictTreePoint,
  type DecisionTreeModel,
  type SplitCriterion,
} from '../decision-tree/engine';

export interface RandomForestOptions {
  nTrees?: number;
  maxDepth?: number;
  maxFeatures?: number;
  bootstrap?: boolean;
  criterion?: SplitCriterion;
  seed?: number;
}

export interface RandomForestModel {
  trees: DecisionTreeModel[];
  oobMask: boolean[][]; // oobMask[treeIdx][sampleIdx] = true if sample was out-of-bag
  oobError: number | null;
  oobErrorByTreeCount: number[];
  featureImportances: number[];
  numClasses: number;
  bootstrap: boolean;
}

export function fitRandomForest(
  X: readonly (readonly number[])[],
  y: readonly number[],
  options: RandomForestOptions = {}
): RandomForestModel {
  const nTrees = Math.max(1, options.nTrees ?? 15);
  const maxDepth = options.maxDepth ?? 4;
  const numFeatures = X[0]?.length ?? 1;
  const maxFeatures = Math.max(1, Math.min(numFeatures, options.maxFeatures ?? Math.max(1, Math.round(Math.sqrt(numFeatures)))));
  const bootstrap = options.bootstrap ?? true;
  const criterion: SplitCriterion = options.criterion ?? 'gini';
  const seed = options.seed ?? 42;
  const n = X.length;
  const numClasses = Math.max(2, ...y.map((v) => v + 1));

  const trees: DecisionTreeModel[] = [];
  const oobMask: boolean[][] = [];

  for (let t = 0; t < nTrees; t++) {
    const rng = new SeededRNG(seed + t * 997 + 13);
    const sampleIndices = bootstrap
      ? rng.bootstrapIndices(n)
      : Array.from({ length: n }, (_, i) => i);

    const inBag = new Set(sampleIndices);
    const mask = Array.from({ length: n }, (_, i) => !inBag.has(i));
    oobMask.push(mask);

    const XSub = sampleIndices.map((idx) => X[idx]);
    const ySub = sampleIndices.map((idx) => y[idx]);

    const tree = fitDecisionTree(XSub, ySub, {
      maxDepth,
      maxFeatures,
      criterion,
      minSamplesSplit: 2,
      seed: seed + t * 31 + 7,
    });
    trees.push(tree);
  }

  // Compute cumulative OOB error as trees are added (1..nTrees)
  const oobErrorByTreeCount: number[] = [];
  const oobVotes: number[][] = Array.from({ length: n }, () => Array<number>(numClasses).fill(0));
  const oobSeen = Array<number>(n).fill(0);

  for (let t = 0; t < nTrees; t++) {
    for (let i = 0; i < n; i++) {
      if (bootstrap && oobMask[t][i]) {
        const pred = predictTreePoint(trees[t].root, X[i]);
        oobVotes[i][pred]++;
        oobSeen[i]++;
      }
    }
    if (bootstrap) {
      let evaluated = 0;
      let errors = 0;
      for (let i = 0; i < n; i++) {
        if (oobSeen[i] > 0) {
          evaluated++;
          let bestC = 0;
          for (let c = 1; c < numClasses; c++) {
            if (oobVotes[i][c] > oobVotes[i][bestC]) bestC = c;
          }
          if (bestC !== y[i]) errors++;
        }
      }
      oobErrorByTreeCount.push(evaluated > 0 ? errors / evaluated : 0);
    } else {
      oobErrorByTreeCount.push(0);
    }
  }

  const featureImportances = Array<number>(numFeatures).fill(0);
  for (const tree of trees) {
    for (let f = 0; f < numFeatures; f++) {
      featureImportances[f] += tree.featureImportances[f] / nTrees;
    }
  }

  return {
    trees,
    oobMask,
    oobError: bootstrap ? oobErrorByTreeCount[oobErrorByTreeCount.length - 1] ?? null : null,
    oobErrorByTreeCount,
    featureImportances,
    numClasses,
    bootstrap,
  };
}

export function predictRandomForestPoint(
  model: RandomForestModel,
  x: readonly number[],
  treeLimit?: number
): { predictedClass: number; voteFractions: number[] } {
  const count = treeLimit ? Math.min(treeLimit, model.trees.length) : model.trees.length;
  const votes = Array<number>(model.numClasses).fill(0);
  for (let t = 0; t < count; t++) {
    const p = predictTreePoint(model.trees[t].root, x);
    votes[p]++;
  }
  let bestC = 0;
  for (let c = 1; c < model.numClasses; c++) {
    if (votes[c] > votes[bestC]) bestC = c;
  }
  return {
    predictedClass: bestC,
    voteFractions: votes.map((v) => v / Math.max(1, count)),
  };
}

export function predictRandomForestBatch(
  model: RandomForestModel,
  X: readonly (readonly number[])[],
  treeLimit?: number
): number[] {
  return X.map((pt) => predictRandomForestPoint(model, pt, treeLimit).predictedClass);
}
