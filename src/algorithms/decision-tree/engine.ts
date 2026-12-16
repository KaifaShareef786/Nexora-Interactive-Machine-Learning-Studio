/**
 * From-scratch CART Decision Tree Classifier (Gini impurity & Shannon entropy).
 * Records recursive splits in build order so animations can replay tree growth
 * and decision-region partitioning step by step.
 * NEXORA — Interactive Machine Learning Studio | Kaifa Shareef (BSM-23-26) | MATH 461
 */

import { SeededRNG } from '../../lib/rng';

export type SplitCriterion = 'gini' | 'entropy';

export interface TreeNode {
  id: number;
  depth: number;
  sampleCount: number;
  classCounts: number[];
  predictedClass: number;
  impurity: number;
  isLeaf: boolean;
  featureIndex?: number;
  threshold?: number;
  gain?: number;
  left?: TreeNode;
  right?: TreeNode;
}

export interface TreeSplitEvent {
  step: number;
  nodeId: number;
  depth: number;
  featureIndex: number;
  threshold: number;
  impurityBefore: number;
  gain: number;
  sampleCount: number;
}

export interface DecisionTreeOptions {
  maxDepth?: number;
  minSamplesSplit?: number;
  criterion?: SplitCriterion;
  maxFeatures?: number;
  seed?: number;
}

export interface DecisionTreeModel {
  root: TreeNode;
  numClasses: number;
  numFeatures: number;
  criterion: SplitCriterion;
  splitEvents: TreeSplitEvent[];
  featureImportances: number[];
  maxDepthReached: number;
  leafCount: number;
}

export function computeImpurity(counts: readonly number[], total: number, criterion: SplitCriterion): number {
  if (total <= 0) return 0;
  if (criterion === 'gini') {
    let sumSq = 0;
    for (const c of counts) {
      const p = c / total;
      sumSq += p * p;
    }
    return 1 - sumSq;
  }
  let ent = 0;
  for (const c of counts) {
    if (c > 0) {
      const p = c / total;
      ent -= p * Math.log2(p);
    }
  }
  return ent;
}

export function fitDecisionTree(
  X: readonly (readonly number[])[],
  y: readonly number[],
  options: DecisionTreeOptions = {}
): DecisionTreeModel {
  const maxDepth = options.maxDepth ?? 4;
  const minSamplesSplit = options.minSamplesSplit ?? 2;
  const criterion: SplitCriterion = options.criterion ?? 'gini';
  const numFeatures = X[0]?.length ?? 1;
  const maxFeatures = options.maxFeatures ?? numFeatures;
  const rng = new SeededRNG(options.seed ?? 42);

  const numClasses = Math.max(2, ...y.map((v) => v + 1));
  let nextId = 0;
  const splitEvents: TreeSplitEvent[] = [];
  const rawImportances = Array<number>(numFeatures).fill(0);
  let maxDepthReached = 0;
  let leafCount = 0;

  const buildNode = (indices: number[], depth: number): TreeNode => {
    const id = nextId++;
    if (depth > maxDepthReached) maxDepthReached = depth;

    const counts = Array<number>(numClasses).fill(0);
    for (const idx of indices) counts[y[idx]]++;

    let predictedClass = 0;
    for (let c = 1; c < numClasses; c++) {
      if (counts[c] > counts[predictedClass]) predictedClass = c;
    }

    const impurity = computeImpurity(counts, indices.length, criterion);

    if (depth >= maxDepth || indices.length < minSamplesSplit || impurity <= 1e-10) {
      leafCount++;
      return {
        id,
        depth,
        sampleCount: indices.length,
        classCounts: counts,
        predictedClass,
        impurity,
        isLeaf: true,
      };
    }

    // Choose feature subset (all features for standard CART, subset for Random Forest)
    const featureCandidates =
      maxFeatures < numFeatures
        ? rng.sampleIndices(numFeatures, Math.max(1, maxFeatures))
        : Array.from({ length: numFeatures }, (_, f) => f);

    let bestGain = -1;
    let bestFeature = -1;
    let bestThreshold = 0;
    let bestLeft: number[] = [];
    let bestRight: number[] = [];

    for (const f of featureCandidates) {
      const sorted = [...indices].sort((a, b) => X[a][f] - X[b][f]);
      const leftCounts = Array<number>(numClasses).fill(0);
      const rightCounts = [...counts];

      for (let i = 0; i < sorted.length - 1; i++) {
        const idx = sorted[i];
        const nextIdx = sorted[i + 1];
        const cls = y[idx];
        leftCounts[cls]++;
        rightCounts[cls]--;

        if (X[idx][f] === X[nextIdx][f]) continue;

        const nL = i + 1;
        const nR = sorted.length - nL;
        const impL = computeImpurity(leftCounts, nL, criterion);
        const impR = computeImpurity(rightCounts, nR, criterion);
        const weightedImp = (nL * impL + nR * impR) / sorted.length;
        const gain = impurity - weightedImp;

        if (gain > bestGain + 1e-12) {
          bestGain = gain;
          bestFeature = f;
          bestThreshold = 0.5 * (X[idx][f] + X[nextIdx][f]);
          bestLeft = sorted.slice(0, nL);
          bestRight = sorted.slice(nL);
        }
      }
    }

    if (bestFeature === -1 || bestGain <= 1e-9 || bestLeft.length === 0 || bestRight.length === 0) {
      leafCount++;
      return {
        id,
        depth,
        sampleCount: indices.length,
        classCounts: counts,
        predictedClass,
        impurity,
        isLeaf: true,
      };
    }

    splitEvents.push({
      step: splitEvents.length + 1,
      nodeId: id,
      depth,
      featureIndex: bestFeature,
      threshold: bestThreshold,
      impurityBefore: impurity,
      gain: bestGain,
      sampleCount: indices.length,
    });
    rawImportances[bestFeature] += bestGain * indices.length;

    const left = buildNode(bestLeft, depth + 1);
    const right = buildNode(bestRight, depth + 1);

    return {
      id,
      depth,
      sampleCount: indices.length,
      classCounts: counts,
      predictedClass,
      impurity,
      isLeaf: false,
      featureIndex: bestFeature,
      threshold: bestThreshold,
      gain: bestGain,
      left,
      right,
    };
  };

  const allIdx = Array.from({ length: X.length }, (_, i) => i);
  const root = buildNode(allIdx, 0);

  const impSum = rawImportances.reduce((a, b) => a + b, 0);
  const featureImportances =
    impSum > 1e-12 ? rawImportances.map((v) => v / impSum) : rawImportances.map(() => 0);

  return {
    root,
    numClasses,
    numFeatures,
    criterion,
    splitEvents,
    featureImportances,
    maxDepthReached,
    leafCount,
  };
}

/** Predict a single point, optionally restricting splits to the first `maxSplitStep` splits for animation! */
export function predictTreePoint(
  node: TreeNode,
  x: readonly number[],
  allowedSplitNodeIds?: Set<number>
): number {
  let cur = node;
  while (!cur.isLeaf && cur.featureIndex !== undefined && cur.threshold !== undefined) {
    if (allowedSplitNodeIds && !allowedSplitNodeIds.has(cur.id)) {
      return cur.predictedClass;
    }
    if (x[cur.featureIndex] <= cur.threshold) {
      if (!cur.left) break;
      cur = cur.left;
    } else {
      if (!cur.right) break;
      cur = cur.right;
    }
  }
  return cur.predictedClass;
}

export function predictTreeBatch(
  model: DecisionTreeModel,
  X: readonly (readonly number[])[],
  maxSplits?: number
): number[] {
  const allowed =
    maxSplits !== undefined
      ? new Set(model.splitEvents.slice(0, maxSplits).map((e) => e.nodeId))
      : undefined;
  return X.map((pt) => predictTreePoint(model.root, pt, allowed));
}
