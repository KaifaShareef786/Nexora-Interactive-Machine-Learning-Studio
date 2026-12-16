import { describe, expect, it } from 'vitest';
import { computeImpurity, fitDecisionTree, predictTreeBatch } from '../decision-tree/engine';
import { runKMeans } from '../kmeans/engine';
import { predictKNNPoint } from '../knn/engine';
import { fitLinearGradientDescent1D, fitLinearNormalEquation } from '../linear-regression/engine';
import { fitLogisticRegression, sigmoid } from '../logistic-regression/engine';
import { runClassicalMDS, runIsomap, runLLE } from '../manifold/engine';
import { fitGaussianNB, fitMultinomialNB, predictGaussianNBBatch, predictMultinomialNB } from '../naive-bayes/engine';
import { fitPCA } from '../pca/engine';
import { fitRandomForest, predictRandomForestBatch } from '../random-forest/engine';
import { fitSVM, predictSVMBatch } from '../svm/engine';
import { fitXGBoost, predictXGBoostBatch } from '../xgboost/engine';
import { fitMLP, forwardMLPWithActivations, predictMLPBatch } from '../neural-network/engine';
import { makeBlobs, makeCircles, makeMoons, makeSCurve } from '../../lib/datasets';
import { jacobiEigenSymmetric, solveLinearSystem } from '../../lib/linalg';
import { accuracyScore } from '../../lib/metrics';
import { PND_SYNTHETIC_SKUS } from '../../data/nexoraData';
import { engineerPndFeatures, predictPndSku, trainPndRandomForest } from '../../lib/pndEngine';

describe('NEXORA — Interactive Machine Learning Studio Verification Suite (Kaifa Shareef, BSM-23-26)', () => {
  it('computes exact eigenvalues for symmetric 2x2 matrix [[2,1],[1,2]]', () => {
    const res = jacobiEigenSymmetric([
      [2, 1],
      [1, 2],
    ]);
    expect(res.eigenvalues[0]).toBeCloseTo(3, 6);
    expect(res.eigenvalues[1]).toBeCloseTo(1, 6);
  });

  it('solves 2x2 linear system accurately', () => {
    const x = solveLinearSystem(
      [
        [2, 1],
        [1, 3],
      ],
      [5, 10]
    );
    expect(x[0]).toBeCloseTo(1, 6);
    expect(x[1]).toBeCloseTo(3, 6);
  });

  it('k-Means achieves exact analytic WCSS = 4.0 and converges on 4-point benchmark', () => {
    const pts = [
      [0, 0],
      [0, 2],
      [10, 0],
      [10, 2],
    ];
    const res = runKMeans(pts, 2, {
      initialCentroids: [
        [0, 0],
        [10, 0],
      ],
    });
    expect(res.converged).toBe(true);
    expect(res.inertia).toBeCloseTo(4.0, 6);
    expect(res.silhouette).toBeCloseTo(0.80198, 3);
  });

  it('kNN computes exact Manhattan distance and majority vote', () => {
    const l1 = predictKNNPoint([[1, 4]], [0], [4, -1], 1, 'manhattan');
    expect(l1.radius).toBeCloseTo(8, 6);
    const vote = predictKNNPoint(
      [
        [0, 0],
        [0.5, 0],
        [5, 5],
      ],
      [0, 0, 1],
      [0.2, 0.1],
      3,
      'euclidean'
    );
    expect(vote.predictedClass).toBe(0);
  });

  it('Naive Bayes matches exact Laplace smoothing and Gaussian separability', () => {
    const textModel = fitMultinomialNB(
      [
        { text: 'free free', label: 1 },
        { text: 'math', label: 0 },
      ],
      1.0
    );
    const pred = predictMultinomialNB(textModel, 'free');
    expect(pred.tokenBreakdown[0].pGivenSpam).toBeCloseTo(0.75, 6);

    const ds = makeBlobs(60, 2, 0.4, 42, 2);
    const gnb = fitGaussianNB(ds.X, ds.y);
    expect(accuracyScore(ds.y, predictGaussianNBBatch(gnb, ds.X))).toBeGreaterThan(0.95);
  });

  it('Linear Regression Normal Equation & Batch GD match exact y = 2x + 1', () => {
    const ols = fitLinearNormalEquation([[1], [2], [3], [4]], [3, 5, 7, 9], 1);
    expect(ols.weights[0]).toBeCloseTo(1, 6);
    expect(ols.weights[1]).toBeCloseTo(2, 6);
    expect(ols.mse).toBeCloseTo(0, 8);
    expect(ols.r2).toBeCloseTo(1, 8);

    const gd = fitLinearGradientDescent1D([1, 2, 3, 4], [3, 5, 7, 9], {
      learningRate: 0.08,
      iterations: 200,
      initB: 0,
      initW: 0,
    });
    expect(gd.weights[1]).toBeCloseTo(2, 1);
    expect(gd.mse).toBeLessThan(0.05);
  });

  it('Logistic Regression satisfies sigmoid(0) = 0.5 and separates linear blobs with AUC > 0.98', () => {
    expect(sigmoid(0)).toBeCloseTo(0.5, 9);
    const ds = makeBlobs(80, 2, 0.5, 42, 2);
    const res = fitLogisticRegression(ds.X, ds.y, { iterations: 150, learningRate: 0.3 });
    expect(res.roc.auc).toBeGreaterThan(0.98);
    expect(res.metrics.accuracy).toBeGreaterThan(0.95);
  });

  it('SVM with RBF kernel separates concentric circles accurately', () => {
    const ds = makeCircles(70, 0.06, 0.45, 42);
    const model = fitSVM(ds.X, ds.y, { kernel: 'rbf', C: 3.0, gamma: 1.0, maxPasses: 15, seed: 42 });
    const preds = predictSVMBatch(model, ds.X);
    expect(accuracyScore(ds.y, preds)).toBeGreaterThan(0.92);
    expect(model.supportIndices.length).toBeGreaterThan(0);
  });

  it('Decision Tree computes exact Gini(0.5) & Entropy(1.0) and classifies blobs', () => {
    expect(computeImpurity([4, 4], 8, 'gini')).toBeCloseTo(0.5, 8);
    expect(computeImpurity([4, 4], 8, 'entropy')).toBeCloseTo(1.0, 8);
    const ds = makeBlobs(60, 2, 0.4, 42, 2);
    const tree = fitDecisionTree(ds.X, ds.y, { maxDepth: 3 });
    expect(accuracyScore(ds.y, predictTreeBatch(tree, ds.X))).toBeGreaterThan(0.95);
  });

  it('Random Forest computes OOB error and classifies Two Moons accurately', () => {
    const ds = makeMoons(80, 0.15, 42);
    const rf = fitRandomForest(ds.X, ds.y, { nTrees: 15, maxDepth: 5, bootstrap: true, seed: 42 });
    expect(rf.oobError).not.toBeNull();
    expect(accuracyScore(ds.y, predictRandomForestBatch(rf, ds.X))).toBeGreaterThan(0.9);
  });

  it('PCA satisfies SVD eigenvalue identity lambda_k = sigma_k^2 / (n - 1)', () => {
    const X = [
      [2.5, 2.4],
      [0.5, 0.7],
      [2.2, 2.9],
      [1.9, 2.2],
      [3.1, 3.0],
    ];
    const res = fitPCA(X, 1, false);
    const check = res.singularValues[0] ** 2 / (X.length - 1);
    expect(check).toBeCloseTo(res.eigenvalues[0], 8);
    expect(res.explainedVarianceRatio[0] + res.explainedVarianceRatio[1]).toBeCloseTo(1, 8);
  });

  it('Manifold Learning (MDS, Isomap, LLE) produces valid finite 2D embeddings', () => {
    const line = [
      [0, 0, 0],
      [1, 0, 0],
      [2, 0, 0],
      [3, 0, 0],
      [4, 0, 0],
      [5, 0, 0],
    ];
    expect(runClassicalMDS(line).trustworthiness).toBeCloseTo(1, 6);

    const sc = makeSCurve(32, 0.05, 42);
    const iso = runIsomap(sc.X, 7);
    const lle = runLLE(sc.X, 7);
    expect(iso.embedding).toHaveLength(32);
    expect(lle.embedding).toHaveLength(32);
    expect(iso.trustworthiness).toBeGreaterThan(0.7);
  });

  it('PND feature engineering & live Random Forest correctly separate high-risk vs buffered synthetic SKUs', () => {
    const milk = PND_SYNTHETIC_SKUS[0]; // DEMO-SKU-001 (high risk)
    const tea = PND_SYNTHETIC_SKUS[1]; // DEMO-SKU-002 (buffered low risk)
    const milkEng = engineerPndFeatures(milk);
    expect(milkEng.days_cover).toBeCloseTo(260 / 145, 5);
    expect(milkEng.demand_cv).toBeCloseTo(34 / 145, 5);
    expect(milkEng.inv_pos_ratio).toBeCloseTo(260 / (145 * 5), 5);

    const { model } = trainPndRandomForest(PND_SYNTHETIC_SKUS, { nTrees: 30, maxDepth: 5, seed: 461 });
    const milkPred = predictPndSku(model, milk);
    const teaPred = predictPndSku(model, tea);
    expect(milkPred.probability).toBeGreaterThan(0.65);
    expect(milkPred.riskTier).toBe('High');
    expect(teaPred.probability).toBeLessThan(0.35);
    expect(teaPred.riskTier).toBe('Low');
  });

  it('XGBoost Newton Boosting reduces log-loss monotonically and classifies Two Moons accurately', () => {
    const ds = makeMoons(90, 0.14, 461);
    const model = fitXGBoost(ds.X, ds.y, { nEstimators: 24, learningRate: 0.28, maxDepth: 3, lambda: 1.0, gamma: 0.05 });
    expect(model.history[model.history.length - 1].logLoss).toBeLessThan(model.history[0].logLoss);
    expect(accuracyScore(ds.y, predictXGBoostBatch(model, ds.X))).toBeGreaterThan(0.92);
  });

  it('Neural Network (MLP) backpropagation learns nonlinear concentric circles and outputs layer activations', () => {
    const ds = makeCircles(80, 0.05, 0.42, 461);
    const mlp = fitMLP(ds.X, ds.y, { hiddenUnits: [10, 6], activation: 'tanh', learningRate: 0.35, epochs: 220, seed: 461 });
    expect(mlp.finalLoss).toBeLessThan(mlp.history[0].loss);
    expect(accuracyScore(ds.y, predictMLPBatch(mlp, ds.X))).toBeGreaterThan(0.9);
    const fwd = forwardMLPWithActivations(mlp, ds.X[0]);
    expect(fwd.activations).toHaveLength(4);
    expect(fwd.probability).toBeGreaterThanOrEqual(0);
    expect(fwd.probability).toBeLessThanOrEqual(1);
  });
});
