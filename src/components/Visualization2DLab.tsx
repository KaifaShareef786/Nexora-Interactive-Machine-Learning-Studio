import React, { useMemo, useState } from 'react';
import type { PlotlyTrace } from 'plotly.js-dist-min';
import { PlotlyChart } from './PlotlyChart';
import { MathTex } from './MathTex';
import { makeBlobs, makeMoons, makeLinearRegressionData } from '../lib/datasets';
import { fitLinearNormalEquation } from '../algorithms/linear-regression/engine';
import { fitLogisticRegression, predictLogisticProba } from '../algorithms/logistic-regression/engine';
import { fitDecisionTree, predictTreePoint } from '../algorithms/decision-tree/engine';
import { fitRandomForest, predictRandomForestPoint } from '../algorithms/random-forest/engine';
import { decisionFunctionSVM, fitSVM } from '../algorithms/svm/engine';
import { runKMeans } from '../algorithms/kmeans/engine';
import { fitPCA } from '../algorithms/pca/engine';
import { binaryClassificationMetrics, confusionMatrix } from '../lib/metrics';
import { PND_SYNTHETIC_SKUS } from '../data/nexoraData';
import { PND_FEATURE_NAMES, engineerPndFeatures, trainPndRandomForest } from '../lib/pndEngine';
import { CB_PALETTE } from '../lib/plotlyTheme';

type Chart2DId =
  | 'linear-regression'
  | 'logistic-regression'
  | 'decision-tree'
  | 'random-forest'
  | 'svm-hyperplane'
  | 'kmeans'
  | 'pca'
  | 'confusion-matrix'
  | 'correlation-heatmap'
  | 'feature-importance'
  | 'loss-function'
  | 'gradient-descent';

const CHART_LIST: Array<{ id: Chart2DId; num: string; label: string }> = [
  { id: 'linear-regression', num: '01', label: 'Linear Regression' },
  { id: 'logistic-regression', num: '02', label: 'Logistic Regression' },
  { id: 'decision-tree', num: '03', label: 'Decision Tree' },
  { id: 'random-forest', num: '04', label: 'Random Forest' },
  { id: 'svm-hyperplane', num: '05', label: 'SVM Hyperplane' },
  { id: 'kmeans', num: '06', label: 'K-Means Clustering' },
  { id: 'pca', num: '07', label: 'PCA Projection' },
  { id: 'confusion-matrix', num: '08', label: 'Confusion Matrix' },
  { id: 'correlation-heatmap', num: '09', label: 'Correlation Heatmap' },
  { id: 'feature-importance', num: '10', label: 'Feature Importance' },
  { id: 'loss-function', num: '11', label: 'Loss Function' },
  { id: 'gradient-descent', num: '12', label: 'Gradient Descent' },
];

function pearson(a: number[], b: number[]): number {
  const n = a.length;
  const ma = a.reduce((s, v) => s + v, 0) / n;
  const mb = b.reduce((s, v) => s + v, 0) / n;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < n; i++) {
    const xa = a[i] - ma;
    const xb = b[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  return da * db > 1e-12 ? num / Math.sqrt(da * db) : 0;
}

export const Visualization2DLab: React.FC = () => {
  const [active, setActive] = useState<Chart2DId>('linear-regression');
  const [paramA, setParamA] = useState<number>(3);
  const [paramB, setParamB] = useState<number>(0.25);

  const chartSpec = useMemo(() => {
    if (active === 'linear-regression') {
      const noise = Math.max(0.05, paramB * 2.5);
      const ridge = Math.max(0, (paramA - 1) * 1.5);
      const ds = makeLinearRegressionData(60, noise, 461, '1d-linear');
      const model = fitLinearNormalEquation(ds.X, ds.y, 1, ridge);
      const xVals = ds.X.map((r) => r[0]);
      const xMin = Math.min(...xVals);
      const xMax = Math.max(...xVals);
      const xLine = Array.from({ length: 40 }, (_, i) => xMin + ((xMax - xMin) * i) / 39);
      const yLine = xLine.map((x) => model.weights[0] + model.weights[1] * x);

      const traces: PlotlyTrace[] = [
        { type: 'scatter', mode: 'markers', name: 'Synthetic Samples', x: xVals, y: ds.y, marker: { color: CB_PALETTE[0], size: 7 } },
        { type: 'scatter', mode: 'lines', name: `OLS/Ridge Fit (R²=${model.r2.toFixed(3)})`, x: xLine, y: yLine, line: { color: CB_PALETTE[3], width: 3 } },
      ];
      return {
        title: 'Linear Regression with Ridge Penalty',
        formula: String.raw`\hat{y} = w_0 + w_1 x, \quad \min \sum (y_i - \hat{y}_i)^2 + \lambda \|\mathbf{w}\|_2^2`,
        pALabel: `Ridge Strength λ = ${ridge.toFixed(1)}`,
        pBLabel: `Noise σ = ${noise.toFixed(2)}`,
        traces,
        layout: { xaxis: { title: 'Feature x' }, yaxis: { title: 'Target y' } },
        note: `Computed slope w₁=${model.weights[1].toFixed(3)}, intercept w₀=${model.weights[0].toFixed(3)}, RMSE=${model.rmse.toFixed(3)}, R²=${model.r2.toFixed(3)}.`,
      };
    }

    if (active === 'logistic-regression') {
      const lr = Math.max(0.05, paramB);
      const ds = makeBlobs(100, 2, 0.9, 461);
      const model = fitLogisticRegression(ds.X, ds.y, { learningRate: lr, iterations: 120, l2Lambda: 0.05 });
      const xs = Array.from({ length: 30 }, (_, i) => -4.5 + (9 * i) / 29);
      const ys = Array.from({ length: 30 }, (_, i) => -4.5 + (9 * i) / 29);
      const z = ys.map((yVal) => xs.map((xVal) => predictLogisticProba([[xVal, yVal]], model.weights, model.bias)[0]));

      const traces: PlotlyTrace[] = [
        { type: 'contour', x: xs, y: ys, z, colorscale: 'Portland', opacity: 0.35, showscale: false, name: 'P(y=1|x)' },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: CB_PALETTE[0], size: 7 } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: CB_PALETTE[3], symbol: 'diamond', size: 7 } },
      ];
      return {
        title: 'Logistic Regression Probability Contours',
        formula: String.raw`P(y=1\mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1+e^{-(\mathbf{w}^\top \mathbf{x}+b)}}`,
        pALabel: `Refinement Level`,
        pBLabel: `Learning Rate η = ${lr.toFixed(2)}`,
        traces,
        layout: { xaxis: { title: 'Feature x₁' }, yaxis: { title: 'Feature x₂' } },
        note: `Binary Cross-Entropy converged to ${model.loss.toFixed(4)} with training accuracy ${(model.metrics.accuracy * 100).toFixed(1)}%.`,
      };
    }

    if (active === 'decision-tree') {
      const depth = Math.max(1, Math.min(6, Math.round(paramA)));
      const ds = makeMoons(110, Math.max(0.05, paramB * 0.5), 461);
      const tree = fitDecisionTree(ds.X, ds.y, { maxDepth: depth, criterion: 'gini' });
      const xs = Array.from({ length: 34 }, (_, i) => -1.6 + (4.2 * i) / 33);
      const ys = Array.from({ length: 34 }, (_, i) => -1.1 + (2.8 * i) / 33);
      const z = ys.map((yv) => xs.map((xv) => predictTreePoint(tree.root, [xv, yv])));

      const traces: PlotlyTrace[] = [
        { type: 'heatmap', x: xs, y: ys, z, colorscale: [[0, '#0c2340'], [1, '#311a4f']], showscale: false, opacity: 0.72 },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: CB_PALETTE[0], size: 7 } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: CB_PALETTE[3], symbol: 'diamond', size: 7 } },
      ];
      return {
        title: `CART Decision Tree Axis-Aligned Regions (depth=${depth})`,
        formula: String.raw`\Delta G = G(S) - \frac{|S_L|}{|S|}G(S_L) - \frac{|S_R|}{|S|}G(S_R)`,
        pALabel: `Max Depth = ${depth}`,
        pBLabel: `Moon Noise = ${(paramB * 0.5).toFixed(2)}`,
        traces,
        layout: { xaxis: { title: 'x₁' }, yaxis: { title: 'x₂' } },
        note: `Tree constructed ${tree.leafCount} terminal leaves across ${tree.splitEvents.length} orthogonal splits.`,
      };
    }

    if (active === 'random-forest') {
      const nTrees = Math.max(5, Math.round(paramA * 6));
      const ds = makeMoons(110, Math.max(0.08, paramB * 0.55), 461);
      const rf = fitRandomForest(ds.X, ds.y, { nTrees, maxDepth: 5, bootstrap: true, seed: 461 });
      const xs = Array.from({ length: 30 }, (_, i) => -1.6 + (4.2 * i) / 29);
      const ys = Array.from({ length: 30 }, (_, i) => -1.1 + (2.8 * i) / 29);
      const z = ys.map((yv) => xs.map((xv) => predictRandomForestPoint(rf, [xv, yv]).voteFractions[1] ?? 0));

      const traces: PlotlyTrace[] = [
        { type: 'contour', x: xs, y: ys, z, colorscale: 'Viridis', opacity: 0.52, colorbar: { title: 'Vote P(1)' } },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: '#22D3EE', size: 7, line: { color: '#060B17', width: 1 } } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: '#F59E0B', symbol: 'diamond', size: 7, line: { color: '#060B17', width: 1 } } },
      ];
      return {
        title: `Random Forest Vote Probability Surface (${nTrees} Trees)`,
        formula: String.raw`\hat{P}_{\text{RF}}(y=1\mid \mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} \mathbb{I}(h_b(\mathbf{x})=1)`,
        pALabel: `Ensemble Size B = ${nTrees}`,
        pBLabel: `Noise σ = ${(paramB * 0.55).toFixed(2)}`,
        traces,
        layout: { xaxis: { title: 'x₁' }, yaxis: { title: 'x₂' } },
        note: `Out-of-Bag (OOB) accuracy: ${((1 - (rf.oobError ?? 0)) * 100).toFixed(1)}% across ${nTrees} bootstrapped trees.`,
      };
    }

    if (active === 'svm-hyperplane') {
      const C = Math.max(0.2, paramA * 0.8);
      const gamma = Math.max(0.1, paramB * 1.6);
      const ds = makeBlobs(80, 2, 0.85, 461);
      const svm = fitSVM(ds.X, ds.y, { C, kernel: 'rbf', gamma, maxPasses: 14, seed: 461 });
      const xs = Array.from({ length: 28 }, (_, i) => -4.5 + (9 * i) / 27);
      const ys = Array.from({ length: 28 }, (_, i) => -4.5 + (9 * i) / 27);
      const z = ys.map((yv) => xs.map((xv) => decisionFunctionSVM(svm, [xv, yv])));

      const svX = svm.supportIndices.map((idx) => ds.X[idx][0]);
      const svY = svm.supportIndices.map((idx) => ds.X[idx][1]);

      const traces: PlotlyTrace[] = [
        { type: 'contour', x: xs, y: ys, z, contours: { start: -1, end: 1, size: 1 }, colorscale: 'RdBu', opacity: 0.45, showscale: false },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: CB_PALETTE[0], size: 7 } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: CB_PALETTE[3], symbol: 'diamond', size: 7 } },
        { type: 'scatter', mode: 'markers', name: `Support Vectors (${svm.supportIndices.length})`, x: svX, y: svY, marker: { color: 'rgba(0,0,0,0)', size: 13, line: { color: '#FFFFFF', width: 2 } } },
      ];
      return {
        title: 'SVM Decision Hyperplane & Support Vectors',
        formula: String.raw`f(\mathbf{x}) = \sum_{i \in SV} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b`,
        pALabel: `Penalty C = ${C.toFixed(1)}`,
        pBLabel: `RBF γ = ${gamma.toFixed(2)}`,
        traces,
        layout: { xaxis: { title: 'x₁' }, yaxis: { title: 'x₂' } },
        note: `Simplified SMO identified ${svm.supportIndices.length} support vectors with ${(svm.kktSatisfiedRatio * 100).toFixed(1)}% KKT satisfaction.`,
      };
    }

    if (active === 'kmeans') {
      const K = Math.max(2, Math.min(6, Math.round(paramA)));
      const ds = makeBlobs(120, K, Math.max(0.3, paramB * 1.2), 461);
      const km = runKMeans(ds.X, K, { maxIter: 30, seed: 461 });
      const traces: PlotlyTrace[] = Array.from({ length: K }, (_, cid) => ({
        type: 'scatter',
        mode: 'markers',
        name: `Cluster ${cid + 1}`,
        x: ds.X.filter((_, i) => km.labels[i] === cid).map((p) => p[0]),
        y: ds.X.filter((_, i) => km.labels[i] === cid).map((p) => p[1]),
        marker: { color: CB_PALETTE[cid % CB_PALETTE.length], size: 7 },
      }));
      traces.push({
        type: 'scatter',
        mode: 'markers',
        name: 'Centroids',
        x: km.centroids.map((c) => c[0]),
        y: km.centroids.map((c) => c[1]),
        marker: { color: '#FFFFFF', symbol: 'x', size: 12, line: { width: 2 } },
      });
      return {
        title: `K-Means Clustering (K=${K})`,
        formula: String.raw`\boldsymbol{\mu}_k = \frac{1}{|C_k|}\sum_{\mathbf{x}_i \in C_k}\mathbf{x}_i`,
        pALabel: `Clusters K = ${K}`,
        pBLabel: `Spread σ = ${(paramB * 1.2).toFixed(2)}`,
        traces,
        layout: { xaxis: { title: 'x₁' }, yaxis: { title: 'x₂' } },
        note: `Converged in ${km.iterations} iterations; final inertia J = ${km.inertia.toFixed(2)}.`,
      };
    }

    if (active === 'pca') {
      const X = PND_SYNTHETIC_SKUS.map((s) => engineerPndFeatures(s).vector);
      const pca = fitPCA(X, 2, true);
      const traces: PlotlyTrace[] = [
        {
          type: 'scatter',
          mode: 'markers+text',
          name: 'Low-Risk Demo SKUs',
          x: pca.scores.filter((_, i) => PND_SYNTHETIC_SKUS[i].stockout_risk_label === 0).map((p) => p[0]),
          y: pca.scores.filter((_, i) => PND_SYNTHETIC_SKUS[i].stockout_risk_label === 0).map((p) => p[1]),
          text: PND_SYNTHETIC_SKUS.filter((s) => s.stockout_risk_label === 0).map((s) => s.sku_id.replace('DEMO-', '')),
          textposition: 'top center',
          textfont: { size: 9, color: '#94a3b8' },
          marker: { color: CB_PALETTE[0], size: 10 },
        },
        {
          type: 'scatter',
          mode: 'markers+text',
          name: 'High-Risk Demo SKUs',
          x: pca.scores.filter((_, i) => PND_SYNTHETIC_SKUS[i].stockout_risk_label === 1).map((p) => p[0]),
          y: pca.scores.filter((_, i) => PND_SYNTHETIC_SKUS[i].stockout_risk_label === 1).map((p) => p[1]),
          text: PND_SYNTHETIC_SKUS.filter((s) => s.stockout_risk_label === 1).map((s) => s.sku_id.replace('DEMO-', '')),
          textposition: 'top center',
          textfont: { size: 9, color: '#fde68a' },
          marker: { color: CB_PALETTE[5], symbol: 'diamond', size: 10 },
        },
      ];
      return {
        title: 'PCA 2D Projection of Synthetic PND SKU Feature Space (8D → 2D)',
        formula: String.raw`\text{Explained Variance Ratio}_k = \frac{\lambda_k}{\sum_{j=1}^{d}\lambda_j}`,
        pALabel: 'Standardized Z-Scores Active',
        pBLabel: 'Components = 2',
        traces,
        layout: {
          xaxis: { title: `PC1 (${(pca.explainedVarianceRatio[0] * 100).toFixed(1)}%)` },
          yaxis: { title: `PC2 (${(pca.explainedVarianceRatio[1] * 100).toFixed(1)}%)` },
        },
        note: `First two principal components capture ${((pca.explainedVarianceRatio[0] + pca.explainedVarianceRatio[1]) * 100).toFixed(1)}% of total variance across 8 engineered PND synthetic features.`,
      };
    }

    if (active === 'confusion-matrix') {
      const threshold = Math.max(0.2, Math.min(0.85, paramB + 0.15));
      const { model, X, y } = trainPndRandomForest(PND_SYNTHETIC_SKUS, { nTrees: 30, maxDepth: 5, seed: 461 });
      const preds = X.map((row) => ((predictRandomForestPoint(model, row).voteFractions[1] ?? 0) >= threshold ? 1 : 0));
      const cm = confusionMatrix(y, preds, 2);
      const m = binaryClassificationMetrics(y, preds);
      const traces: PlotlyTrace[] = [
        {
          type: 'heatmap',
          x: ['Pred: Safe (0)', 'Pred: Risk (1)'],
          y: ['True: Safe (0)', 'True: Risk (1)'],
          z: cm,
          text: cm.map((r) => r.map((v) => String(v))),
          texttemplate: '%{text}',
          textfont: { size: 18, color: '#ffffff' },
          colorscale: [[0, '#0B1326'], [1, '#0891B2']],
          showscale: false,
        },
      ];
      return {
        title: `Confusion Matrix on Synthetic PND Cohort (Threshold=${threshold.toFixed(2)})`,
        formula: String.raw`\text{Precision}=\frac{TP}{TP+FP},\quad \text{Recall}=\frac{TP}{TP+FN}`,
        pALabel: 'Cohort Size = 144 Synthetic Rows',
        pBLabel: `Decision Threshold = ${threshold.toFixed(2)}`,
        traces,
        layout: { xaxis: { title: 'Predicted Class' }, yaxis: { title: 'Actual Synthetic Class', autorange: 'reversed' } },
        note: `Synthetic demo metrics at τ=${threshold.toFixed(2)}: Acc=${(m.accuracy * 100).toFixed(1)}%, Prec=${(m.precision * 100).toFixed(1)}%, Rec=${(m.recall * 100).toFixed(1)}%, F1=${(m.f1 * 100).toFixed(1)}%.`,
      };
    }

    if (active === 'correlation-heatmap') {
      const vectors = PND_SYNTHETIC_SKUS.map((s) => engineerPndFeatures(s).vector);
      const cols = PND_FEATURE_NAMES.map((_, cIdx) => vectors.map((r) => r[cIdx]));
      const z = cols.map((a) => cols.map((b) => Number(pearson(a, b).toFixed(2))));
      const traces: PlotlyTrace[] = [
        {
          type: 'heatmap',
          x: [...PND_FEATURE_NAMES],
          y: [...PND_FEATURE_NAMES],
          z,
          zmin: -1,
          zmax: 1,
          colorscale: 'RdBu',
          reversescale: true,
          text: z.map((r) => r.map((v) => v.toFixed(2))),
          texttemplate: '%{text}',
          textfont: { size: 10 },
        },
      ];
      return {
        title: 'Pearson Correlation Matrix — Synthetic PND Engineered Features',
        formula: String.raw`r_{ij} = \frac{\operatorname{Cov}(X_i, X_j)}{\sigma_{X_i}\sigma_{X_j}} \in [-1, 1]`,
        pALabel: '18 Synthetic SKUs',
        pBLabel: '8 Engineered Features',
        traces,
        layout: { margin: { l: 105, r: 24, t: 44, b: 90 } },
        note: 'Days Cover and Inventory Position Ratio strongly correlate positively, whereas Supplier Reliability opposes Demand CV in synthetic FMCG profiles.',
      };
    }

    if (active === 'feature-importance') {
      const nTrees = Math.max(10, Math.round(paramA * 10));
      const { model } = trainPndRandomForest(PND_SYNTHETIC_SKUS, { nTrees, maxDepth: 5, seed: 461 });
      const paired = PND_FEATURE_NAMES.map((name, idx) => ({
        name,
        val: Number((model.featureImportances[idx] * 100).toFixed(1)),
      })).sort((a, b) => a.val - b.val);

      const traces: PlotlyTrace[] = [
        {
          type: 'bar',
          orientation: 'h',
          x: paired.map((p) => p.val),
          y: paired.map((p) => p.name),
          marker: { color: CB_PALETTE[0] },
          text: paired.map((p) => `${p.val}%`),
          textposition: 'outside',
        },
      ];
      return {
        title: `Random Forest Mean Impurity Feature Importance (${nTrees} Trees)`,
        formula: String.raw`I_j = \frac{1}{B}\sum_{b=1}^{B}\sum_{t \in \mathcal{T}_b:\, v(t)=j} \frac{n_t}{n}\Delta G(t)`,
        pALabel: `Forest Size B = ${nTrees}`,
        pBLabel: 'Split Criterion: Gini',
        traces,
        layout: { xaxis: { title: 'Relative Importance (%)' }, margin: { l: 115, r: 40, t: 44, b: 48 } },
        note: 'Computed live from the browser Random Forest trained on the synthetic PND demonstration cohort.',
      };
    }

    if (active === 'loss-function') {
      const wVals = Array.from({ length: 81 }, (_, i) => -4 + (8 * i) / 80);
      const mse = wVals.map((w) => 0.35 * (w - 0.8) * (w - 0.8));
      const mae = wVals.map((w) => 0.7 * Math.abs(w - 0.8));
      const huberDelta = Math.max(0.3, paramB * 2.5);
      const huber = wVals.map((w) => {
        const e = Math.abs(w - 0.8);
        return e <= huberDelta ? 0.5 * e * e : huberDelta * (e - 0.5 * huberDelta);
      });
      const traces: PlotlyTrace[] = [
        { type: 'scatter', mode: 'lines', name: 'MSE (L2)', x: wVals, y: mse, line: { color: CB_PALETTE[0], width: 2.5 } },
        { type: 'scatter', mode: 'lines', name: 'MAE (L1)', x: wVals, y: mae, line: { color: CB_PALETTE[1], width: 2.5 } },
        { type: 'scatter', mode: 'lines', name: `Huber (δ=${huberDelta.toFixed(2)})`, x: wVals, y: huber, line: { color: CB_PALETTE[3], width: 2.5, dash: 'dash' } },
      ];
      return {
        title: 'Convex Loss Functions Comparison (MSE vs MAE vs Huber)',
        formula: String.raw`L_\delta(e) = \begin{cases}\frac{1}{2}e^2 & |e|\le \delta \\ \delta(|e| - \frac{1}{2}\delta) & |e|>\delta\end{cases}`,
        pALabel: 'Optimum w* = 0.8',
        pBLabel: `Huber δ = ${huberDelta.toFixed(2)}`,
        traces,
        layout: { xaxis: { title: 'Parameter w' }, yaxis: { title: 'Loss L(w)' } },
        note: 'Huber loss behaves quadratically near zero (smooth gradient) and linearly in the tails (robust to outliers).',
      };
    }

    // gradient-descent
    const lr = Math.max(0.05, Math.min(0.95, paramB));
    const steps = Math.max(5, Math.round(paramA * 5));
    const wGrid = Array.from({ length: 81 }, (_, i) => -4 + (8 * i) / 80);
    const lossGrid = wGrid.map((w) => 0.5 * w * w);
    const pathW: number[] = [];
    const pathL: number[] = [];
    let w = -3.4;
    for (let t = 0; t <= steps; t++) {
      pathW.push(w);
      pathL.push(0.5 * w * w);
      w = w - lr * w;
    }
    const traces: PlotlyTrace[] = [
      { type: 'scatter', mode: 'lines', name: 'Loss L(w) = 0.5w²', x: wGrid, y: lossGrid, line: { color: CB_PALETTE[1], width: 2.5 } },
      { type: 'scatter', mode: 'lines+markers', name: `GD Trajectory (η=${lr.toFixed(2)})`, x: pathW, y: pathL, line: { color: CB_PALETTE[0], width: 2 }, marker: { size: 7, color: CB_PALETTE[3] } },
    ];
    return {
      title: '1D Gradient Descent Convergence vs Learning Rate',
      formula: String.raw`w^{(t+1)} = w^{(t)} - \eta w^{(t)} = (1-\eta)^t w^{(0)}`,
      pALabel: `Steps T = ${steps}`,
      pBLabel: `Learning Rate η = ${lr.toFixed(2)}`,
      traces,
      layout: { xaxis: { title: 'Parameter w' }, yaxis: { title: 'Loss L(w)' } },
      note: `Final parameter w(${steps}) = ${pathW[pathW.length - 1].toFixed(4)} with loss ${pathL[pathL.length - 1].toFixed(5)}.`,
    };
  }, [active, paramA, paramB]);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">
          Section 11 · Real-Time Browser Plotly.js Suite
        </div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">
          Advanced 2D Visualization Laboratory
        </h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          All 12 required 2D Machine Learning visualizations recalculated from scratch on every slider change with tooltips, legends, and KaTeX formulations.
        </p>
      </header>

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2">
        {CHART_LIST.map((item) => {
          const isCurrent = item.id === active;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setActive(item.id)}
              className={`text-left px-3 py-2 rounded-lg border text-xs sm:text-sm transition-colors ${
                isCurrent
                  ? 'bg-cyan-500/15 border-cyan-400/70 text-cyan-100 font-semibold'
                  : 'bg-[#0B1326] border-slate-800 text-slate-300 hover:border-slate-600'
              }`}
            >
              <span className="font-mono text-cyan-400 mr-2">{item.num}</span>
              {item.label}
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-8">
          <PlotlyChart
            data={chartSpec.traces}
            layout={{ title: { text: chartSpec.title, font: { size: 14 } }, ...chartSpec.layout }}
            height={440}
            ariaLabel={chartSpec.title}
            caption={chartSpec.note}
          />
        </div>
        <aside className="lg:col-span-4 space-y-4">
          <div className="nx-panel p-5 space-y-4">
            <h2 className="text-sm font-semibold text-slate-100">Live Computation Controls</h2>
            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <label htmlFor="v2d-a" className="text-slate-300">{chartSpec.pALabel}</label>
                <span className="font-mono text-cyan-300 tabular-nums">{paramA}</span>
              </div>
              <input
                id="v2d-a"
                type="range"
                className="nx-slider"
                min={1}
                max={6}
                step={1}
                value={paramA}
                onChange={(e) => setParamA(Number(e.target.value))}
              />
            </div>
            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <label htmlFor="v2d-b" className="text-slate-300">{chartSpec.pBLabel}</label>
                <span className="font-mono text-violet-300 tabular-nums">{paramB.toFixed(2)}</span>
              </div>
              <input
                id="v2d-b"
                type="range"
                className="nx-slider"
                min={0.05}
                max={0.8}
                step={0.05}
                value={paramB}
                onChange={(e) => setParamB(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="nx-panel p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-100">Governing Equation</h3>
            <div className="p-3 rounded-lg bg-[#060B17] border border-slate-800">
              <MathTex tex={chartSpec.formula} block />
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">{chartSpec.note}</p>
          </div>
        </aside>
      </div>
    </div>
  );
};
