import React, { useMemo, useState } from 'react';
import type { PlotlyTrace } from 'plotly.js-dist-min';
import { AlertTriangle, Download } from 'lucide-react';
import { PlotlyChart } from './PlotlyChart';
import { DualVizPanel } from './DualVizPanel';
import { MathTex } from './MathTex';
import { ACADEMIC_INFO, PND_SYNTHETIC_SKUS } from '../data/nexoraData';
import { buildSyntheticPndTrainingSet } from '../lib/pndEngine';
import { fitRandomForest, predictRandomForestPoint } from '../algorithms/random-forest/engine';
import { fitDecisionTree, predictTreePoint } from '../algorithms/decision-tree/engine';
import { fitLogisticRegression, predictLogisticProba } from '../algorithms/logistic-regression/engine';
import { predictKNNPoint } from '../algorithms/knn/engine';
import { fitGaussianNB, predictGaussianNBProba } from '../algorithms/naive-bayes/engine';
import { fitXGBoost, predictXGBoostProba } from '../algorithms/xgboost/engine';
import { standardizeMatrix } from '../lib/linalg';
import { kFoldSplit, trainTestSplit } from '../lib/rng';
import { binaryClassificationMetrics, computeROC, confusionMatrix } from '../lib/metrics';
import { CB_PALETTE } from '../lib/plotlyTheme';

function downloadTextFile(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/* =========================================================================
   SECTION 18: ADVANCED ANALYTICS & MODEL EVALUATION DASHBOARD (2D + 3D)
   ========================================================================= */
export const ModelEvaluationCentre: React.FC = () => {
  const [threshold, setThreshold] = useState(0.5);
  const [seed, setSeed] = useState(461);
  const [selectedModelIdx, setSelectedModelIdx] = useState(0);

  const benchmark = useMemo(() => {
    const { X, y } = buildSyntheticPndTrainingSet(PND_SYNTHETIC_SKUS, 126, seed);
    const std = standardizeMatrix(X);
    const { trainIdx, testIdx } = trainTestSplit(X.length, 0.3, seed);
    const XTrRaw = trainIdx.map((i) => X[i]);
    const XTeRaw = testIdx.map((i) => X[i]);
    const XTrStd = trainIdx.map((i) => std.XScaled[i]);
    const XTeStd = testIdx.map((i) => std.XScaled[i]);
    const yTr = trainIdx.map((i) => y[i]);
    const yTe = testIdx.map((i) => y[i]);

    const rf = fitRandomForest(XTrRaw, yTr, { nTrees: 35, maxDepth: 5, maxFeatures: 3, seed });
    const dt = fitDecisionTree(XTrRaw, yTr, { maxDepth: 5, seed });
    const lr = fitLogisticRegression(XTrStd, yTr, { learningRate: 0.2, iterations: 140, l2Lambda: 0.05 });
    const nb = fitGaussianNB(XTrStd, yTr);
    const xgb = fitXGBoost(XTrRaw, yTr, { nEstimators: 18, learningRate: 0.25, maxDepth: 3 });

    const scoreModel = (name: string, trProbs: number[], probs: number[]) => {
      const trPreds = trProbs.map((p) => (p >= threshold ? 1 : 0));
      const preds = probs.map((p) => (p >= threshold ? 1 : 0));
      const trainAcc = binaryClassificationMetrics(yTr, trPreds).accuracy;
      const m = binaryClassificationMetrics(yTe, preds);
      const roc = computeROC(yTe, probs);
      const cm = confusionMatrix(yTe, preds, 2);
      return { name, probs, preds, trainAcc, metrics: m, roc, cm };
    };

    const rfRes = scoreModel(
      'Random Forest (PND Primary)',
      XTrRaw.map((r) => predictRandomForestPoint(rf, r).voteFractions[1] ?? 0),
      XTeRaw.map((r) => predictRandomForestPoint(rf, r).voteFractions[1] ?? 0)
    );
    const xgbRes = scoreModel(
      'XGBoost (Newton Boosting)',
      XTrRaw.map((r) => predictXGBoostProba(xgb, r)),
      XTeRaw.map((r) => predictXGBoostProba(xgb, r))
    );
    const dtRes = scoreModel(
      'Decision Tree (Single)',
      XTrRaw.map((r) => predictTreePoint(dt.root, r)),
      XTeRaw.map((r) => predictTreePoint(dt.root, r))
    );
    const lrRes = scoreModel(
      'Logistic Regression',
      predictLogisticProba(XTrStd, lr.weights, lr.bias),
      predictLogisticProba(XTeStd, lr.weights, lr.bias)
    );
    const knnRes = scoreModel(
      'K-Nearest Neighbors (k=5)',
      XTrStd.map((r) => (predictKNNPoint(XTrStd, yTr, r, 5, 'euclidean').votes[1] ?? 0) / 5),
      XTeStd.map((r) => (predictKNNPoint(XTrStd, yTr, r, 5, 'euclidean').votes[1] ?? 0) / 5)
    );
    const nbRes = scoreModel(
      'Gaussian Naive Bayes',
      XTrStd.map((r) => predictGaussianNBProba(nb, r).posteriors[1] ?? 0),
      XTeStd.map((r) => predictGaussianNBProba(nb, r).posteriors[1] ?? 0)
    );

    const allModels = [rfRes, xgbRes, dtRes, lrRes, knnRes, nbRes];

    // 5-Fold Cross-Validation for Random Forest on synthetic cohort
    const folds = kFoldSplit(X.length, 5, seed);
    const cvF1s = folds.map((f) => {
      const m = fitRandomForest(
        f.trainIdx.map((i) => X[i]),
        f.trainIdx.map((i) => y[i]),
        { nTrees: 25, maxDepth: 5, maxFeatures: 3, seed }
      );
      const pr = f.testIdx.map((i) => ((predictRandomForestPoint(m, X[i]).voteFractions[1] ?? 0) >= threshold ? 1 : 0));
      return binaryClassificationMetrics(f.testIdx.map((i) => y[i]), pr).f1;
    });

    const rocTraces: PlotlyTrace[] = allModels.map((mod, idx) => ({
      type: 'scatter',
      mode: 'lines',
      name: `${mod.name} (AUC=${mod.roc.auc.toFixed(3)})`,
      x: mod.roc.fpr,
      y: mod.roc.tpr,
      line: { color: CB_PALETTE[idx % CB_PALETTE.length], width: idx === 0 ? 3 : 2 },
    }));
    rocTraces.push({
      type: 'scatter',
      mode: 'lines',
      name: 'Random Baseline (AUC=0.50)',
      x: [0, 1],
      y: [0, 1],
      line: { color: '#64748b', dash: 'dot', width: 1.5 },
    });

    return { allModels, rocTraces, cvF1s, trainCount: XTrRaw.length, testCount: XTeRaw.length };
  }, [threshold, seed]);

  const activeModel = benchmark.allModels[selectedModelIdx] ?? benchmark.allModels[0];
  const meanCvF1 = benchmark.cvF1s.reduce((a, b) => a + b, 0) / benchmark.cvF1s.length;

  const cmTrace: PlotlyTrace[] = [
    {
      type: 'heatmap',
      x: ['Pred: Safe (0)', 'Pred: Stockout Risk (1)'],
      y: ['Actual: Safe (0)', 'Actual: Stockout Risk (1)'],
      z: activeModel.cm,
      text: activeModel.cm.map((r) => r.map((v) => String(v))),
      texttemplate: '%{text}',
      textfont: { size: 18, color: '#ffffff' },
      colorscale: [[0, '#0B1326'], [1, '#0891B2']],
      showscale: false,
    },
  ];

  const probDistTrace: PlotlyTrace[] = [
    {
      type: 'histogram',
      name: `${activeModel.name} P(Risk=1)`,
      x: activeModel.probs,
      nbinsx: 10,
      marker: { color: CB_PALETTE[0] },
    },
  ];

  const handleExportCSV = () => {
    const header = 'Model,Train_Accuracy,Test_Accuracy,Precision,Recall,F1_Score,ROC_AUC';
    const lines = benchmark.allModels.map(
      (m) =>
        `"${m.name}",${m.trainAcc.toFixed(4)},${m.metrics.accuracy.toFixed(4)},${m.metrics.precision.toFixed(4)},${m.metrics.recall.toFixed(4)},${m.metrics.f1.toFixed(4)},${m.roc.auc.toFixed(4)}`
    );
    downloadTextFile(`NEXORA_Analytics_Report_Seed${seed}.csv`, [header, ...lines].join('\n'), 'text/csv;charset=utf-8');
  };

  const handleExportJSON = () => {
    const payload = {
      project: ACADEMIC_INFO.projectTitle,
      student: `${ACADEMIC_INFO.studentName} (${ACADEMIC_INFO.rollNumber})`,
      course: `${ACADEMIC_INFO.course} (${ACADEMIC_INFO.courseCode})`,
      dataNotice: 'Synthetic demonstration cohort metrics only — not real PND ERP data.',
      seed,
      threshold,
      fiveFoldCvMeanF1RandomForest: Number(meanCvF1.toFixed(4)),
      models: benchmark.allModels.map((m) => ({
        name: m.name,
        trainAccuracy: Number(m.trainAcc.toFixed(4)),
        testAccuracy: Number(m.metrics.accuracy.toFixed(4)),
        precision: Number(m.metrics.precision.toFixed(4)),
        recall: Number(m.metrics.recall.toFixed(4)),
        f1Score: Number(m.metrics.f1.toFixed(4)),
        rocAuc: Number(m.roc.auc.toFixed(4)),
        confusionMatrix: m.cm,
      })),
    };
    downloadTextFile(`NEXORA_Analytics_Report_Seed${seed}.json`, JSON.stringify(payload, null, 2), 'application/json;charset=utf-8');
  };

  return (
    <div className="space-y-6">
      <header className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
        <div className="space-y-1.5">
          <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 18 · Advanced Analytics Dashboard (2D + 3D Interactive)</div>
          <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Model Evaluation, Analytics &amp; Report Export Centre</h1>
          <p className="text-sm text-slate-300 max-w-3xl">
            Live browser-computed Confusion Matrix, Accuracy, Precision, Recall, F1-Score, ROC/AUC, Train/Test split comparison, probability distribution, 3D evaluation landscapes, and exportable CSV/JSON reports.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleExportCSV}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-cyan-500 text-slate-950 text-xs font-bold hover:bg-cyan-400 transition-colors"
          >
            <Download className="w-3.5 h-3.5" /> Export CSV
          </button>
          <button
            type="button"
            onClick={handleExportJSON}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-cyan-500/50 bg-cyan-500/10 text-cyan-200 text-xs font-semibold hover:bg-cyan-500/20 transition-colors"
          >
            <Download className="w-3.5 h-3.5" /> Export JSON
          </button>
        </div>
      </header>

      <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-4 py-2.5 flex items-start gap-2.5 text-xs text-amber-100">
        <AlertTriangle className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" />
        <span>
          <strong>Academic Integrity Disclosure:</strong> All evaluation metrics below are live measurements on NEXORA&apos;s synthetic demonstration cohort ({benchmark.trainCount} train / {benchmark.testCount} test rows, seed {seed}) — never claimed as real Pak National Distributors ERP results.
        </span>
      </div>

      {/* Controls & Model Filter */}
      <div className="nx-panel p-5 grid grid-cols-1 md:grid-cols-4 gap-4 items-center">
        <div>
          <label htmlFor="eval-model" className="text-xs text-slate-300 block mb-1">Inspect Model Detail</label>
          <select
            id="eval-model"
            value={selectedModelIdx}
            onChange={(e) => setSelectedModelIdx(Number(e.target.value))}
            className="w-full rounded-lg bg-[#060B17] border border-slate-700 px-3 py-1.5 text-xs text-slate-100"
          >
            {benchmark.allModels.map((m, idx) => (
              <option key={m.name} value={idx}>{m.name}</option>
            ))}
          </select>
        </div>
        <div>
          <div className="flex justify-between text-xs mb-1">
            <label htmlFor="eval-tau" className="text-slate-300">Classification Threshold τ</label>
            <span className="font-mono text-cyan-300">{threshold.toFixed(2)}</span>
          </div>
          <input id="eval-tau" type="range" className="nx-slider" min={0.15} max={0.85} step={0.05} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
        </div>
        <div>
          <div className="flex justify-between text-xs mb-1">
            <label htmlFor="eval-seed" className="text-slate-300">Reproducible Seed</label>
            <span className="font-mono text-violet-300">{seed}</span>
          </div>
          <input id="eval-seed" type="range" className="nx-slider" min={455} max={470} step={1} value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
        </div>
        <div className="bg-[#060B17] rounded-lg p-3 border border-slate-800 text-xs font-mono">
          <div className="text-slate-400">5-Fold CV Mean F1 (RF Demo)</div>
          <div className="text-lg font-bold text-emerald-300 tabular-nums mt-0.5">{(meanCvF1 * 100).toFixed(1)}%</div>
        </div>
      </div>

      {/* Dual 2D + 3D Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <DualVizPanel
          title="Multi-Model ROC Curve (2D) & 3D ROC-Threshold Volume"
          subtitle="Toggle 3D View to rotate the (FPR × TPR × Threshold τ) trajectory and AUC drop curtain."
          render2D={() => (
            <PlotlyChart
              data={benchmark.rocTraces}
              layout={{ title: { text: '2D Multi-Model ROC Comparison (Synthetic Holdout)' }, xaxis: { title: 'False Positive Rate (FPR)' }, yaxis: { title: 'True Positive Rate (TPR)' } }}
              height={360}
              ariaLabel="ROC curve comparing six classifiers"
            />
          )}
          scene3D={{
            variant: 'roc-3d-volume',
            title: `3D ROC-Threshold Manifold (${activeModel.name})`,
            p1: activeModel.roc.auc,
            p2: threshold,
            height: 360,
          }}
        />
        <DualVizPanel
          title={`Confusion Matrix — ${activeModel.name} (2D Heatmap & 3D Towers)`}
          subtitle={`Holdout counts at τ=${threshold.toFixed(2)} · Toggle 3D for proportional TP/TN/FP/FN height towers.`}
          render2D={() => (
            <PlotlyChart
              data={cmTrace}
              layout={{ title: { text: `2D Confusion Matrix (${activeModel.name})` }, yaxis: { autorange: 'reversed' } }}
              height={360}
              ariaLabel="Classifier confusion matrix"
            />
          )}
          scene3D={{
            variant: 'confusion-3d',
            title: `3D Confusion Matrix Towers (${activeModel.name})`,
            confusionCounts: {
              tn: activeModel.cm[0]?.[0] ?? 0,
              fp: activeModel.cm[0]?.[1] ?? 0,
              fn: activeModel.cm[1]?.[0] ?? 0,
              tp: activeModel.cm[1]?.[1] ?? 0,
            },
            height: 360,
          }}
        />
      </div>

      {/* Prediction Probability Distribution + Comparison Table */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5">
          <PlotlyChart
            data={probDistTrace}
            layout={{ title: { text: `Predicted Risk Probability Distribution (${activeModel.name})` }, xaxis: { title: 'Predicted P(y=1)', range: [0, 1] }, yaxis: { title: 'Holdout Count' } }}
            height={300}
            ariaLabel="Predicted probability histogram"
          />
        </div>
        <div className="lg:col-span-7 nx-panel overflow-hidden">
          <div className="px-5 py-3 border-b border-slate-800 text-sm font-semibold text-slate-100">
            Train vs Holdout Benchmark Table (6 Live Browser Models)
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead className="bg-[#081022] text-slate-400 font-mono uppercase text-[11px] border-b border-slate-800">
                <tr>
                  <th className="px-3.5 py-2.5">Model</th>
                  <th className="px-3 py-2.5 text-right">Train Acc</th>
                  <th className="px-3 py-2.5 text-right">Test Acc</th>
                  <th className="px-3 py-2.5 text-right">Precision</th>
                  <th className="px-3 py-2.5 text-right">Recall</th>
                  <th className="px-3 py-2.5 text-right">F1</th>
                  <th className="px-3 py-2.5 text-right">AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {benchmark.allModels.map((mod, idx) => (
                  <tr
                    key={mod.name}
                    onClick={() => setSelectedModelIdx(idx)}
                    className={`cursor-pointer transition-colors ${idx === selectedModelIdx ? 'bg-cyan-500/12' : 'hover:bg-slate-800/30'}`}
                  >
                    <td className={`px-3.5 py-2.5 font-medium ${idx === 0 ? 'text-cyan-300' : 'text-slate-200'}`}>{mod.name}</td>
                    <td className="px-3 py-2.5 text-right font-mono text-slate-400">{(mod.trainAcc * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right font-mono">{(mod.metrics.accuracy * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right font-mono">{(mod.metrics.precision * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right font-mono">{(mod.metrics.recall * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right font-mono text-emerald-300">{(mod.metrics.f1 * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2.5 text-right font-mono text-violet-300">{mod.roc.auc.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* KaTeX metric definitions */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="nx-panel p-4"><MathTex tex={String.raw`\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}`} block /></div>
        <div className="nx-panel p-4"><MathTex tex={String.raw`\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}`} block /></div>
        <div className="nx-panel p-4"><MathTex tex={String.raw`F_1 = \frac{2 \cdot \text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}`} block /></div>
      </div>
    </div>
  );
};

/* =========================================================================
   SECTION 19: WHAT-IF SENSITIVITY PLAYGROUND (2D + 3D)
   ========================================================================= */
export const WhatIfPlaygroundPage: React.FC = () => {
  const [demandShockPct, setDemandShockPct] = useState(25);
  const [leadDelayDays, setLeadDelayDays] = useState(2);

  const shock = useMemo(() => {
    const { X, y } = buildSyntheticPndTrainingSet(PND_SYNTHETIC_SKUS, 126, 461);
    const rf = fitRandomForest(X, y, { nTrees: 30, maxDepth: 5, maxFeatures: 3, seed: 461 });

    const baseProbs = PND_SYNTHETIC_SKUS.map((sku) => {
      const inv = sku.current_stock + sku.in_transit_stock;
      const vec = [
        inv / Math.max(1, sku.avg_daily_demand),
        sku.demand_std / Math.max(1, sku.avg_daily_demand),
        sku.lead_time_days,
        sku.supplier_reliability,
        sku.promotion_active,
        sku.seasonal_index,
        sku.recent_sales_trend,
        inv / Math.max(1, sku.avg_daily_demand * sku.lead_time_days),
      ];
      return (predictRandomForestPoint(rf, vec).voteFractions[1] ?? 0) * 100;
    });

    const shockedRecords = PND_SYNTHETIC_SKUS.map((sku) => {
      const dem = sku.avg_daily_demand * (1 + demandShockPct / 100);
      const lt = sku.lead_time_days + leadDelayDays;
      const inv = sku.current_stock + sku.in_transit_stock;
      const vec = [
        inv / Math.max(1, dem),
        (sku.demand_std * (1 + demandShockPct / 150)) / Math.max(1, dem),
        lt,
        Math.max(0.5, sku.supplier_reliability - leadDelayDays * 0.04),
        sku.promotion_active,
        sku.seasonal_index * (1 + demandShockPct / 300),
        sku.recent_sales_trend + demandShockPct / 200,
        inv / Math.max(1, dem * lt),
      ];
      const prob = predictRandomForestPoint(rf, vec).voteFractions[1] ?? 0;
      const riskTier: 'Low' | 'Medium' | 'High' = prob >= 0.65 ? 'High' : prob >= 0.35 ? 'Medium' : 'Low';
      return {
        record: { ...sku, avg_daily_demand: Math.round(dem), lead_time_days: lt },
        probability: prob,
        riskTier,
      };
    });

    const shockedProbs = shockedRecords.map((r) => r.probability * 100);
    const labels = PND_SYNTHETIC_SKUS.map((s) => s.sku_id.replace('DEMO-', ''));
    const traces: PlotlyTrace[] = [
      { type: 'bar', name: 'Baseline Risk (%)', x: labels, y: baseProbs, marker: { color: CB_PALETTE[0] } },
      { type: 'bar', name: `Shocked (+${demandShockPct}% Dem, +${leadDelayDays}d LT)`, x: labels, y: shockedProbs, marker: { color: CB_PALETTE[5] } },
    ];
    const baseHigh = baseProbs.filter((p) => p >= 65).length;
    const shockHigh = shockedProbs.filter((p) => p >= 65).length;
    return { traces, shockedRecords, baseHigh, shockHigh };
  }, [demandShockPct, leadDelayDays]);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 19 · Supply Chain &amp; ML Stress Testing (2D + 3D)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">What-If Sensitivity Playground</h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Simulate regional FMCG demand surges (e.g., Ramadan / Multan summer peak) and supplier transit delays across all 18 synthetic SKUs in both 2D risk shift bars and 3D inventory-stress space.
        </p>
      </header>

      <div className="nx-panel p-5 grid grid-cols-1 md:grid-cols-3 gap-5 items-center">
        <div>
          <div className="flex justify-between text-xs mb-1">
            <label htmlFor="wi-dem" className="text-slate-300">Demand Surge Shock</label>
            <span className="font-mono text-rose-300">+{demandShockPct}%</span>
          </div>
          <input id="wi-dem" type="range" className="nx-slider" min={0} max={80} step={5} value={demandShockPct} onChange={(e) => setDemandShockPct(Number(e.target.value))} />
        </div>
        <div>
          <div className="flex justify-between text-xs mb-1">
            <label htmlFor="wi-lt" className="text-slate-300">Supplier Lead-Time Delay</label>
            <span className="font-mono text-amber-300">+{leadDelayDays} days</span>
          </div>
          <input id="wi-lt" type="range" className="nx-slider" min={0} max={5} step={1} value={leadDelayDays} onChange={(e) => setLeadDelayDays(Number(e.target.value))} />
        </div>
        <div className="bg-[#060B17] rounded-lg p-3 border border-slate-800 text-xs font-mono">
          <div className="text-slate-400">High-Risk SKUs (≥65%)</div>
          <div className="text-base font-bold mt-0.5 tabular-nums">
            <span className="text-cyan-300">{shock.baseHigh}</span>
            <span className="text-slate-500 mx-2">→</span>
            <span className="text-rose-400">{shock.shockHigh}</span>
            <span className="text-slate-400 font-normal ml-1">/ 18 SKUs</span>
          </div>
        </div>
      </div>

      <DualVizPanel
        title="Portfolio Stockout Risk Shift — 2D Bar Comparison & 3D Stress Space"
        subtitle="Toggle 3D View to see how demand surges and lead-time delays push SKUs across the 3D stockout risk plane."
        render2D={() => (
          <PlotlyChart
            data={shock.traces}
            layout={{ barmode: 'group', title: { text: '2D Portfolio Stockout Risk Shift Under Supply & Demand Stress' }, yaxis: { title: 'RF Stockout Probability (%)', range: [0, 105] } }}
            height={400}
            ariaLabel="What-if portfolio risk shift bar chart"
          />
        )}
        scene3D={{
          variant: 'pnd-stockout-surface',
          title: `3D Shocked FMCG Portfolio Space (+${demandShockPct}% Demand, +${leadDelayDays}d Lead Time)`,
          pndRecords: shock.shockedRecords,
          height: 400,
        }}
      />
    </div>
  );
};
