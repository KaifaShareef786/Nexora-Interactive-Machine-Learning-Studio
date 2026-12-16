import React, { useMemo, useState } from 'react';
import type { PlotlyTrace } from 'plotly.js-dist-min';
import { Upload, Database, SlidersHorizontal, Play, Sparkles, CheckSquare } from 'lucide-react';
import { PlotlyChart } from './PlotlyChart';
import { DualVizPanel } from './DualVizPanel';
import type { CustomScatterPoint3D } from './InteractiveScene3D';
import { parseCSV } from '../lib/datasets';
import { PND_SYNTHETIC_SKUS } from '../data/nexoraData';
import { fitRandomForest, predictRandomForestPoint } from '../algorithms/random-forest/engine';
import { fitDecisionTree, predictTreePoint } from '../algorithms/decision-tree/engine';
import { fitLogisticRegression, predictLogisticProba } from '../algorithms/logistic-regression/engine';
import { standardizeMatrix } from '../lib/linalg';
import { trainTestSplit } from '../lib/rng';
import { binaryClassificationMetrics, confusionMatrix } from '../lib/metrics';
import { CB_PALETTE } from '../lib/plotlyTheme';

type ScalingMode = 'raw' | 'minmax' | 'zscore';
type WorkspaceModelType = 'random-forest' | 'decision-tree' | 'logistic';

const DEFAULT_CSV_TEXT = [
  'sku_id,category,avg_daily_demand,demand_std,current_stock,in_transit_stock,lead_time_days,supplier_reliability,stockout_risk_label',
  ...PND_SYNTHETIC_SKUS.map(
    (s) =>
      `${s.sku_id},${s.category},${s.avg_daily_demand},${s.demand_std},${s.current_stock},${s.in_transit_stock},${s.lead_time_days},${s.supplier_reliability},${s.stockout_risk_label}`
  ),
].join('\n');

export const DataScienceLab: React.FC = () => {
  const [fileName, setFileName] = useState('synthetic-demo-data.csv (Bundled)');
  const [csvText, setCsvText] = useState(DEFAULT_CSV_TEXT);
  const [imputeMode, setImputeMode] = useState<'mean' | 'median'>('median');
  const [scalingMode, setScalingMode] = useState<ScalingMode>('zscore');
  const [testRatio, setTestRatio] = useState(0.25);
  const [selectedCol, setSelectedCol] = useState<string>('current_stock');

  // Interactive ML Training Workspace State
  const [targetCol, setTargetCol] = useState<string>('stockout_risk_label');
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([
    'avg_daily_demand',
    'demand_std',
    'current_stock',
    'lead_time_days',
    'supplier_reliability',
  ]);
  const [modelType, setModelType] = useState<WorkspaceModelType>('random-forest');
  const [customInput, setCustomInput] = useState<Record<string, number>>({});

  const parsed = useMemo(() => {
    const raw = parseCSV(csvText);
    const headers = raw.headers;
    const rows = raw.rows;

    const colStats = headers.map((header, colIdx) => {
      const nums: number[] = [];
      let missing = 0;
      for (const r of rows) {
        const cell = (r[colIdx] ?? '').trim();
        if (!cell || cell.toLowerCase() === 'na' || cell.toLowerCase() === 'null') {
          missing++;
        } else {
          const v = Number(cell);
          if (Number.isFinite(v)) nums.push(v);
        }
      }
      const isNumeric = nums.length >= Math.max(1, Math.floor((rows.length - missing) * 0.7));
      const mean = nums.length ? nums.reduce((a, b) => a + b, 0) / nums.length : 0;
      const sorted = [...nums].sort((a, b) => a - b);
      const median = sorted.length ? sorted[Math.floor(sorted.length / 2)] : 0;
      const q1 = sorted.length ? sorted[Math.floor(sorted.length * 0.25)] : 0;
      const q3 = sorted.length ? sorted[Math.floor(sorted.length * 0.75)] : 0;
      const iqr = q3 - q1;
      const outliers = isNumeric ? nums.filter((v) => v < q1 - 1.5 * iqr || v > q3 + 1.5 * iqr).length : 0;
      const std = nums.length ? Math.sqrt(nums.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, nums.length)) : 1;
      return {
        header,
        colIdx,
        isNumeric,
        missing,
        mean,
        median,
        std: std || 1,
        min: sorted[0] ?? 0,
        max: sorted[sorted.length - 1] ?? 0,
        outliers,
        values: nums,
      };
    });

    const numericCols = colStats.filter((c) => c.isNumeric);
    const activeCol = numericCols.find((c) => c.header === selectedCol) ?? numericCols[0];
    const resolvedTarget = numericCols.find((c) => c.header === targetCol) ?? numericCols[numericCols.length - 1];
    const candidateFeatures = numericCols.filter((c) => c.header !== resolvedTarget?.header);
    const activeFeatures = candidateFeatures.filter((c) => selectedFeatures.includes(c.header));
    const effectiveFeatures = activeFeatures.length > 0 ? activeFeatures : candidateFeatures.slice(0, 4);

    const scaledValues = activeCol
      ? activeCol.values.map((v) => {
          if (scalingMode === 'minmax') {
            const span = activeCol.max - activeCol.min || 1;
            return (v - activeCol.min) / span;
          }
          if (scalingMode === 'zscore') {
            return (v - activeCol.mean) / activeCol.std;
          }
          return v;
        })
      : [];

    const histTraces: PlotlyTrace[] = activeCol
      ? [{ type: 'histogram', name: `${activeCol.header} (${scalingMode})`, x: scaledValues, marker: { color: CB_PALETTE[0] }, nbinsx: 12 }]
      : [];

    const boxTraces: PlotlyTrace[] = activeCol
      ? [{ type: 'box', name: activeCol.header, y: activeCol.values, boxpoints: 'all', marker: { color: CB_PALETTE[1] } }]
      : [];

    // Build clean imputed numeric matrix for 3D scatter & live training
    const X: number[][] = [];
    const yBin: number[] = [];
    const targetMedian = resolvedTarget?.median ?? 0.5;
    const isBinaryTarget =
      resolvedTarget !== undefined &&
      resolvedTarget.values.every((v) => v === 0 || v === 1);

    const scatter3D: CustomScatterPoint3D[] = [];
    const f0 = effectiveFeatures[0];
    const f1 = effectiveFeatures[1] ?? f0;
    const f2 = effectiveFeatures[2] ?? f1;

    rows.forEach((row, rIdx) => {
      if (!resolvedTarget || effectiveFeatures.length === 0) return;
      const vec = effectiveFeatures.map((col) => {
        const rawNum = Number((row[col.colIdx] ?? '').trim());
        return Number.isFinite(rawNum) ? rawNum : imputeMode === 'median' ? col.median : col.mean;
      });
      const rawTarget = Number((row[resolvedTarget.colIdx] ?? '').trim());
      const tVal = Number.isFinite(rawTarget) ? rawTarget : resolvedTarget.median;
      const cls = isBinaryTarget ? (tVal >= 0.5 ? 1 : 0) : tVal >= targetMedian ? 1 : 0;
      X.push(vec);
      yBin.push(cls);

      if (f0 && f1 && f2) {
        const getNum = (col: typeof f0) => {
          const n = Number((row[col.colIdx] ?? '').trim());
          return Number.isFinite(n) ? n : col.median;
        };
        scatter3D.push({
          x: getNum(f0),
          y: getNum(f1),
          z: getNum(f2),
          label: `${row[0] ?? `Row ${rIdx + 1}`} (Target=${cls})`,
          classId: cls,
        });
      }
    });

    return {
      headers,
      rows,
      colStats,
      numericCols,
      activeCol,
      resolvedTarget,
      candidateFeatures,
      effectiveFeatures,
      histTraces,
      boxTraces,
      X,
      yBin,
      scatter3D,
      axes3D: [f0?.header ?? 'X', f1?.header ?? 'Y', f2?.header ?? 'Z'] as [string, string, string],
    };
  }, [csvText, selectedCol, scalingMode, targetCol, selectedFeatures, imputeMode]);

  // Live in-browser model training on uploaded / loaded CSV
  const trained = useMemo(() => {
    if (parsed.X.length < 6 || parsed.effectiveFeatures.length === 0) return null;
    const { trainIdx, testIdx } = trainTestSplit(parsed.X.length, testRatio, 461);
    const std = standardizeMatrix(parsed.X);
    const XTrRaw = trainIdx.map((i) => parsed.X[i]);
    const XTeRaw = testIdx.map((i) => parsed.X[i]);
    const XTrStd = trainIdx.map((i) => std.XScaled[i]);
    const XTeStd = testIdx.map((i) => std.XScaled[i]);
    const yTr = trainIdx.map((i) => parsed.yBin[i]);
    const yTe = testIdx.map((i) => parsed.yBin[i]);

    const queryRaw = parsed.effectiveFeatures.map((col) => customInput[col.header] ?? col.median);
    const queryStd = queryRaw.map((v, idx) => (v - std.means[idx]) / (std.stds[idx] || 1));

    let teProbs: number[] = [];
    let queryProb = 0.5;
    if (modelType === 'random-forest') {
      const rf = fitRandomForest(XTrRaw, yTr, { nTrees: 30, maxDepth: 5, seed: 461 });
      teProbs = XTeRaw.map((r) => predictRandomForestPoint(rf, r).voteFractions[1] ?? 0);
      queryProb = predictRandomForestPoint(rf, queryRaw).voteFractions[1] ?? 0;
    } else if (modelType === 'decision-tree') {
      const dt = fitDecisionTree(XTrRaw, yTr, { maxDepth: 5, seed: 461 });
      teProbs = XTeRaw.map((r) => predictTreePoint(dt.root, r));
      queryProb = predictTreePoint(dt.root, queryRaw);
    } else {
      const lr = fitLogisticRegression(XTrStd, yTr, { learningRate: 0.25, iterations: 140, l2Lambda: 0.05 });
      teProbs = predictLogisticProba(XTeStd, lr.weights, lr.bias);
      queryProb = predictLogisticProba([queryStd], lr.weights, lr.bias)[0] ?? 0.5;
    }

    const preds = teProbs.map((p) => (p >= 0.5 ? 1 : 0));
    const metrics = binaryClassificationMetrics(yTe, preds);
    const cm = confusionMatrix(yTe, preds, 2);
    return { metrics, cm, queryProb, queryPred: queryProb >= 0.5 ? 1 : 0, trainN: XTrRaw.length, testN: XTeRaw.length };
  }, [parsed, testRatio, modelType, customInput]);

  const toggleFeature = (header: string) => {
    setSelectedFeatures((prev) =>
      prev.includes(header) ? (prev.length > 1 ? prev.filter((f) => f !== header) : prev) : [...prev, header]
    );
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setFileName(file.name);
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setCsvText(reader.result);
        setCustomInput({});
      }
    };
    reader.readAsText(file);
  };

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 17 · End-to-End Interactive Data Science Workspace (2D + 3D)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Interactive Data Science Lab, CSV Trainer &amp; Live Predictor</h1>
        <p className="text-sm text-slate-300 max-w-4xl">
          Upload any local CSV file in your browser (100% client-side), inspect missing values &amp; IQR outliers, select features and target, explore distributions in 2D and 3D, train a live ML model, and run real-time custom predictions.
        </p>
      </header>

      {/* Upload & Pipeline Controls */}
      <div className="nx-panel p-5 grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
        <div className="lg:col-span-4 space-y-2">
          <div className="text-xs font-semibold text-slate-200 flex items-center gap-2">
            <Database className="w-4 h-4 text-cyan-400" /> Active CSV: <span className="font-mono text-cyan-300 truncate">{fileName}</span>
          </div>
          <div className="flex flex-wrap gap-2">
            <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500 text-slate-950 text-xs font-bold cursor-pointer hover:bg-cyan-400">
              <Upload className="w-3.5 h-3.5" /> Upload CSV
              <input type="file" accept=".csv,text/csv" onChange={handleFileUpload} className="hidden" />
            </label>
            <button
              type="button"
              onClick={() => { setFileName('synthetic-demo-data.csv (Bundled)'); setCsvText(DEFAULT_CSV_TEXT); setCustomInput({}); }}
              className="px-3 py-1.5 rounded-lg border border-slate-700 text-xs text-slate-300 hover:border-cyan-400"
            >
              Load Bundled PND Demo
            </button>
          </div>
        </div>

        <div className="lg:col-span-3 space-y-1.5">
          <label htmlFor="ds-col" className="text-xs text-slate-300 block">Inspect Numeric Column</label>
          <select
            id="ds-col"
            value={parsed.activeCol?.header ?? ''}
            onChange={(e) => setSelectedCol(e.target.value)}
            className="w-full rounded-lg bg-[#060B17] border border-slate-700 px-3 py-1.5 text-xs text-slate-100"
          >
            {parsed.numericCols.map((c) => (
              <option key={c.header} value={c.header}>{c.header}</option>
            ))}
          </select>
        </div>

        <div className="lg:col-span-3 space-y-1.5">
          <div className="text-xs text-slate-300 flex items-center gap-1.5">
            <SlidersHorizontal className="w-3.5 h-3.5 text-violet-400" /> Feature Scaling
          </div>
          <div className="flex gap-1">
            {(['raw', 'minmax', 'zscore'] as ScalingMode[]).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setScalingMode(mode)}
                className={`flex-1 py-1.5 rounded text-[11px] font-medium border ${scalingMode === mode ? 'bg-cyan-500/20 border-cyan-400 text-cyan-100' : 'bg-[#060B17] border-slate-800 text-slate-400'}`}
              >
                {mode === 'raw' ? 'Raw' : mode === 'minmax' ? 'Min-Max' : 'Z-Score'}
              </button>
            ))}
          </div>
        </div>

        <div className="lg:col-span-2 space-y-1">
          <div className="flex justify-between text-xs">
            <label htmlFor="ds-split" className="text-slate-300">Test Split</label>
            <span className="font-mono text-cyan-300">{Math.round(testRatio * 100)}%</span>
          </div>
          <input id="ds-split" type="range" className="nx-slider" min={0.15} max={0.4} step={0.05} value={testRatio} onChange={(e) => setTestRatio(Number(e.target.value))} />
          <div className="text-[11px] font-mono text-slate-400">
            Train {trained?.trainN ?? 0} / Test {trained?.testN ?? 0}
          </div>
        </div>
      </div>

      {/* Dual 2D + 3D Dataset Visualization */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <DualVizPanel
          title={`Scaled Distribution (${scalingMode.toUpperCase()}) & 3D Feature Space`}
          subtitle={`Toggle 3D View to explore [${parsed.axes3D.join(' × ')}] colored by target class.`}
          render2D={() => (
            <PlotlyChart
              data={parsed.histTraces}
              layout={{ title: { text: `2D Histogram after ${scalingMode.toUpperCase()} Scaling` }, xaxis: { title: parsed.activeCol?.header ?? 'Value' }, yaxis: { title: 'Frequency' } }}
              height={320}
              ariaLabel="Scaled feature histogram"
            />
          )}
          scene3D={{
            variant: 'custom-scatter-3d',
            title: '3D Uploaded/Active CSV Feature Cloud',
            customPoints: parsed.scatter3D,
            axisLabels: parsed.axes3D,
            height: 320,
          }}
        />
        <DualVizPanel
          title={`Outlier Boxplot (${parsed.activeCol?.outliers ?? 0} IQR Outliers) & 3D Confusion Towers`}
          subtitle="Toggle 3D View to inspect the live holdout confusion matrix of your trained workspace model."
          render2D={() => (
            <PlotlyChart
              data={parsed.boxTraces}
              layout={{ title: { text: `2D IQR Outlier Detection Boxplot` }, yaxis: { title: parsed.activeCol?.header ?? 'Value' } }}
              height={320}
              ariaLabel="Outlier detection boxplot"
            />
          )}
          scene3D={{
            variant: 'confusion-3d',
            title: '3D Holdout Confusion Matrix Towers',
            confusionCounts: trained
              ? { tn: trained.cm[0]?.[0] ?? 0, fp: trained.cm[0]?.[1] ?? 0, fn: trained.cm[1]?.[0] ?? 0, tp: trained.cm[1]?.[1] ?? 0 }
              : { tn: 5, fp: 1, fn: 1, tp: 5 },
            height: 320,
          }}
        />
      </div>

      {/* LIVE WORKSPACE MODEL TRAINING, FEATURE SELECTION & PREDICTION INTERFACE */}
      <div className="nx-panel p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2">
            <Play className="w-4 h-4 text-cyan-400" />
            <h2 className="text-base font-bold text-slate-100">Live In-Browser Model Training, Feature Selection &amp; Prediction</h2>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-slate-400">Algorithm:</span>
            {[
              { id: 'random-forest', label: 'Random Forest' },
              { id: 'decision-tree', label: 'Decision Tree' },
              { id: 'logistic', label: 'Logistic Regression' },
            ].map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setModelType(m.id as WorkspaceModelType)}
                className={`px-2.5 py-1 rounded border text-xs font-medium ${modelType === m.id ? 'bg-cyan-500/20 border-cyan-400 text-cyan-100' : 'bg-[#060B17] border-slate-800 text-slate-400'}`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Feature & Target Selection */}
          <div className="lg:col-span-5 space-y-3">
            <div>
              <label htmlFor="ws-target" className="text-xs text-slate-300 block mb-1">Target Column (Binary or Median-Binarized)</label>
              <select
                id="ws-target"
                value={parsed.resolvedTarget?.header ?? ''}
                onChange={(e) => setTargetCol(e.target.value)}
                className="w-full rounded-lg bg-[#060B17] border border-slate-700 px-3 py-1.5 text-xs text-slate-100"
              >
                {parsed.numericCols.map((c) => (
                  <option key={c.header} value={c.header}>{c.header}</option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <div className="text-xs text-slate-300 flex items-center gap-1.5">
                <CheckSquare className="w-3.5 h-3.5 text-cyan-400" /> Select Input Features ({parsed.effectiveFeatures.length} active)
              </div>
              <div className="flex flex-wrap gap-1.5">
                {parsed.candidateFeatures.map((col) => {
                  const checked = parsed.effectiveFeatures.some((f) => f.header === col.header);
                  return (
                    <button
                      key={col.header}
                      type="button"
                      onClick={() => toggleFeature(col.header)}
                      className={`px-2.5 py-1 rounded text-[11px] font-mono border transition-colors ${
                        checked
                          ? 'bg-cyan-500/20 border-cyan-400/70 text-cyan-100'
                          : 'bg-[#060B17] border-slate-800 text-slate-400 hover:border-slate-600'
                      }`}
                    >
                      {checked ? '✓ ' : '+ '}
                      {col.header}
                    </button>
                  );
                })}
              </div>
            </div>

            {trained && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 text-center font-mono">
                <div className="bg-[#060B17] rounded-lg p-2.5 border border-slate-800">
                  <div className="text-[10px] text-slate-400">Holdout Acc</div>
                  <div className="text-sm font-bold text-cyan-300">{(trained.metrics.accuracy * 100).toFixed(1)}%</div>
                </div>
                <div className="bg-[#060B17] rounded-lg p-2.5 border border-slate-800">
                  <div className="text-[10px] text-slate-400">Precision</div>
                  <div className="text-sm font-bold text-blue-300">{(trained.metrics.precision * 100).toFixed(1)}%</div>
                </div>
                <div className="bg-[#060B17] rounded-lg p-2.5 border border-slate-800">
                  <div className="text-[10px] text-slate-400">Recall</div>
                  <div className="text-sm font-bold text-violet-300">{(trained.metrics.recall * 100).toFixed(1)}%</div>
                </div>
                <div className="bg-[#060B17] rounded-lg p-2.5 border border-slate-800">
                  <div className="text-[10px] text-slate-400">F1-Score</div>
                  <div className="text-sm font-bold text-emerald-300">{(trained.metrics.f1 * 100).toFixed(1)}%</div>
                </div>
              </div>
            )}
          </div>

          {/* Live Custom Prediction Form */}
          <div className="lg:col-span-7 bg-[#060B17] rounded-xl border border-slate-800 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-violet-200">
                <Sparkles className="w-4 h-4 text-violet-400" /> Live Inference on Custom Feature Vector
              </div>
              {trained && (
                <div className={`px-3 py-1 rounded-full text-xs font-mono font-bold border ${trained.queryPred === 1 ? 'bg-rose-500/20 border-rose-400/60 text-rose-200' : 'bg-emerald-500/20 border-emerald-400/60 text-emerald-200'}`}>
                  Predicted Class: {trained.queryPred} · P(1) = {(trained.queryProb * 100).toFixed(1)}%
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
              {parsed.effectiveFeatures.slice(0, 6).map((col) => {
                const val = customInput[col.header] ?? col.median;
                return (
                  <div key={col.header} className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <label htmlFor={`pred-${col.header}`} className="font-mono text-slate-300 truncate">{col.header}</label>
                      <span className="font-mono text-cyan-300">{val.toFixed(2)}</span>
                    </div>
                    <input
                      id={`pred-${col.header}`}
                      type="range"
                      className="nx-slider"
                      min={col.min}
                      max={col.max === col.min ? col.min + 1 : col.max}
                      step={(col.max - col.min) / 40 || 0.1}
                      value={val}
                      onChange={(e) => setCustomInput((prev) => ({ ...prev, [col.header]: Number(e.target.value) }))}
                    />
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Column Profiling + Imputation Summary */}
      <div className="nx-panel overflow-hidden">
        <div className="px-5 py-3 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-100">Column Diagnostics ({parsed.rows.length} rows × {parsed.headers.length} columns)</h2>
          <div className="flex items-center gap-2 text-xs">
            <span className="text-slate-400">Imputation Strategy:</span>
            {(['median', 'mean'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setImputeMode(m)}
                className={`px-2.5 py-1 rounded border text-[11px] ${imputeMode === m ? 'bg-cyan-500/20 border-cyan-400 text-cyan-100' : 'bg-[#060B17] border-slate-800 text-slate-400'}`}
              >
                {m.toUpperCase()}
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="bg-[#081022] text-slate-400 font-mono uppercase text-[11px] border-b border-slate-800">
              <tr>
                <th className="px-4 py-2.5">Column</th>
                <th className="px-4 py-2.5">Type</th>
                <th className="px-4 py-2.5 text-right">Missing</th>
                <th className="px-4 py-2.5 text-right">IQR Outliers</th>
                <th className="px-4 py-2.5 text-right">Impute Fill ({imputeMode})</th>
                <th className="px-4 py-2.5 text-right">Range [min, max]</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {parsed.colStats.map((c) => (
                <tr key={c.header} className="hover:bg-slate-800/30">
                  <td className="px-4 py-2 font-mono text-cyan-300">{c.header}</td>
                  <td className="px-4 py-2 text-slate-300">{c.isNumeric ? 'Numeric' : 'Categorical'}</td>
                  <td className="px-4 py-2 text-right font-mono">{c.missing}</td>
                  <td className="px-4 py-2 text-right font-mono">{c.isNumeric ? c.outliers : '—'}</td>
                  <td className="px-4 py-2 text-right font-mono text-violet-300">
                    {c.isNumeric ? (imputeMode === 'median' ? c.median : c.mean).toFixed(2) : 'Mode'}
                  </td>
                  <td className="px-4 py-2 text-right font-mono text-slate-400">
                    {c.isNumeric ? `[${c.min.toFixed(1)}, ${c.max.toFixed(1)}]` : 'Text'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Live CSV Preview (first 8 rows) */}
      <div className="nx-panel overflow-hidden">
        <div className="px-5 py-3 border-b border-slate-800 text-sm font-semibold text-slate-100">
          Dataset Preview (First {Math.min(8, parsed.rows.length)} Rows)
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs tabular-nums">
            <thead className="bg-[#081022] text-slate-400 font-mono text-[11px] border-b border-slate-800">
              <tr>
                {parsed.headers.map((h) => (
                  <th key={h} className="px-3 py-2 whitespace-nowrap">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {parsed.rows.slice(0, 8).map((row, rIdx) => (
                <tr key={rIdx}>
                  {parsed.headers.map((_, cIdx) => (
                    <td key={cIdx} className="px-3 py-2 text-slate-300 whitespace-nowrap font-mono">{row[cIdx] ?? ''}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
