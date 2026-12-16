import React, { useEffect, useMemo, useState } from 'react';
import type { PlotlyTrace } from 'plotly.js-dist-min';
import { Play, Pause, RotateCcw, SkipForward, SkipBack } from 'lucide-react';
import { PlotlyChart } from './PlotlyChart';
import { MathTex } from './MathTex';
import { makeBlobs, makeMoons } from '../lib/datasets';
import { fitRandomForest, predictRandomForestPoint } from '../algorithms/random-forest/engine';
import { fitDecisionTree, predictTreePoint } from '../algorithms/decision-tree/engine';
import { runKMeans } from '../algorithms/kmeans/engine';
import { fitSVM } from '../algorithms/svm/engine';
import { fitPCA } from '../algorithms/pca/engine';
import { CB_PALETTE } from '../lib/plotlyTheme';

type AnimId = 'rf' | 'tree' | 'kmeans' | 'gd' | 'svm' | 'pca';

const ANIM_LIST: Array<{ id: AnimId; num: string; title: string; formula: string }> = [
  { id: 'rf', num: '01', title: 'Random Forest Tree Construction', formula: String.raw`\hat{P}_t(y=1\mid \mathbf{x}) = \frac{1}{t}\sum_{b=1}^{t} h_b(\mathbf{x})` },
  { id: 'tree', num: '02', title: 'Decision Tree Recursive Splitting', formula: String.raw`\Delta G_t = G(S) - \frac{|S_L|}{|S|}G(S_L) - \frac{|S_R|}{|S|}G(S_R)` },
  { id: 'kmeans', num: '03', title: 'K-Means Lloyd Iterations', formula: String.raw`\boldsymbol{\mu}_k^{(t)} = \frac{1}{|C_k^{(t)}|}\sum_{\mathbf{x}_i\in C_k^{(t)}}\mathbf{x}_i` },
  { id: 'gd', num: '04', title: 'Gradient Descent Optimization', formula: String.raw`\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta \nabla \mathcal{L}(\mathbf{w}^{(t)})` },
  { id: 'svm', num: '05', title: 'SVM SMO Dual Optimization', formula: String.raw`\max_{\boldsymbol{\alpha}} \sum_i \alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j K(\mathbf{x}_i,\mathbf{x}_j)` },
  { id: 'pca', num: '06', title: 'PCA Axis Rotation & Projection', formula: String.raw`\mathbf{Z}(\theta) = \tilde{\mathbf{X}}\mathbf{R}(\theta) \;\longrightarrow\; \tilde{\mathbf{X}}\mathbf{v}_1` },
];

export const AlgorithmAnimationLab: React.FC = () => {
  const [active, setActive] = useState<AnimId>('rf');
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);

  // Precompute genuine step histories from real algorithm engines
  const precomputed = useMemo(() => {
    const moons = makeMoons(100, 0.22, 461);
    const rf = fitRandomForest(moons.X, moons.y, { nTrees: 20, maxDepth: 4, bootstrap: true, seed: 461 });
    const tree = fitDecisionTree(moons.X, moons.y, { maxDepth: 4, criterion: 'gini', seed: 461 });
    const blobs = makeBlobs(95, 3, 0.72, 461);
    const km = runKMeans(blobs.X, 3, { maxIter: 18, seed: 461 });
    const svmBlobs = makeBlobs(70, 2, 0.88, 461);
    const svm = fitSVM(svmBlobs.X, svmBlobs.y, { C: 1.5, kernel: 'linear', maxPasses: 15, seed: 461 });

    // GD trajectory
    const gdPath: Array<{ x: number; y: number; loss: number }> = [];
    let gx = 2.6;
    let gy = 2.0;
    for (let t = 0; t <= 16; t++) {
      gdPath.push({ x: gx, y: gy, loss: 0.45 * gx * gx + 1.15 * gy * gy });
      gx -= 0.22 * (0.9 * gx);
      gy -= 0.22 * (2.3 * gy);
    }

    // PCA 2D correlated data
    const pcaData = makeBlobs(70, 1, 1.0, 461).X.map(([u, v]) => [1.3 * u + 0.65 * v, 0.6 * u + 0.35 * v]);
    const pca = fitPCA(pcaData, 2, false);

    return { moons, rf, tree, blobs, km, svmBlobs, svm, gdPath, pcaData, pca };
  }, []);

  const maxStep = useMemo(() => {
    switch (active) {
      case 'rf': return precomputed.rf.trees.length - 1;
      case 'tree': return Math.max(1, precomputed.tree.splitEvents.length);
      case 'kmeans': return Math.max(1, precomputed.km.steps.length - 1);
      case 'gd': return precomputed.gdPath.length - 1;
      case 'svm': return Math.max(1, precomputed.svm.steps.length - 1);
      case 'pca': return 12;
    }
  }, [active, precomputed]);

  useEffect(() => {
    setStep(0);
    setPlaying(false);
  }, [active]);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setStep((prev) => {
        if (prev >= maxStep) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 650);
    return () => window.clearInterval(timer);
  }, [playing, maxStep]);

  const frame = useMemo(() => {
    const clamped = Math.min(step, maxStep);
    if (active === 'rf') {
      const treeCount = clamped + 1;
      const xs = Array.from({ length: 24 }, (_, i) => -1.5 + (4 * i) / 23);
      const ys = Array.from({ length: 24 }, (_, i) => -1.0 + (2.6 * i) / 23);
      const z = ys.map((yv) => xs.map((xv) => predictRandomForestPoint(precomputed.rf, [xv, yv], treeCount).voteFractions[1] ?? 0));
      const oobErr = precomputed.rf.oobErrorByTreeCount[clamped] ?? 0;
      const traces: PlotlyTrace[] = [
        { type: 'contour', x: xs, y: ys, z, colorscale: 'Viridis', opacity: 0.55, colorbar: { title: 'P(1)' } },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: precomputed.moons.X.filter((_, i) => precomputed.moons.y[i] === 0).map((p) => p[0]), y: precomputed.moons.X.filter((_, i) => precomputed.moons.y[i] === 0).map((p) => p[1]), marker: { color: '#22D3EE', size: 6 } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: precomputed.moons.X.filter((_, i) => precomputed.moons.y[i] === 1).map((p) => p[0]), y: precomputed.moons.X.filter((_, i) => precomputed.moons.y[i] === 1).map((p) => p[1]), marker: { color: '#F59E0B', symbol: 'diamond', size: 6 } },
      ];
      return {
        traces,
        caption: `Ensemble size B = ${treeCount}/${precomputed.rf.trees.length} trees · Cumulative OOB Accuracy = ${((1 - oobErr) * 100).toFixed(1)}%.`,
      };
    }

    if (active === 'tree') {
      const allowed = new Set(precomputed.tree.splitEvents.slice(0, clamped).map((e) => e.nodeId));
      const xs = Array.from({ length: 26 }, (_, i) => -1.5 + (4 * i) / 25);
      const ys = Array.from({ length: 26 }, (_, i) => -1.0 + (2.6 * i) / 25);
      const z = ys.map((yv) => xs.map((xv) => predictTreePoint(precomputed.tree.root, [xv, yv], allowed)));
      const lastEvt = clamped > 0 ? precomputed.tree.splitEvents[clamped - 1] : null;
      const traces: PlotlyTrace[] = [
        { type: 'heatmap', x: xs, y: ys, z, colorscale: [[0, '#0c2340'], [1, '#311a4f']], showscale: false, opacity: 0.75 },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: precomputed.moons.X.filter((_, i) => precomputed.moons.y[i] === 0).map((p) => p[0]), y: precomputed.moons.X.filter((_, i) => precomputed.moons.y[i] === 0).map((p) => p[1]), marker: { color: '#22D3EE', size: 6 } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: precomputed.moons.X.filter((_, i) => precomputed.moons.y[i] === 1).map((p) => p[0]), y: precomputed.moons.X.filter((_, i) => precomputed.moons.y[i] === 1).map((p) => p[1]), marker: { color: '#F59E0B', symbol: 'diamond', size: 6 } },
      ];
      return {
        traces,
        caption: lastEvt
          ? `Split #${lastEvt.step}: feature x_${lastEvt.featureIndex + 1} <= ${lastEvt.threshold.toFixed(2)} (Gini gain = ${lastEvt.gain.toFixed(3)}, n=${lastEvt.sampleCount}).`
          : 'Step 0: Root node prior to first CART split (majority class everywhere).',
      };
    }

    if (active === 'kmeans') {
      const st = precomputed.km.steps[clamped];
      const traces: PlotlyTrace[] = [0, 1, 2].map((cid) => ({
        type: 'scatter',
        mode: 'markers',
        name: `Cluster ${cid + 1}`,
        x: precomputed.blobs.X.filter((_, i) => st.labels[i] === cid).map((p) => p[0]),
        y: precomputed.blobs.X.filter((_, i) => st.labels[i] === cid).map((p) => p[1]),
        marker: { color: CB_PALETTE[cid], size: 7 },
      }));
      traces.push({
        type: 'scatter',
        mode: 'markers',
        name: 'Centroids',
        x: st.centroids.map((c) => c[0]),
        y: st.centroids.map((c) => c[1]),
        marker: { color: '#FFFFFF', symbol: 'x', size: 13 },
      });
      return {
        traces,
        caption: `Iteration ${st.iteration} (${st.phase}) · Within-cluster inertia J = ${st.inertia.toFixed(2)}.`,
      };
    }

    if (active === 'gd') {
      const grid = Array.from({ length: 28 }, (_, i) => -3 + (6 * i) / 27);
      const z = grid.map((yv) => grid.map((xv) => 0.45 * xv * xv + 1.15 * yv * yv));
      const sub = precomputed.gdPath.slice(0, clamped + 1);
      const cur = sub[sub.length - 1];
      const traces: PlotlyTrace[] = [
        { type: 'contour', x: grid, y: grid, z, colorscale: 'Cividis', opacity: 0.45, showscale: false },
        { type: 'scatter', mode: 'lines+markers', name: 'Descent Path', x: sub.map((p) => p.x), y: sub.map((p) => p.y), line: { color: CB_PALETTE[0], width: 2.5 }, marker: { size: 7, color: CB_PALETTE[3] } },
      ];
      return {
        traces,
        caption: `Step ${clamped}: w=(${cur.x.toFixed(3)}, ${cur.y.toFixed(3)}) · Loss L(w)=${cur.loss.toFixed(4)}.`,
      };
    }

    if (active === 'svm') {
      const sub = precomputed.svm.steps.slice(0, clamped + 1);
      const cur = sub[sub.length - 1];
      const traces: PlotlyTrace[] = [
        { type: 'scatter', mode: 'lines+markers', name: 'SMO Dual Objective', x: sub.map((s) => s.step), y: sub.map((s) => s.dualObjective), line: { color: CB_PALETTE[0], width: 2.5 } },
        { type: 'scatter', mode: 'lines+markers', name: 'Support Vectors Count', x: sub.map((s) => s.step), y: sub.map((s) => s.supportCount), yaxis: 'y2', line: { color: CB_PALETTE[3], dash: 'dash', width: 2 } },
      ];
      return {
        traces,
        layout: { yaxis: { title: 'Dual Objective' }, yaxis2: { title: 'Support Vectors', overlaying: 'y', side: 'right' } },
        caption: `SMO Pass ${cur.step}: Dual Obj=${cur.dualObjective.toFixed(2)}, Active Support Vectors=${cur.supportCount}, KKT Satisfied=${(cur.kktSatisfiedRatio * 100).toFixed(1)}%.`,
      };
    }

    // PCA projection interpolation
    const t = clamped / maxStep;
    const meanX = precomputed.pcaData.reduce((s, p) => s + p[0], 0) / precomputed.pcaData.length;
    const meanY = precomputed.pcaData.reduce((s, p) => s + p[1], 0) / precomputed.pcaData.length;
    const pc1 = precomputed.pca.components[0];
    const interp = precomputed.pcaData.map(([x, y]) => {
      const cx = x - meanX;
      const cy = y - meanY;
      const dot = cx * pc1[0] + cy * pc1[1];
      const px = dot * pc1[0];
      const py = dot * pc1[1];
      return [cx * (1 - t) + px * t, cy * (1 - t) + py * t];
    });
    const traces: PlotlyTrace[] = [
      { type: 'scatter', mode: 'lines', name: 'PC1 Axis', x: [-4 * pc1[0], 4 * pc1[0]], y: [-4 * pc1[1], 4 * pc1[1]], line: { color: CB_PALETTE[3], width: 2.5, dash: 'dash' } },
      { type: 'scatter', mode: 'markers', name: 'Projected Samples', x: interp.map((p) => p[0]), y: interp.map((p) => p[1]), marker: { color: CB_PALETTE[0], size: 7 } },
    ];
    return {
      traces,
      layout: { xaxis: { range: [-4, 4], title: 'Centered x₁' }, yaxis: { range: [-4, 4], title: 'Centered x₂' } },
      caption: `Orthogonal projection progress ${(t * 100).toFixed(0)}% onto PC1 (retaining ${(precomputed.pca.explainedVarianceRatio[0] * 100).toFixed(1)}% of total variance).`,
    };
  }, [active, step, maxStep, precomputed]);

  const activeMeta = ANIM_LIST.find((a) => a.id === active) ?? ANIM_LIST[0];

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 13 · Step-by-Step Algorithmic Execution</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Algorithm Animation Laboratory</h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Inspect real iterative state transitions computed by NEXORA&apos;s TypeScript ML engines. Control execution frame-by-frame with Play, Pause, Reset, and Step Forward.
        </p>
      </header>

      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
        {ANIM_LIST.map((a) => (
          <button
            key={a.id}
            type="button"
            onClick={() => setActive(a.id)}
            className={`text-left px-3.5 py-2.5 rounded-lg border text-xs sm:text-sm transition-colors ${
              active === a.id
                ? 'bg-cyan-500/15 border-cyan-400 text-cyan-100 font-semibold'
                : 'bg-[#0B1326] border-slate-800 text-slate-300 hover:border-slate-600'
            }`}
          >
            <span className="font-mono text-cyan-400 mr-2">{a.num}</span>
            {a.title}
          </button>
        ))}
      </div>

      <div className="nx-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setPlaying((p) => !p)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-cyan-500 text-slate-950 text-xs font-bold hover:bg-cyan-400 transition-colors"
          >
            {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {playing ? 'Pause' : 'Play'}
          </button>
          <button
            type="button"
            onClick={() => { setPlaying(false); setStep((s) => Math.max(0, s - 1)); }}
            className="inline-flex items-center gap-1 px-3 py-2 rounded-lg border border-slate-700 text-xs text-slate-200 hover:border-cyan-400"
            aria-label="Step backward"
          >
            <SkipBack className="w-3.5 h-3.5" /> Back
          </button>
          <button
            type="button"
            onClick={() => { setPlaying(false); setStep((s) => Math.min(maxStep, s + 1)); }}
            className="inline-flex items-center gap-1 px-3 py-2 rounded-lg border border-slate-700 text-xs text-slate-200 hover:border-cyan-400"
            aria-label="Step forward"
          >
            <SkipForward className="w-3.5 h-3.5" /> Step Forward
          </button>
          <button
            type="button"
            onClick={() => { setPlaying(false); setStep(0); }}
            className="inline-flex items-center gap-1 px-3 py-2 rounded-lg border border-slate-700 text-xs text-slate-200 hover:border-cyan-400"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset
          </button>
        </div>

        <div className="flex items-center gap-3 min-w-[200px] flex-1 max-w-sm">
          <span className="text-xs font-mono text-cyan-300 tabular-nums shrink-0">
            Frame {step}/{maxStep}
          </span>
          <input
            type="range"
            className="nx-slider"
            min={0}
            max={maxStep}
            step={1}
            value={step}
            onChange={(e) => { setPlaying(false); setStep(Number(e.target.value)); }}
            aria-label="Animation step scrubber"
          />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-8">
          <PlotlyChart
            data={frame.traces}
            layout={{ title: { text: activeMeta.title }, ...(frame.layout ?? {}) }}
            height={420}
            ariaLabel={activeMeta.title}
            caption={frame.caption}
          />
        </div>
        <aside className="lg:col-span-4 nx-panel p-5 space-y-4">
          <h2 className="text-sm font-semibold text-slate-100">Stepwise Mathematical State</h2>
          <div className="p-3 rounded-lg bg-[#060B17] border border-slate-800">
            <MathTex tex={activeMeta.formula} block />
          </div>
          <p className="text-xs text-cyan-200 font-mono leading-relaxed bg-[#060B17] p-3 rounded border border-slate-800">
            {frame.caption}
          </p>
          <p className="text-xs text-slate-400 leading-relaxed">
            Every frame is produced directly from the deterministic TypeScript solver—not pre-recorded keyframes.
          </p>
        </aside>
      </div>
    </div>
  );
};
