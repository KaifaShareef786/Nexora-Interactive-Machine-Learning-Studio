import React, { useMemo, useState } from 'react';
import type { PlotlyTrace } from 'plotly.js-dist-min';
import { MathTex } from './MathTex';
import { PlotlyChart } from './PlotlyChart';
import { DualVizPanel } from './DualVizPanel';
import { makeLinearRegressionData, makeBlobs } from '../lib/datasets';
import { fitLinearNormalEquation, predictLinear } from '../algorithms/linear-regression/engine';
import { kFoldSplit, SeededRNG, trainTestSplit } from '../lib/rng';
import { mseScore } from '../lib/metrics';
import { CB_PALETTE } from '../lib/plotlyTheme';

/* =========================================================================
   SECTION 2: INTRODUCTION TO AI, MACHINE LEARNING & DEEP LEARNING (2D + 3D)
   ========================================================================= */
export const MLIntroPage: React.FC = () => {
  const [slope, setSlope] = useState(1.8);
  const [intercept, setIntercept] = useState(0.4);
  const [noise, setNoise] = useState(0.7);

  const demo = useMemo(() => {
    const ds = makeLinearRegressionData(45, noise, 461, '1d-linear');
    const xs = ds.X.map((r) => r[0]);
    const yHatManual = xs.map((x) => intercept + slope * x);
    const manualMse = xs.reduce((s, _, i) => s + (ds.y[i] - yHatManual[i]) ** 2, 0) / xs.length;
    const ols = fitLinearNormalEquation(ds.X, ds.y, 1, 0);
    const xLine = [-3, 3];
    const traces: PlotlyTrace[] = [
      { type: 'scatter', mode: 'markers', name: 'Observed Samples', x: xs, y: ds.y, marker: { color: CB_PALETTE[0], size: 7 } },
      { type: 'scatter', mode: 'lines', name: `Your Hypothesis (MSE=${manualMse.toFixed(2)})`, x: xLine, y: xLine.map((x) => intercept + slope * x), line: { color: CB_PALETTE[3], width: 2.5 } },
      { type: 'scatter', mode: 'lines', name: `Optimal ERM Fit (MSE=${ols.mse.toFixed(2)})`, x: xLine, y: xLine.map((x) => ols.weights[0] + ols.weights[1] * x), line: { color: CB_PALETTE[2], width: 2.5, dash: 'dash' } },
    ];
    return { traces, manualMse, optMse: ols.mse, optSlope: ols.weights[1], optIntercept: ols.weights[0] };
  }, [slope, intercept, noise]);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 02 · Academic Learning Center (2D + 3D Interactive)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">AI vs Machine Learning vs Deep Learning</h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          How statistical learning replaces hard-coded rules with empirical risk minimization over data distributions, scaling from linear models to multi-layer neural networks.
        </p>
      </header>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {[
          {
            title: 'Artificial Intelligence (AI)',
            body: 'The umbrella discipline of building rational systems for perception, symbolic reasoning, search, planning, and autonomous decision-making.',
            apps: 'Autonomous routing, symbolic theorem solvers, clinical decision support.',
          },
          {
            title: 'Machine Learning (ML)',
            body: 'Statistical subset of AI optimizing an explicit objective over structured features to generalize to unseen data without hard-coded heuristics.',
            apps: 'FMCG stockout forecasting (PND Random Forest), fraud triage, credit scoring.',
          },
          {
            title: 'Deep Learning (DL)',
            body: 'Representation-learning subset of ML stacking nonlinear neural layers trained via backpropagation to learn hierarchical features from raw signals.',
            apps: 'Computer vision, speech recognition, large language & multimodal models.',
          },
        ].map((card) => (
          <div key={card.title} className="nx-panel p-5 space-y-2">
            <h2 className="text-base font-semibold text-cyan-300">{card.title}</h2>
            <p className="text-xs text-slate-300 leading-relaxed">{card.body}</p>
            <div className="pt-2 border-t border-slate-800 text-[11px] text-slate-400">
              <span className="text-slate-200 font-medium">Real-world uses:</span> {card.apps}
            </div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7">
          <DualVizPanel
            title="Empirical Risk Minimization — 2D Hypothesis & 3D Regression Space"
            subtitle={`Manual MSE = ${demo.manualMse.toFixed(3)} vs Optimal OLS MSE = ${demo.optMse.toFixed(3)} · Switch to 3D for multivariable plane fitting.`}
            render2D={() => (
              <PlotlyChart
                data={demo.traces}
                layout={{ title: { text: '2D Hypothesis Fitting vs Optimal ERM' }, xaxis: { title: 'Input Feature x' }, yaxis: { title: 'Target y' } }}
                height={380}
                ariaLabel="Interactive hypothesis fitting chart"
              />
            )}
            scene3D={{
              variant: 'linear-regression',
              title: '3D Empirical Risk Minimization Plane',
              p1: Math.max(0, Math.min(1, (slope + 2) / 6)),
              p2: Math.max(0, Math.min(1, noise / 2)),
              height: 380,
            }}
          />
        </div>
        <div className="lg:col-span-5 space-y-4">
          <div className="nx-panel p-5 space-y-4">
            <h3 className="text-sm font-semibold text-slate-100">Tune Hypothesis f(x) = w₀ + w₁x</h3>
            <MathTex tex={String.raw`\hat{R}_n(f) = \frac{1}{n}\sum_{i=1}^{n}\ell\!\left(y_i, f(\mathbf{x}_i)\right)`} block />
            <div className="space-y-3">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="intro-w1" className="text-slate-300">Slope w₁</label>
                  <span className="font-mono text-cyan-300 tabular-nums">{slope.toFixed(2)}</span>
                </div>
                <input id="intro-w1" type="range" className="nx-slider" min={-2} max={4} step={0.1} value={slope} onChange={(e) => setSlope(Number(e.target.value))} />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="intro-w0" className="text-slate-300">Intercept w₀</label>
                  <span className="font-mono text-violet-300 tabular-nums">{intercept.toFixed(2)}</span>
                </div>
                <input id="intro-w0" type="range" className="nx-slider" min={-3} max={3} step={0.1} value={intercept} onChange={(e) => setIntercept(Number(e.target.value))} />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="intro-noise" className="text-slate-300">Irreducible Noise σ</label>
                  <span className="font-mono text-amber-300 tabular-nums">{noise.toFixed(2)}</span>
                </div>
                <input id="intro-noise" type="range" className="nx-slider" min={0.1} max={2.0} step={0.1} value={noise} onChange={(e) => setNoise(Number(e.target.value))} />
              </div>
            </div>
          </div>

          <div className="nx-panel p-5 space-y-2">
            <h3 className="text-sm font-semibold text-slate-100">Practical ML Workflow</h3>
            <ol className="text-xs text-slate-300 space-y-1.5 list-decimal pl-4">
              <li>Frame measurable target &amp; business risk (e.g., PND 7-day stockout probability).</li>
              <li>Audit data integrity, split train/validation/test before fitting scalers or encoders.</li>
              <li>Engineer domain ratios (<code className="text-cyan-300">days_cover</code>, <code className="text-cyan-300">demand_cv</code>) and select appropriate model family.</li>
              <li>Validate with Stratified k-Fold CV, OOB error, Precision/Recall/F1, and ROC-AUC.</li>
            </ol>
          </div>
        </div>
      </div>
    </div>
  );
};

/* =========================================================================
   SECTION 3: SUPERVISED, UNSUPERVISED & REINFORCEMENT LEARNING (2D + 3D)
   ========================================================================= */
export const MLParadigmsPage: React.FC = () => {
  const [gamma, setGamma] = useState(0.88);
  const [stepPenalty, setStepPenalty] = useState(-0.04);
  const [viIters, setViIters] = useState(12);

  const rlGrid = useMemo(() => {
    const rows = 4;
    const cols = 4;
    const goal = { r: 0, c: 3 };
    const hazard = { r: 1, c: 3 };
    const wall = { r: 1, c: 1 };
    let V = Array.from({ length: rows }, () => Array<number>(cols).fill(0));
    const dirs = [
      { dr: -1, dc: 0, arrow: '↑' },
      { dr: 1, dc: 0, arrow: '↓' },
      { dr: 0, dc: -1, arrow: '←' },
      { dr: 0, dc: 1, arrow: '→' },
    ];

    for (let iter = 0; iter < viIters; iter++) {
      const nextV = V.map((r) => [...r]);
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          if (r === goal.r && c === goal.c) {
            nextV[r][c] = 1.0;
            continue;
          }
          if (r === hazard.r && c === hazard.c) {
            nextV[r][c] = -1.0;
            continue;
          }
          if (r === wall.r && c === wall.c) {
            nextV[r][c] = 0;
            continue;
          }
          let best = -Infinity;
          for (const d of dirs) {
            const nr = Math.max(0, Math.min(rows - 1, r + d.dr));
            const nc = Math.max(0, Math.min(cols - 1, c + d.dc));
            const blocked = nr === wall.r && nc === wall.c;
            const tr = blocked ? r : nr;
            const tc = blocked ? c : nc;
            const val = stepPenalty + gamma * V[tr][tc];
            if (val > best) best = val;
          }
          nextV[r][c] = best;
        }
      }
      V = nextV;
    }

    const policy = V.map((row, r) =>
      row.map((_, c) => {
        if (r === goal.r && c === goal.c) return 'GOAL +1';
        if (r === hazard.r && c === hazard.c) return 'HAZARD -1';
        if (r === wall.r && c === wall.c) return 'WALL';
        let best = -Infinity;
        let bestArrow = '·';
        for (const d of dirs) {
          const nr = Math.max(0, Math.min(rows - 1, r + d.dr));
          const nc = Math.max(0, Math.min(cols - 1, c + d.dc));
          const blocked = nr === wall.r && nc === wall.c;
          const val = stepPenalty + gamma * V[blocked ? r : nr][blocked ? c : nc];
          if (val > best) {
            best = val;
            bestArrow = d.arrow;
          }
        }
        return bestArrow;
      })
    );
    return { V, policy };
  }, [gamma, stepPenalty, viIters]);

  const blobData = useMemo(() => makeBlobs(90, 3, 0.75, 461), []);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 03 · Academic Learning Center (2D + 3D Interactive)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Supervised, Unsupervised &amp; Reinforcement Learning</h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Compare labelled prediction (Classification &amp; Regression), unlabelled cluster discovery, and sequential Bellman value optimization in interactive 2D and 3D views.
        </p>
      </header>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="nx-panel p-5 space-y-2.5">
          <h2 className="text-base font-semibold text-cyan-300">Supervised Learning</h2>
          <p className="text-xs text-slate-300">Learns a mapping from labelled pairs <MathTex tex={String.raw`\{(\mathbf{x}_i, y_i)\}_{i=1}^n`} />. Classification predicts discrete classes; Regression predicts continuous values.</p>
          <MathTex tex={String.raw`\hat{f} = \arg\min_{f \in \mathcal{H}} \frac{1}{n}\sum_{i=1}^n \ell(y_i, f(\mathbf{x}_i))`} block />
          <p className="text-[11px] text-slate-400">Examples: PND Stockout Risk (Random Forest), credit scoring, house price estimation.</p>
        </div>
        <div className="nx-panel p-5 space-y-2.5">
          <h2 className="text-base font-semibold text-violet-300">Unsupervised Learning</h2>
          <p className="text-xs text-slate-300">Discovers latent clusters, low-dimensional manifolds, or variance axes from unlabelled observations <MathTex tex={String.raw`\{\mathbf{x}_i\}_{i=1}^n`} />.</p>
          <MathTex tex={String.raw`\min_{\{C_k, \boldsymbol{\mu}_k\}} \sum_{k=1}^K \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2`} block />
          <p className="text-[11px] text-slate-400">Examples: Retail SKU segmentation (K-Means), PCA compression, anomaly triage.</p>
        </div>
        <div className="nx-panel p-5 space-y-2.5">
          <h2 className="text-base font-semibold text-emerald-300">Reinforcement Learning</h2>
          <p className="text-xs text-slate-300">An agent interacts with an environment (MDP) selecting actions to maximize cumulative discounted return.</p>
          <MathTex tex={String.raw`V^*(s) = \max_{a \in \mathcal{A}} \left[R(s,a) + \gamma \sum_{s'} P(s'\mid s,a)V^*(s')\right]`} block />
          <p className="text-[11px] text-slate-400">Examples: Dynamic warehouse replenishment policies, robotics control, game playing.</p>
        </div>
      </div>

      {/* Dual 2D/3D Reinforcement Learning + Supervised/Unsupervised Comparison */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 space-y-4">
          <DualVizPanel
            title="Reinforcement Learning — 2D Policy Grid & 3D Value Terrain V*(s)"
            subtitle={`Bellman Value Iteration (γ=${gamma.toFixed(2)}, sweeps=${viIters}) · Toggle 3D to rotate the state-value elevation landscape.`}
            render2D={() => (
              <div className="space-y-4">
                <div className="grid grid-cols-4 gap-2 max-w-md mx-auto">
                  {rlGrid.V.map((row, r) =>
                    row.map((val, c) => {
                      const label = rlGrid.policy[r][c];
                      const isWall = label === 'WALL';
                      const isGoal = label.startsWith('GOAL');
                      const isHazard = label.startsWith('HAZARD');
                      const bg = isWall
                        ? 'bg-slate-800 border-slate-700 text-slate-500'
                        : isGoal
                          ? 'bg-emerald-500/20 border-emerald-400/60 text-emerald-200'
                          : isHazard
                            ? 'bg-rose-500/20 border-rose-400/60 text-rose-200'
                            : 'bg-[#081226] border-cyan-500/30 text-slate-100';
                      return (
                        <div key={`${r}-${c}`} className={`rounded-lg border p-3 text-center ${bg}`}>
                          <div className="text-base font-bold">{label}</div>
                          {!isWall && <div className="text-[11px] font-mono tabular-nums mt-1 text-slate-300">{val.toFixed(2)}</div>}
                        </div>
                      );
                    })
                  )}
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-2">
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <label htmlFor="rl-gamma" className="text-slate-300">Discount γ</label>
                      <span className="font-mono text-cyan-300">{gamma.toFixed(2)}</span>
                    </div>
                    <input id="rl-gamma" type="range" className="nx-slider" min={0.4} max={0.98} step={0.02} value={gamma} onChange={(e) => setGamma(Number(e.target.value))} />
                  </div>
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <label htmlFor="rl-pen" className="text-slate-300">Step Cost</label>
                      <span className="font-mono text-amber-300">{stepPenalty.toFixed(2)}</span>
                    </div>
                    <input id="rl-pen" type="range" className="nx-slider" min={-0.25} max={0} step={0.01} value={stepPenalty} onChange={(e) => setStepPenalty(Number(e.target.value))} />
                  </div>
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <label htmlFor="rl-iter" className="text-slate-300">Bellman Sweeps</label>
                      <span className="font-mono text-violet-300">{viIters}</span>
                    </div>
                    <input id="rl-iter" type="range" className="nx-slider" min={1} max={25} step={1} value={viIters} onChange={(e) => setViIters(Number(e.target.value))} />
                  </div>
                </div>
              </div>
            )}
            scene3D={{
              variant: 'rl-gridworld',
              title: '3D Bellman Value Function Terrain V*(s)',
              p1: (gamma - 0.4) / 0.58,
              p2: viIters / 25,
              height: 360,
            }}
          />
        </div>

        <div className="lg:col-span-5">
          <DualVizPanel
            title="Supervised vs Unsupervised — 2D & 3D Feature Space"
            subtitle="Toggle 3D View to rotate the multi-class decision space and separating surface."
            render2D={() => (
              <PlotlyChart
                data={[0, 1, 2].map((cls) => ({
                  type: 'scatter',
                  mode: 'markers',
                  name: `Class / Cluster ${cls}`,
                  x: blobData.X.filter((_, i) => blobData.y[i] === cls).map((p) => p[0]),
                  y: blobData.X.filter((_, i) => blobData.y[i] === cls).map((p) => p[1]),
                  marker: { color: CB_PALETTE[cls], size: 7 },
                }))}
                layout={{ title: { text: '2D Classification vs Cluster Structure' }, xaxis: { title: 'x₁' }, yaxis: { title: 'x₂' } }}
                height={360}
                ariaLabel="Multi-class scatter illustrating supervised vs unsupervised groupings"
              />
            )}
            scene3D={{
              variant: 'decision-space',
              title: '3D Supervised Decision Space',
              p1: 0.55,
              p2: 0.45,
              height: 360,
            }}
          />
        </div>
      </div>
    </div>
  );
};

/* =========================================================================
   SECTION 4: GENERALIZATION, OVERFITTING, BIAS-VARIANCE, CV, FEATURE ENG & TUNING
   ========================================================================= */
export const MLGeneralizationPage: React.FC = () => {
  const [degree, setDegree] = useState(3);
  const [noise, setNoise] = useState(0.35);
  const [kFolds, setKFolds] = useState(5);

  const study = useMemo(() => {
    const rng = new SeededRNG(461);
    const n = 54;
    const X: number[][] = [];
    const y: number[] = [];
    for (let i = 0; i < n; i++) {
      const x = -2.6 + (5.2 * i) / (n - 1);
      X.push([x]);
      y.push(Math.sin(1.2 * x) + 0.15 * x * x + rng.normal(0, noise));
    }

    const { trainIdx, testIdx } = trainTestSplit(n, 0.3, 461);
    const XTrain = trainIdx.map((i) => X[i]);
    const yTrain = trainIdx.map((i) => y[i]);
    const XTest = testIdx.map((i) => X[i]);
    const yTest = testIdx.map((i) => y[i]);

    const degrees = [1, 2, 3, 4, 5, 6, 7, 8];
    const trainErrors: number[] = [];
    const testErrors: number[] = [];

    for (const d of degrees) {
      const m = fitLinearNormalEquation(XTrain, yTrain, d, 1e-4);
      const trPred = predictLinear(XTrain, m.weights, d);
      const tePred = predictLinear(XTest, m.weights, d);
      trainErrors.push(mseScore(yTrain, trPred));
      testErrors.push(Math.min(4.0, mseScore(yTest, tePred)));
    }

    const activeModel = fitLinearNormalEquation(XTrain, yTrain, degree, 1e-4);
    const xGrid = Array.from({ length: 80 }, (_, i) => -2.6 + (5.2 * i) / 79);
    const yGrid = predictLinear(xGrid.map((v) => [v]), activeModel.weights, degree);

    const folds = kFoldSplit(n, kFolds, 461);
    const foldMses = folds.map((fold) => {
      const m = fitLinearNormalEquation(
        fold.trainIdx.map((i) => X[i]),
        fold.trainIdx.map((i) => y[i]),
        degree,
        1e-4
      );
      const preds = predictLinear(fold.testIdx.map((i) => X[i]), m.weights, degree);
      return Math.min(5, mseScore(fold.testIdx.map((i) => y[i]), preds));
    });
    const meanCvMse = foldMses.reduce((a, b) => a + b, 0) / foldMses.length;

    const fitTraces: PlotlyTrace[] = [
      { type: 'scatter', mode: 'markers', name: 'Train Split (70%)', x: XTrain.map((r) => r[0]), y: yTrain, marker: { color: CB_PALETTE[0], size: 7 } },
      { type: 'scatter', mode: 'markers', name: 'Test Split (30%)', x: XTest.map((r) => r[0]), y: yTest, marker: { color: CB_PALETTE[3], symbol: 'diamond', size: 8 } },
      { type: 'scatter', mode: 'lines', name: `Degree-${degree} Polynomial`, x: xGrid, y: yGrid, line: { color: CB_PALETTE[1], width: 3 } },
    ];

    const bvTraces: PlotlyTrace[] = [
      { type: 'scatter', mode: 'lines+markers', name: 'Training MSE', x: degrees, y: trainErrors, line: { color: CB_PALETTE[0], width: 2.5 } },
      { type: 'scatter', mode: 'lines+markers', name: 'Validation/Test MSE', x: degrees, y: testErrors, line: { color: CB_PALETTE[5], width: 2.5 } },
    ];

    return { fitTraces, bvTraces, meanCvMse, foldMses, trainMse: trainErrors[degree - 1], testMse: testErrors[degree - 1] };
  }, [degree, noise, kFolds]);

  const regime = degree <= 1 ? 'Underfitting (High Bias)' : degree >= 6 ? 'Overfitting (High Variance)' : 'Balanced Generalization';

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 04 · Academic Learning Center (2D + 3D Interactive)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Overfitting, Bias-Variance, Cross-Validation &amp; Hyperparameter Tuning</h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Vary polynomial model capacity and noise live to observe underfitting, optimal generalization, overfitting, k-fold CV stability, and the 3D Bias-Variance-Noise error manifold.
        </p>
      </header>

      <div className="nx-panel p-5 grid grid-cols-1 sm:grid-cols-4 gap-4 items-center">
        <div>
          <div className="flex justify-between text-xs mb-1">
            <label htmlFor="gen-deg" className="text-slate-300">Polynomial Degree d</label>
            <span className="font-mono text-cyan-300">{degree}</span>
          </div>
          <input id="gen-deg" type="range" className="nx-slider" min={1} max={8} step={1} value={degree} onChange={(e) => setDegree(Number(e.target.value))} />
        </div>
        <div>
          <div className="flex justify-between text-xs mb-1">
            <label htmlFor="gen-noise" className="text-slate-300">Noise σ</label>
            <span className="font-mono text-amber-300">{noise.toFixed(2)}</span>
          </div>
          <input id="gen-noise" type="range" className="nx-slider" min={0.08} max={0.85} step={0.05} value={noise} onChange={(e) => setNoise(Number(e.target.value))} />
        </div>
        <div>
          <div className="flex justify-between text-xs mb-1">
            <label htmlFor="gen-k" className="text-slate-300">CV Folds (k)</label>
            <span className="font-mono text-violet-300">{kFolds}</span>
          </div>
          <input id="gen-k" type="range" className="nx-slider" min={3} max={9} step={1} value={kFolds} onChange={(e) => setKFolds(Number(e.target.value))} />
        </div>
        <div className="bg-[#060B17] rounded-lg p-3 border border-slate-800">
          <div className="text-[11px] text-slate-400">Detected Regime</div>
          <div className="text-xs font-semibold text-cyan-300 mt-0.5">{regime}</div>
          <div className="text-[11px] font-mono text-slate-300 mt-1 tabular-nums">
            {kFolds}-Fold CV MSE: {study.meanCvMse.toFixed(3)}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <DualVizPanel
          title={`Polynomial Capacity Fit (Degree ${degree})`}
          subtitle={`Train MSE=${study.trainMse.toFixed(3)} | Test MSE=${study.testMse.toFixed(3)}`}
          render2D={() => (
            <PlotlyChart
              data={study.fitTraces}
              layout={{ title: { text: `2D Train vs Test Fit (Degree ${degree})` }, xaxis: { title: 'x' }, yaxis: { title: 'y' } }}
              height={340}
              ariaLabel="Polynomial regression train vs test fit"
            />
          )}
          scene3D={{
            variant: 'loss-manifold',
            title: '3D Hyperparameter & Regularization Landscape',
            p1: degree / 8,
            p2: noise,
            height: 340,
            limitationNote: 'Shows how increasing model capacity and data noise introduces sharper local basins in validation loss.',
          }}
        />
        <DualVizPanel
          title="Bias-Variance Tradeoff — 2D Curve & 3D Error Valley"
          subtitle="Toggle 3D View to rotate the full (Complexity × Noise × Total Expected Error) surface."
          render2D={() => (
            <PlotlyChart
              data={study.bvTraces}
              layout={{ title: { text: '2D Bias-Variance Curve (Degree 1 → 8)' }, xaxis: { title: 'Polynomial Degree' }, yaxis: { title: 'Mean Squared Error' } }}
              height={340}
              ariaLabel="Bias variance curve comparing training and test MSE"
            />
          )}
          scene3D={{
            variant: 'bias-variance',
            title: '3D Bias-Variance-Noise Error Valley',
            p1: degree / 8,
            p2: noise,
            height: 340,
          }}
        />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="nx-panel p-5 space-y-2">
          <h3 className="text-sm font-semibold text-cyan-300">Bias-Variance Identity</h3>
          <MathTex tex={String.raw`\mathbb{E}\!\left[(y - \hat{f}(\mathbf{x}))^2\right] = \text{Bias}^2 + \operatorname{Var} + \sigma_\varepsilon^2`} block />
          <p className="text-xs text-slate-300">Random Forest lowers variance via bootstrap averaging while retaining low bias through deep constituent trees.</p>
        </div>
        <div className="nx-panel p-5 space-y-2">
          <h3 className="text-sm font-semibold text-violet-300">Feature Engineering &amp; Leakage</h3>
          <p className="text-xs text-slate-300 leading-relaxed">
            Always fit scalers, imputers, and encoders strictly inside each training fold. Engineered domain ratios (<code className="text-cyan-300">days_cover</code>, <code className="text-cyan-300">inv_pos_ratio</code>) often outperform blind hyperparameter sweeps.
          </p>
        </div>
        <div className="nx-panel p-5 space-y-2">
          <h3 className="text-sm font-semibold text-emerald-300">Hyperparameter Tuning Discipline</h3>
          <p className="text-xs text-slate-300 leading-relaxed">
            Use Stratified k-Fold CV or Out-of-Bag validation (for Random Forests) to tune <code className="text-cyan-300">max_depth</code>, <code className="text-cyan-300">n_estimators</code>, <code className="text-cyan-300">λ</code>, and <code className="text-cyan-300">η</code> without peeking at the final holdout test set.
          </p>
        </div>
      </div>
    </div>
  );
};
