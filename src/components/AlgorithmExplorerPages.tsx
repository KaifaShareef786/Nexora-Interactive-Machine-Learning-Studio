import React, { useMemo, useState } from 'react';
import type { PlotlyTrace } from 'plotly.js-dist-min';
import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { MathTex } from './MathTex';
import { PlotlyChart } from './PlotlyChart';
import { DualVizPanel } from './DualVizPanel';
import { makeBlobs, makeCircles, makeMoons, makeLinearRegressionData } from '../lib/datasets';
import { fitLinearNormalEquation } from '../algorithms/linear-regression/engine';
import { fitLogisticRegression, predictLogisticProba } from '../algorithms/logistic-regression/engine';
import { fitDecisionTree, predictTreePoint, type SplitCriterion } from '../algorithms/decision-tree/engine';
import { fitRandomForest, predictRandomForestPoint } from '../algorithms/random-forest/engine';
import { predictKNNPoint } from '../algorithms/knn/engine';
import { fitGaussianNB, predictGaussianNBProba } from '../algorithms/naive-bayes/engine';
import { decisionFunctionSVM, fitSVM, type SVMKernel } from '../algorithms/svm/engine';
import { runKMeans } from '../algorithms/kmeans/engine';
import { fitPCA } from '../algorithms/pca/engine';
import { fitXGBoost, predictXGBoostProba } from '../algorithms/xgboost/engine';
import { fitMLP, predictMLPProba, type HiddenActivation } from '../algorithms/neural-network/engine';
import { PND_SYNTHETIC_SKUS } from '../data/nexoraData';
import { PND_FEATURE_NAMES, engineerPndFeatures } from '../lib/pndEngine';
import { CB_PALETTE } from '../lib/plotlyTheme';
import type { SceneVariant } from './InteractiveScene3D';

interface AlgoMetaCardProps {
  principle: string;
  workflow: string[];
  pros: string[];
  cons: string[];
  apps: string;
}

const AlgoMetaCard: React.FC<AlgoMetaCardProps> = ({ principle, workflow, pros, cons, apps }) => (
  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
    <div className="nx-panel p-4 space-y-2">
      <h3 className="text-xs font-mono uppercase tracking-wider text-cyan-400">Working Principle &amp; Workflow</h3>
      <p className="text-xs text-slate-300 leading-relaxed">{principle}</p>
      <ol className="text-xs text-slate-400 list-decimal pl-4 space-y-1">
        {workflow.map((w) => (
          <li key={w}>{w}</li>
        ))}
      </ol>
    </div>
    <div className="nx-panel p-4 space-y-2">
      <h3 className="text-xs font-mono uppercase tracking-wider text-emerald-400">Advantages &amp; Limitations</h3>
      <div className="text-xs text-slate-300 space-y-1">
        <div className="font-semibold text-emerald-300">Strengths</div>
        <ul className="list-disc pl-4 space-y-0.5 text-slate-300">
          {pros.map((p) => <li key={p}>{p}</li>)}
        </ul>
        <div className="font-semibold text-amber-300 pt-1">Limitations</div>
        <ul className="list-disc pl-4 space-y-0.5 text-slate-400">
          {cons.map((c) => <li key={c}>{c}</li>)}
        </ul>
      </div>
    </div>
    <div className="nx-panel p-4 space-y-2">
      <h3 className="text-xs font-mono uppercase tracking-wider text-violet-400">Practical Applications</h3>
      <p className="text-xs text-slate-300 leading-relaxed">{apps}</p>
    </div>
  </div>
);

/* =========================================================================
   SECTION 8: REGRESSION & GRADIENT DESCENT EXPLORER (MODULES 1 & 2)
   ========================================================================= */
export const RegressionAlgorithmsPage: React.FC = () => {
  const [tab, setTab] = useState<'linear' | 'logistic' | 'gd'>('linear');
  const [ridge, setRidge] = useState(0.5);
  const [lr, setLr] = useState(0.18);
  const [iters, setIters] = useState(80);

  const linearView = useMemo(() => {
    const ds = makeLinearRegressionData(65, 0.75, 461, '1d-linear');
    const m = fitLinearNormalEquation(ds.X, ds.y, 1, ridge);
    const xs = ds.X.map((r) => r[0]);
    const xLine = [-3, 3];
    return {
      model: m,
      traces: [
        { type: 'scatter', mode: 'markers', name: 'Data', x: xs, y: ds.y, marker: { color: CB_PALETTE[0], size: 7 } },
        { type: 'scatter', mode: 'lines', name: `Fit (R²=${m.r2.toFixed(3)})`, x: xLine, y: xLine.map((x) => m.weights[0] + m.weights[1] * x), line: { color: CB_PALETTE[3], width: 3 } },
      ] as PlotlyTrace[],
    };
  }, [ridge]);

  const logisticView = useMemo(() => {
    const ds = makeBlobs(100, 2, 0.95, 461);
    const m = fitLogisticRegression(ds.X, ds.y, { learningRate: lr, iterations: iters, l2Lambda: ridge * 0.1 });
    const xs = Array.from({ length: 28 }, (_, i) => -4.5 + (9 * i) / 27);
    const ys = Array.from({ length: 28 }, (_, i) => -4.5 + (9 * i) / 27);
    const z = ys.map((yv) => xs.map((xv) => predictLogisticProba([[xv, yv]], m.weights, m.bias)[0]));
    return {
      model: m,
      traces: [
        { type: 'contour', x: xs, y: ys, z, colorscale: 'Portland', opacity: 0.35, showscale: false },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: CB_PALETTE[0], size: 7 } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: CB_PALETTE[3], symbol: 'diamond', size: 7 } },
      ] as PlotlyTrace[],
      lossTraces: [
        { type: 'scatter', mode: 'lines', name: 'Binary Cross-Entropy', x: m.history.map((s) => s.iteration), y: m.history.map((s) => s.loss), line: { color: CB_PALETTE[1], width: 2.5 } },
      ] as PlotlyTrace[],
    };
  }, [lr, iters, ridge]);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 08 · Advanced Algorithm Explorer (2D + 3D Interactive)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Linear Regression, Logistic Regression &amp; Gradient Descent</h1>
        <div className="flex flex-wrap gap-2 pt-1">
          {[
            { id: 'linear', label: '01 · Linear Regression (OLS/Ridge)' },
            { id: 'logistic', label: '02 · Logistic Regression (Sigmoid MLE)' },
            { id: 'gd', label: 'Gradient Descent Convergence' },
          ].map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id as 'linear' | 'logistic' | 'gd')}
              className={`px-3.5 py-2 rounded-lg text-xs font-semibold border transition-colors ${
                tab === t.id ? 'bg-cyan-500/15 border-cyan-400 text-cyan-100' : 'bg-[#0B1326] border-slate-800 text-slate-300 hover:border-slate-600'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </header>

      {tab === 'linear' && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-8">
              <DualVizPanel
                title="Linear Regression — 2D Fitted Line & 3D OLS Regression Plane"
                subtitle="Toggle 3D View to explore the fitted X₁, X₂, Y hyperplane and crimson residual error vectors."
                render2D={() => (
                  <PlotlyChart
                    data={linearView.traces}
                    layout={{ title: { text: '2D Linear Regression Fit (OLS / Ridge)' }, xaxis: { title: 'x' }, yaxis: { title: 'y' } }}
                    height={380}
                    ariaLabel="Linear regression chart"
                  />
                )}
                scene3D={{
                  variant: 'linear-regression',
                  title: '3D Linear Regression Plane & Residuals',
                  p1: Math.max(0.1, 0.75 - ridge / 45),
                  p2: 0.25 + ridge / 60,
                  height: 380,
                }}
              />
            </div>
            <div className="lg:col-span-4 nx-panel p-5 space-y-4">
              <MathTex tex={String.raw`\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X}+\lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}`} block />
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="lr-ridge">L2 Penalty λ</label><span className="font-mono text-cyan-300">{ridge.toFixed(1)}</span></div>
                <input id="lr-ridge" type="range" className="nx-slider" min={0} max={25} step={0.5} value={ridge} onChange={(e) => setRidge(Number(e.target.value))} />
              </div>
              <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                <div className="bg-[#060B17] p-2.5 rounded border border-slate-800">RMSE: <span className="text-cyan-300">{linearView.model.rmse.toFixed(3)}</span></div>
                <div className="bg-[#060B17] p-2.5 rounded border border-slate-800">R²: <span className="text-emerald-300">{linearView.model.r2.toFixed(3)}</span></div>
              </div>
              <div className="text-xs text-slate-300 bg-[#060B17] p-3 rounded border border-slate-800 font-mono">
                ŷ(x) = {linearView.model.weights[0].toFixed(2)} + {linearView.model.weights[1].toFixed(2)}x
              </div>
            </div>
          </div>
          <AlgoMetaCard
            principle="Models continuous target y as an affine combination of features minimizing squared residuals."
            workflow={['Build design matrix X with bias column', 'Compute Gram matrix XᵀX + λI', 'Solve linear system for weights w', 'Evaluate RMSE and R² on held-out samples']}
            pros={['Closed-form global optimum', 'Highly interpretable coefficients', 'Fast O(nd² + d³) exact computation']}
            cons={['Assumes linear relationship', 'Sensitive to extreme outliers without robust loss']}
            apps="Daily SKU demand baseline forecasting, sales elasticity estimation, econometric modeling."
          />
        </div>
      )}

      {tab === 'logistic' && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-8">
              <DualVizPanel
                title="Logistic Regression — 2D Boundary & 3D Sigmoid Probability Surface"
                subtitle="Toggle 3D View to inspect the continuous sigmoid surface P(y=1|x₁, x₂) and P=0.50 decision plane."
                render2D={() => (
                  <PlotlyChart
                    data={logisticView.traces}
                    layout={{ title: { text: '2D Logistic Decision Boundary & Probability Field' }, xaxis: { title: 'x₁' }, yaxis: { title: 'x₂' } }}
                    height={380}
                    ariaLabel="Logistic regression boundary"
                  />
                )}
                scene3D={{
                  variant: 'logistic-regression',
                  title: '3D Logistic Regression Probability Manifold',
                  p1: Math.min(1, lr * 1.1),
                  p2: 0.5,
                  height: 380,
                }}
              />
            </div>
            <div className="lg:col-span-4 nx-panel p-5 space-y-4">
              <MathTex tex={String.raw`\mathcal{L}(\mathbf{w})=-\frac{1}{n}\sum\left[y_i\ln \hat{p}_i+(1-y_i)\ln(1-\hat{p}_i)\right]`} block />
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="log-lr">Learning Rate η</label><span className="font-mono text-cyan-300">{lr.toFixed(2)}</span></div>
                <input id="log-lr" type="range" className="nx-slider" min={0.02} max={0.8} step={0.02} value={lr} onChange={(e) => setLr(Number(e.target.value))} />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="log-it">Iterations</label><span className="font-mono text-violet-300">{iters}</span></div>
                <input id="log-it" type="range" className="nx-slider" min={10} max={200} step={10} value={iters} onChange={(e) => setIters(Number(e.target.value))} />
              </div>
              <div className="text-xs font-mono text-emerald-300 bg-[#060B17] p-2.5 rounded border border-slate-800">
                Accuracy: {(logisticView.model.metrics.accuracy * 100).toFixed(1)}% · AUC: {logisticView.model.roc.auc.toFixed(3)} · Loss: {logisticView.model.loss.toFixed(4)}
              </div>
            </div>
          </div>
          <AlgoMetaCard
            principle="Maps linear log-odds into calibrated probabilities via the logistic sigmoid function."
            workflow={['Compute logits z = Xw + b', 'Apply sigmoid σ(z) ∈ (0,1)', 'Minimize convex cross-entropy via gradient descent', 'Threshold probability at τ (default 0.5)']}
            pros={['Calibrated probabilities', 'Convex objective guarantees global optimum', 'Strong linear baseline for binary risk']}
            cons={['Cannot capture non-linear feature interactions without manual expansion']}
            apps="Baseline stockout risk classification, medical screening, spam detection, credit default scoring."
          />
        </div>
      )}

      {tab === 'gd' && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-8">
              <DualVizPanel
                title="Gradient Descent — 2D Loss Curve & 3D Elliptic Bowl Trajectory"
                subtitle="Switch to 3D View to watch the animated descent bead trace exact gradient updates across the surface."
                render2D={() => (
                  <PlotlyChart
                    data={logisticView.lossTraces}
                    layout={{ title: { text: 'Live Cross-Entropy Descent Curve' }, xaxis: { title: 'Iteration' }, yaxis: { title: 'Loss' } }}
                    height={360}
                    ariaLabel="Gradient descent loss curve"
                  />
                )}
                scene3D={{
                  variant: 'gradient-descent',
                  title: '3D Gradient Descent Optimization Trajectory',
                  p1: Math.min(1, lr),
                  p2: Math.min(1, iters / 200),
                  height: 360,
                }}
              />
            </div>
            <div className="lg:col-span-4 nx-panel p-5 space-y-4">
              <MathTex tex={String.raw`\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta \left(\frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{p}}-\mathbf{y}) + \lambda \mathbf{w}^{(t)}\right)`} block />
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="gd-lr">Learning Rate η</label><span className="font-mono text-cyan-300">{lr.toFixed(2)}</span></div>
                <input id="gd-lr" type="range" className="nx-slider" min={0.02} max={0.95} step={0.02} value={lr} onChange={(e) => setLr(Number(e.target.value))} />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="gd-it">Epochs</label><span className="font-mono text-violet-300">{iters}</span></div>
                <input id="gd-it" type="range" className="nx-slider" min={10} max={200} step={10} value={iters} onChange={(e) => setIters(Number(e.target.value))} />
              </div>
            </div>
          </div>
          <AlgoMetaCard
            principle="Iteratively updates weights opposite the local gradient of a differentiable loss landscape."
            workflow={['Initialize parameters w(0)', 'Evaluate gradient ∇L(w)', 'Step by −η∇L(w)', 'Stop when gradient norm or loss delta converges']}
            pros={['Scales to massive datasets via mini-batches', 'Universal optimizer across ML and deep learning']}
            cons={['Sensitive to learning rate η and feature scaling']}
            apps="Training logistic models, neural networks, matrix factorization, and generalized linear models."
          />
        </div>
      )}
    </div>
  );
};

/* =========================================================================
   SECTION 9: DECISION TREES & RANDOM FOREST STUDIO (MODULES 4 & 5 — PRIMARY PND)
   ========================================================================= */
export const RandomForestStudioPage: React.FC = () => {
  const [nTrees, setNTrees] = useState(25);
  const [maxDepth, setMaxDepth] = useState(5);
  const [criterion, setCriterion] = useState<SplitCriterion>('gini');
  const [bootstrap, setBootstrap] = useState(true);
  const [noise, setNoise] = useState(0.24);

  const lab = useMemo(() => {
    const ds = makeMoons(130, noise, 461);
    const singleTree = fitDecisionTree(ds.X, ds.y, { maxDepth, criterion, seed: 461 });
    const rf = fitRandomForest(ds.X, ds.y, { nTrees, maxDepth, bootstrap, criterion, maxFeatures: 1, seed: 461 });

    const xs = Array.from({ length: 28 }, (_, i) => -1.5 + (4.0 * i) / 27);
    const ys = Array.from({ length: 28 }, (_, i) => -1.0 + (2.6 * i) / 27);
    const zTree = ys.map((yv) => xs.map((xv) => predictTreePoint(singleTree.root, [xv, yv])));
    const zRf = ys.map((yv) => xs.map((xv) => predictRandomForestPoint(rf, [xv, yv]).voteFractions[1] ?? 0));

    const scatterTraces: PlotlyTrace[] = [
      { type: 'scatter', mode: 'markers', name: 'Class 0', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: '#22D3EE', size: 6, line: { color: '#060B17', width: 1 } } },
      { type: 'scatter', mode: 'markers', name: 'Class 1', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: '#F59E0B', symbol: 'diamond', size: 6, line: { color: '#060B17', width: 1 } } },
    ];

    const treeTraces: PlotlyTrace[] = [
      { type: 'heatmap', x: xs, y: ys, z: zTree, colorscale: [[0, '#0c2340'], [1, '#3b1d5a']], showscale: false, opacity: 0.72 },
      ...scatterTraces,
    ];
    const rfTraces: PlotlyTrace[] = [
      { type: 'contour', x: xs, y: ys, z: zRf, colorscale: 'Viridis', opacity: 0.55, colorbar: { title: 'Vote P(1)' } },
      ...scatterTraces,
    ];
    const oobTraces: PlotlyTrace[] = [
      {
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Out-of-Bag Error Rate',
        x: rf.oobErrorByTreeCount.map((_, idx) => idx + 1),
        y: rf.oobErrorByTreeCount.map((e) => e * 100),
        line: { color: CB_PALETTE[0], width: 2.5 },
      },
    ];

    const query = [0.5, 0.25];
    const perTreeVotes = rf.trees.slice(0, 12).map((t, idx) => ({
      tree: idx + 1,
      vote: predictTreePoint(t.root, query),
      leaves: t.leafCount,
    }));

    return { singleTree, rf, treeTraces, rfTraces, oobTraces, perTreeVotes };
  }, [nTrees, maxDepth, criterion, bootstrap, noise]);

  return (
    <div className="space-y-6">
      <header className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
        <div className="space-y-1.5">
          <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 09 · Modules 04 &amp; 05 · Primary Algorithm for PND Capstone</div>
          <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Decision Trees &amp; Random Forest Studio</h1>
          <p className="text-sm text-slate-300 max-w-3xl">
            Compare a single high-variance CART Decision Tree against an ensemble Random Forest in both 2D probability space and auto-rotating 3D tree/feature-importance geometry.
          </p>
        </div>
        <Link
          to="/pnd-dashboard"
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500/15 border border-cyan-400/60 text-cyan-200 text-xs font-semibold hover:bg-cyan-500/25 transition-colors shrink-0"
        >
          Open PND RF Dashboard <ArrowRight className="w-3.5 h-3.5" />
        </Link>
      </header>

      {/* Live ensemble controls */}
      <div className="nx-panel p-5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4 items-center">
        <div>
          <div className="flex justify-between text-xs mb-1"><label htmlFor="rf-b">Trees (B)</label><span className="font-mono text-cyan-300">{nTrees}</span></div>
          <input id="rf-b" type="range" className="nx-slider" min={3} max={60} step={1} value={nTrees} onChange={(e) => setNTrees(Number(e.target.value))} />
        </div>
        <div>
          <div className="flex justify-between text-xs mb-1"><label htmlFor="rf-d">Max Depth</label><span className="font-mono text-violet-300">{maxDepth}</span></div>
          <input id="rf-d" type="range" className="nx-slider" min={1} max={8} step={1} value={maxDepth} onChange={(e) => setMaxDepth(Number(e.target.value))} />
        </div>
        <div>
          <div className="flex justify-between text-xs mb-1"><label htmlFor="rf-n">Noise σ</label><span className="font-mono text-amber-300">{noise.toFixed(2)}</span></div>
          <input id="rf-n" type="range" className="nx-slider" min={0.05} max={0.45} step={0.02} value={noise} onChange={(e) => setNoise(Number(e.target.value))} />
        </div>
        <div className="space-y-1">
          <div className="text-xs text-slate-300">Split Criterion</div>
          <div className="flex gap-1.5">
            {(['gini', 'entropy'] as SplitCriterion[]).map((c) => (
              <button
                key={c}
                type="button"
                onClick={() => setCriterion(c)}
                className={`flex-1 py-1.5 rounded text-xs font-medium border ${criterion === c ? 'bg-cyan-500/20 border-cyan-400 text-cyan-100' : 'bg-[#060B17] border-slate-800 text-slate-400'}`}
              >
                {c.toUpperCase()}
              </button>
            ))}
          </div>
        </div>
        <label className="flex items-center gap-2 text-xs text-slate-200 cursor-pointer pt-3 sm:pt-0">
          <input type="checkbox" checked={bootstrap} onChange={(e) => setBootstrap(e.target.checked)} className="accent-cyan-400 w-4 h-4" />
          Bootstrap Sampling (OOB)
        </label>
      </div>

      {/* Dual 2D/3D Single Decision Tree vs Random Forest */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <DualVizPanel
          title={`04 · Single Decision Tree (${lab.singleTree.leafCount} Leaves)`}
          subtitle="Toggle 3D View to inspect the hierarchical CART split tree with Gini impurity reduction."
          render2D={() => (
            <PlotlyChart
              data={lab.treeTraces}
              layout={{ title: { text: `2D CART Axis-Aligned Partitions` }, xaxis: { title: 'x₁' }, yaxis: { title: 'x₂' } }}
              height={340}
              ariaLabel="Single decision tree regions"
            />
          )}
          scene3D={{
            variant: 'decision-tree-rf',
            title: '3D Single CART Decision Tree',
            p1: Math.min(1, (maxDepth - 1) / 5),
            p2: 0,
            height: 340,
          }}
        />
        <DualVizPanel
          title={`05 · Random Forest Ensemble (${nTrees} Trees)`}
          subtitle={bootstrap ? `OOB Accuracy: ${((1 - (lab.rf.oobError ?? 0)) * 100).toFixed(1)}% · Toggle 3D for ensemble stack + feature importance.` : 'Bootstrap disabled: trees see identical samples.'}
          render2D={() => (
            <PlotlyChart
              data={lab.rfTraces}
              layout={{ title: { text: `2D Ensemble Vote Probability Field` }, xaxis: { title: 'x₁' }, yaxis: { title: 'x₂' } }}
              height={340}
              ariaLabel="Random forest ensemble probability field"
            />
          )}
          scene3D={{
            variant: 'decision-tree-rf',
            title: '3D Random Forest Ensemble & Feature Importance',
            p1: Math.min(1, (maxDepth - 1) / 5),
            p2: 1,
            height: 340,
          }}
        />
      </div>

      {/* OOB Error Curve + Per-Tree Majority Voting Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7">
          <PlotlyChart
            data={lab.oobTraces}
            layout={{ title: { text: 'Out-of-Bag (OOB) Error Convergence as Trees Increase' }, xaxis: { title: 'Number of Trees B' }, yaxis: { title: 'OOB Error (%)' } }}
            height={290}
            ariaLabel="Out of bag error convergence curve"
          />
        </div>
        <div className="lg:col-span-5 nx-panel p-5 space-y-3">
          <h2 className="text-sm font-semibold text-cyan-300">Ensemble Variance Formula &amp; Tree Votes</h2>
          <MathTex tex={String.raw`\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^B h_b\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2`} block />
          <p className="text-xs text-slate-300">
            First 12 tree votes on boundary probe <code className="text-cyan-300">x=(0.50, 0.25)</code>:
          </p>
          <div className="grid grid-cols-4 gap-1.5">
            {lab.perTreeVotes.map((tv) => (
              <div key={tv.tree} className={`rounded border px-2 py-1.5 text-center text-[11px] font-mono ${tv.vote === 1 ? 'bg-amber-500/15 border-amber-400/50 text-amber-200' : 'bg-cyan-500/15 border-cyan-400/50 text-cyan-200'}`}>
                T{tv.tree}: C{tv.vote}
              </div>
            ))}
          </div>
        </div>
      </div>

      <AlgoMetaCard
        principle="Trains B CART trees on bootstrap resamples with random feature subset m = √d at every split and aggregates predictions via majority vote."
        workflow={[
          'Draw bootstrap sample D_b of size n with replacement (~63.2% unique rows)',
          'At each node, sample m = √d candidate features and maximize Gini/Entropy gain',
          'Evaluate excluded ~36.8% rows to estimate Out-of-Bag (OOB) generalization error',
          'Aggregate class probabilities across all B trees for robust stockout risk scoring',
        ]}
        pros={[
          'Handles nonlinear interactions (e.g., low days_cover × active promotion) natively',
          'Immune to monotonic feature scaling and robust against noisy FMCG records',
          'Provides built-in OOB validation and interpretable feature importances',
        ]}
        cons={['Less interpretable than a single shallow tree', 'Higher memory footprint for very large forests']}
        apps="Primary and sole selected model in NEXORA's PND FMCG Stockout Risk Prediction project (Pak National Distributors, Multan), supply-chain risk triage, credit analytics, and tabular classification."
      />
    </div>
  );
};

/* =========================================================================
   SECTION 10: ALL REMAINING ALGORITHMS — kNN, SVM, NAIVE BAYES, K-MEANS,
   PCA, XGBOOST (10) & NEURAL NETWORKS / MLP (11)
   ========================================================================= */
type ExplorerAlgoId = 'knn' | 'svm' | 'nb' | 'kmeans' | 'pca' | 'xgboost' | 'mlp';

export const ClassificationClusteringPage: React.FC = () => {
  const [algo, setAlgo] = useState<ExplorerAlgoId>('svm');
  const [svmKernel, setSvmKernel] = useState<SVMKernel>('rbf');
  const [svmC, setSvmC] = useState(1.5);
  const [kVal, setKVal] = useState(5);
  const [metric, setMetric] = useState<'euclidean' | 'manhattan'>('euclidean');
  const [xgbRounds, setXgbRounds] = useState(20);
  const [xgbLr, setXgbLr] = useState(0.28);
  const [mlpHidden, setMlpHidden] = useState(8);
  const [mlpAct, setMlpAct] = useState<HiddenActivation>('tanh');
  const [mlpEpochs, setMlpEpochs] = useState(160);

  const view = useMemo(() => {
    if (algo === 'svm') {
      const ds = makeBlobs(80, 2, 0.9, 461);
      const svm = fitSVM(ds.X, ds.y, { C: svmC, kernel: svmKernel, gamma: 0.5, maxPasses: 14, seed: 461 });
      const xs = Array.from({ length: 26 }, (_, i) => -4.5 + (9 * i) / 25);
      const ys = Array.from({ length: 26 }, (_, i) => -4.5 + (9 * i) / 25);
      const z = ys.map((yv) => xs.map((xv) => decisionFunctionSVM(svm, [xv, yv])));
      const traces: PlotlyTrace[] = [
        { type: 'contour', x: xs, y: ys, z, contours: { start: -1, end: 1, size: 1 }, colorscale: 'RdBu', opacity: 0.42, showscale: false },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: CB_PALETTE[0], size: 7 } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: CB_PALETTE[3], symbol: 'diamond', size: 7 } },
        { type: 'scatter', mode: 'markers', name: `Support Vectors (${svm.supportIndices.length})`, x: svm.supportIndices.map((i) => ds.X[i][0]), y: svm.supportIndices.map((i) => ds.X[i][1]), marker: { color: 'rgba(0,0,0,0)', size: 13, line: { color: '#fff', width: 2 } } },
      ];
      return {
        title: `06 · Support Vector Machine (${svmKernel.toUpperCase()} Kernel, C=${svmC.toFixed(1)})`,
        formula: String.raw`f(\mathbf{x})=\operatorname{sign}\!\left(\sum_{i \in SV}\alpha_i y_i K(\mathbf{x}_i,\mathbf{x})+b\right)`,
        traces,
        scene3D: { variant: 'svm-hyperplane' as SceneVariant, title: '3D SVM Max-Margin Hyperplane & Support Vectors', p1: 0.55, p2: Math.min(1, 0.25 + 1 / (svmC + 0.5)) },
        stat: `Support Vectors: ${svm.supportIndices.length} · KKT Satisfied: ${(svm.kktSatisfiedRatio * 100).toFixed(1)}%`,
        meta: {
          principle: 'Finds the maximum-margin separating hyperplane in linear or kernel-induced feature space.',
          workflow: ['Construct Gram matrix K_ij = K(x_i, x_j)', 'Solve quadratic dual via Simplified SMO', 'Retain non-zero α_i support vectors', 'Classify new points via signed margin distance'],
          pros: ['Effective in high-dimensional spaces', 'Sparse solution depends only on support vectors'],
          cons: ['O(n²)–O(n³) scaling on very large datasets', 'Requires careful C and γ tuning'],
          apps: 'Bioinformatics classification, text categorization, margin-critical anomaly detection.',
        },
      };
    }

    if (algo === 'knn') {
      const ds = makeMoons(110, 0.22, 461);
      const xs = Array.from({ length: 26 }, (_, i) => -1.5 + (4.0 * i) / 25);
      const ys = Array.from({ length: 26 }, (_, i) => -1.0 + (2.6 * i) / 25);
      const z = ys.map((yv) => xs.map((xv) => predictKNNPoint(ds.X, ds.y, [xv, yv], kVal, metric).predictedClass));
      const traces: PlotlyTrace[] = [
        { type: 'heatmap', x: xs, y: ys, z, colorscale: [[0, '#0c2340'], [1, '#311a4f']], showscale: false, opacity: 0.72 },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: CB_PALETTE[0], size: 7 } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: CB_PALETTE[3], symbol: 'diamond', size: 7 } },
      ];
      return {
        title: `03 · K-Nearest Neighbors (k=${kVal}, ${metric})`,
        formula: String.raw`\hat{y}(\mathbf{x}) = \operatorname{mode}\{y_i : \mathbf{x}_i \in \mathcal{N}_k(\mathbf{x})\}`,
        traces,
        scene3D: { variant: 'knn-neighborhood' as SceneVariant, title: '3D kNN Query Neighborhood Sphere', p1: Math.min(1, (kVal - 1) / 12), p2: 0.55 },
        stat: `Non-parametric lazy learner using ${metric} distance across ${ds.X.length} reference points.`,
        meta: {
          principle: 'Assigns a query point the majority class among its k closest training neighbors under metric d(·,·).',
          workflow: ['Store scaled training instances', 'Compute pairwise distances to query x', 'Select k smallest distances', 'Return majority vote or inverse-distance weighted score'],
          pros: ['Zero training phase', 'Adapts effortlessly to arbitrary non-linear boundaries'],
          cons: ['Slow inference on large n', 'Degrades in high dimensions (curse of dimensionality)'],
          apps: 'Recommender similarity lookup, nearest-SKU benchmarking, local imputation.',
        },
      };
    }

    if (algo === 'nb') {
      const ds = makeBlobs(110, 2, 1.0, 461);
      const nb = fitGaussianNB(ds.X, ds.y);
      const xs = Array.from({ length: 26 }, (_, i) => -4.5 + (9 * i) / 25);
      const ys = Array.from({ length: 26 }, (_, i) => -4.5 + (9 * i) / 25);
      const z = ys.map((yv) => xs.map((xv) => predictGaussianNBProba(nb, [xv, yv]).posteriors[1] ?? 0));
      const traces: PlotlyTrace[] = [
        { type: 'contour', x: xs, y: ys, z, colorscale: 'Viridis', opacity: 0.45, colorbar: { title: 'P(1|x)' } },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: CB_PALETTE[0], size: 7 } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: CB_PALETTE[3], symbol: 'diamond', size: 7 } },
      ];
      return {
        title: '07 · Gaussian Naive Bayes Posterior Contours',
        formula: String.raw`P(y=c\mid \mathbf{x}) \propto P(y=c)\prod_{j=1}^d \mathcal{N}(x_j;\mu_{cj},\sigma_{cj}^2)`,
        traces,
        scene3D: { variant: 'naive-bayes-gaussians' as SceneVariant, title: '3D Class-Conditional Gaussian Ellipsoids', p1: 0.5, p2: 0.45 },
        stat: `Class priors: [${nb.priors.map((p) => p.toFixed(2)).join(', ')}]`,
        meta: {
          principle: 'Applies Bayes theorem assuming conditional independence of features given the class label.',
          workflow: ['Estimate class priors P(Y=c)', 'Fit per-feature class mean and variance', 'Sum log-likelihoods to avoid underflow', 'Normalize via log-sum-exp for posteriors'],
          pros: ['Extremely fast O(nd) training', 'Strong probabilistic baseline even on small samples'],
          cons: ['Conditional independence assumption can miscalibrate correlated features'],
          apps: 'Document classification, spam filtering, rapid probabilistic triage.',
        },
      };
    }

    if (algo === 'kmeans') {
      const K = Math.max(2, Math.min(6, kVal));
      const ds = makeBlobs(120, K, 0.72, 461);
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
        marker: { color: '#fff', symbol: 'x', size: 12 },
      });
      return {
        title: `08 · K-Means Clustering (K=${K})`,
        formula: String.raw`c_i = \arg\min_k \|\mathbf{x}_i-\boldsymbol{\mu}_k\|_2^2, \quad \boldsymbol{\mu}_k = \frac{1}{|C_k|}\sum_{i\in C_k}\mathbf{x}_i`,
        traces,
        scene3D: { variant: 'kmeans-clusters' as SceneVariant, title: '3D K-Means Clusters & Rotating Centroids', p1: (K - 2) / 3, p2: 0.9 },
        stat: `Converged in ${km.iterations} iterations · Inertia J = ${km.inertia.toFixed(2)}`,
        meta: {
          principle: 'Partitions observations into K Voronoi regions minimizing within-cluster squared Euclidean distance.',
          workflow: ['Initialize K centroids (k-means++)', 'Assign each point to nearest centroid', 'Recompute centroids as cluster means', 'Repeat until assignments stabilize'],
          pros: ['Fast linear O(nKd) per iteration', 'Simple geometric interpretation'],
          cons: ['Must choose K beforehand', 'Assumes spherical equal-variance clusters'],
          apps: 'FMCG retailer tiering, customer segmentation, vector quantization.',
        },
      };
    }

    if (algo === 'pca') {
      const X = PND_SYNTHETIC_SKUS.map((s) => engineerPndFeatures(s).vector);
      const pca = fitPCA(X, Math.min(8, X[0].length), true);
      const traces: PlotlyTrace[] = [
        {
          type: 'bar',
          name: 'Individual Variance (%)',
          x: PND_FEATURE_NAMES.map((_, i) => `PC${i + 1}`),
          y: pca.explainedVarianceRatio.map((v) => v * 100),
          marker: { color: CB_PALETTE[0] },
        },
        {
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Cumulative Variance (%)',
          x: PND_FEATURE_NAMES.map((_, i) => `PC${i + 1}`),
          y: pca.cumulativeVarianceRatio.map((v) => v * 100),
          line: { color: CB_PALETTE[3], width: 2.5 },
        },
      ];
      return {
        title: '09 · Principal Component Analysis Scree & Variance (Synthetic PND 8D Space)',
        formula: String.raw`\Sigma \mathbf{v}_k = \lambda_k \mathbf{v}_k, \quad \mathbf{Z}=\tilde{\mathbf{X}}\mathbf{V}_k`,
        traces,
        scene3D: { variant: 'pca-projection' as SceneVariant, title: '3D PCA Eigenvectors & Subspace Projection', p1: 0.65, p2: 0.35 },
        stat: `Top 2 PCs retain ${(pca.cumulativeVarianceRatio[1] * 100).toFixed(1)}% · Top 3 retain ${(pca.cumulativeVarianceRatio[2] * 100).toFixed(1)}% of variance.`,
        meta: {
          principle: 'Finds orthogonal axes ordering directions of maximal sample variance via covariance eigendecomposition.',
          workflow: ['Standardize features to zero mean & unit variance', 'Compute covariance matrix Σ', 'Extract sorted eigenpairs via Jacobi diagonalization', 'Project data onto top-k eigenvectors'],
          pros: ['Eliminates multicollinearity', 'Optimal linear L2 compression and visualization'],
          cons: ['Linear combinations lose direct single-feature interpretability', 'Sensitive to unscaled units'],
          apps: 'Exploratory visualization of multi-feature SKU tables, denoising, compression before linear/SVM models.',
        },
      };
    }

    if (algo === 'xgboost') {
      const ds = makeMoons(110, 0.2, 461);
      const xgb = fitXGBoost(ds.X, ds.y, { nEstimators: xgbRounds, learningRate: xgbLr, maxDepth: 3, lambda: 1.0, gamma: 0.04 });
      const xs = Array.from({ length: 26 }, (_, i) => -1.5 + (4.0 * i) / 25);
      const ys = Array.from({ length: 26 }, (_, i) => -1.0 + (2.6 * i) / 25);
      const z = ys.map((yv) => xs.map((xv) => predictXGBoostProba(xgb, [xv, yv])));
      const traces: PlotlyTrace[] = [
        { type: 'contour', x: xs, y: ys, z, colorscale: 'Viridis', opacity: 0.55, colorbar: { title: 'P(1)' } },
        { type: 'scatter', mode: 'markers', name: 'Class 0', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: CB_PALETTE[0], size: 7 } },
        { type: 'scatter', mode: 'markers', name: 'Class 1', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: CB_PALETTE[3], symbol: 'diamond', size: 7 } },
      ];
      return {
        title: `10 · XGBoost Gradient Boosted Trees (${xgbRounds} Rounds, η=${xgbLr.toFixed(2)})`,
        formula: String.raw`w_j^* = -\frac{\sum_{i\in I_j} g_i}{\sum_{i\in I_j} h_i + \lambda}, \quad \text{Gain} = \frac{1}{2}\!\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma`,
        traces,
        scene3D: { variant: 'xgboost-boosting' as SceneVariant, title: '3D XGBoost Additive Boosted Residual Surface', p1: xgbRounds / 40, p2: xgbLr },
        stat: `Live Browser Newton Boosting · Train Acc: ${(xgb.finalAccuracy * 100).toFixed(1)}% · Final Log-Loss: ${xgb.finalLogLoss.toFixed(4)}`,
        meta: {
          principle: 'Sequentially fits regularized regression trees to the first- and second-order Taylor gradients (g_i, h_i) of the loss function.',
          workflow: ['Initialize log-odds base margin F₀', 'Compute per-sample gradient g_i = p_i - y_i and Hessian h_i = p_i(1-p_i)', 'Grow tree maximizing regularized Newton split gain', 'Shrink leaf weights by η and accumulate F_t = F_{t-1} + η·f_t'],
          pros: ['Top tabular accuracy on structured datasets', 'Built-in L2 leaf regularization (λ) and split pruning (γ)'],
          cons: ['Sequential training harder to parallelize than Random Forest', 'Sensitive to learning rate & depth tuning on tiny datasets'],
          apps: 'Tabular competitions, credit risk scoring, click-through rate modeling, insurance claims analytics.',
        },
      };
    }

    // Neural Network (MLP) — Module 11
    const ds = makeCircles(96, 0.08, 0.45, 461);
    const mlp = fitMLP(ds.X, ds.y, { hiddenUnits: [mlpHidden, Math.max(4, mlpHidden - 2)], activation: mlpAct, learningRate: 0.32, epochs: mlpEpochs, seed: 461 });
    const xs = Array.from({ length: 26 }, (_, i) => -1.5 + (3.0 * i) / 25);
    const ys = Array.from({ length: 26 }, (_, i) => -1.5 + (3.0 * i) / 25);
    const z = ys.map((yv) => xs.map((xv) => predictMLPProba(mlp, [xv, yv])));
    const traces: PlotlyTrace[] = [
      { type: 'contour', x: xs, y: ys, z, colorscale: 'Portland', opacity: 0.45, colorbar: { title: 'σ(z)' } },
      { type: 'scatter', mode: 'markers', name: 'Class 0 (Outer Ring)', x: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 0).map((p) => p[1]), marker: { color: CB_PALETTE[0], size: 7 } },
      { type: 'scatter', mode: 'markers', name: 'Class 1 (Inner Ring)', x: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[0]), y: ds.X.filter((_, i) => ds.y[i] === 1).map((p) => p[1]), marker: { color: CB_PALETTE[3], symbol: 'diamond', size: 7 } },
    ];
    return {
      title: `11 · Neural Network MLP ([2 → ${mlpHidden} → ${Math.max(4, mlpHidden - 2)} → 1], ${mlpAct.toUpperCase()})`,
      formula: String.raw`\mathbf{a}^{(l)} = \phi\!\left(\mathbf{W}^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}\right), \quad \delta^{(l)} = \left(\mathbf{W}^{(l+1)\top}\delta^{(l+1)}\right) \odot \phi'(\mathbf{z}^{(l)})`,
      traces,
      scene3D: {
        variant: 'neural-network' as SceneVariant,
        title: '3D Multi-Layer Perceptron with Live Animated Signal Propagation',
        p1: (mlpHidden - 3) / 7,
        p2: 0.5,
      },
      stat: `Backpropagation (${mlpEpochs} epochs) · Nonlinear Circle Acc: ${(mlp.finalAccuracy * 100).toFixed(1)}% · BCE Loss: ${mlp.finalLoss.toFixed(4)}`,
      meta: {
        principle: 'Composes affine transformations and nonlinear activations across layers, trained via chain-rule backpropagation.',
        workflow: ['Forward pass computing layer pre-activations z^(l) and activations a^(l)', 'Evaluate binary cross-entropy loss at sigmoid output', 'Backpropagate error deltas δ^(l) via the multivariable chain rule', 'Update weights W^(l) and biases b^(l) with L2 decay'],
        pros: ['Universal function approximator for complex nonlinear manifolds', 'Learns hierarchical feature representations automatically'],
        cons: ['Non-convex optimization landscape', 'Lower interpretability on small tabular business datasets compared to Random Forest'],
        apps: 'Computer vision, speech recognition, natural language processing, nonlinear sensor fusion.',
      },
    };
  }, [algo, svmKernel, svmC, kVal, metric, xgbRounds, xgbLr, mlpHidden, mlpAct, mlpEpochs]);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 10 · Complete 11-Algorithm Suite (2D + 3D Auto-Rotating)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">kNN, SVM, Naive Bayes, K-Means, PCA, XGBoost &amp; Neural Networks</h1>
        <div className="flex flex-wrap gap-2 pt-1">
          {[
            { id: 'knn', label: '03 · kNN' },
            { id: 'svm', label: '06 · SVM' },
            { id: 'nb', label: '07 · Naive Bayes' },
            { id: 'kmeans', label: '08 · K-Means' },
            { id: 'pca', label: '09 · PCA' },
            { id: 'xgboost', label: '10 · XGBoost' },
            { id: 'mlp', label: '11 · Neural Network (MLP)' },
          ].map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setAlgo(item.id as ExplorerAlgoId)}
              className={`px-3.5 py-2 rounded-lg text-xs font-semibold border transition-colors ${
                algo === item.id
                  ? 'bg-gradient-to-r from-cyan-500/20 to-violet-500/20 border-cyan-400 text-cyan-100'
                  : 'bg-[#0B1326] border-slate-800 text-slate-300 hover:border-slate-600'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-8">
          <DualVizPanel
            title={view.title}
            subtitle={view.stat}
            render2D={() => (
              <PlotlyChart data={view.traces} layout={{ title: { text: view.title } }} height={400} ariaLabel={view.title} />
            )}
            scene3D={{ ...view.scene3D, height: 400 }}
          />
        </div>
        <div className="lg:col-span-4 nx-panel p-5 space-y-4">
          <h2 className="text-sm font-semibold text-slate-100">Algorithm Controls &amp; Formula</h2>
          <div className="p-3 rounded-lg bg-[#060B17] border border-slate-800">
            <MathTex tex={view.formula} block />
          </div>

          {algo === 'svm' && (
            <div className="space-y-3">
              <div className="flex gap-1.5">
                {(['linear', 'poly', 'rbf'] as SVMKernel[]).map((k) => (
                  <button key={k} type="button" onClick={() => setSvmKernel(k)} className={`flex-1 py-1.5 rounded text-xs font-medium border ${svmKernel === k ? 'bg-cyan-500/20 border-cyan-400 text-cyan-100' : 'bg-[#060B17] border-slate-800 text-slate-400'}`}>
                    {k.toUpperCase()}
                  </button>
                ))}
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="svm-c">Regularization C</label><span className="font-mono text-cyan-300">{svmC.toFixed(1)}</span></div>
                <input id="svm-c" type="range" className="nx-slider" min={0.2} max={5} step={0.2} value={svmC} onChange={(e) => setSvmC(Number(e.target.value))} />
              </div>
            </div>
          )}

          {(algo === 'knn' || algo === 'kmeans') && (
            <div className="space-y-3">
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="k-slider">{algo === 'knn' ? 'Neighbors k' : 'Clusters K'}</label><span className="font-mono text-cyan-300">{kVal}</span></div>
                <input id="k-slider" type="range" className="nx-slider" min={algo === 'knn' ? 1 : 2} max={algo === 'knn' ? 15 : 6} step={algo === 'knn' ? 2 : 1} value={kVal} onChange={(e) => setKVal(Number(e.target.value))} />
              </div>
              {algo === 'knn' && (
                <div className="flex gap-1.5">
                  {(['euclidean', 'manhattan'] as const).map((m) => (
                    <button key={m} type="button" onClick={() => setMetric(m)} className={`flex-1 py-1.5 rounded text-xs font-medium border ${metric === m ? 'bg-cyan-500/20 border-cyan-400 text-cyan-100' : 'bg-[#060B17] border-slate-800 text-slate-400'}`}>
                      {m}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {algo === 'xgboost' && (
            <div className="space-y-3">
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="xgb-rounds">Boosting Rounds (M)</label><span className="font-mono text-cyan-300">{xgbRounds}</span></div>
                <input id="xgb-rounds" type="range" className="nx-slider" min={4} max={40} step={2} value={xgbRounds} onChange={(e) => setXgbRounds(Number(e.target.value))} />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="xgb-lr">Shrinkage Rate (η)</label><span className="font-mono text-violet-300">{xgbLr.toFixed(2)}</span></div>
                <input id="xgb-lr" type="range" className="nx-slider" min={0.05} max={0.65} step={0.03} value={xgbLr} onChange={(e) => setXgbLr(Number(e.target.value))} />
              </div>
            </div>
          )}

          {algo === 'mlp' && (
            <div className="space-y-3">
              <div className="flex gap-1.5">
                {(['tanh', 'relu'] as HiddenActivation[]).map((act) => (
                  <button key={act} type="button" onClick={() => setMlpAct(act)} className={`flex-1 py-1.5 rounded text-xs font-medium border ${mlpAct === act ? 'bg-violet-500/25 border-violet-400 text-violet-100' : 'bg-[#060B17] border-slate-800 text-slate-400'}`}>
                    {act.toUpperCase()}
                  </button>
                ))}
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="mlp-h">Hidden Neurons</label><span className="font-mono text-cyan-300">{mlpHidden}</span></div>
                <input id="mlp-h" type="range" className="nx-slider" min={4} max={12} step={1} value={mlpHidden} onChange={(e) => setMlpHidden(Number(e.target.value))} />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1"><label htmlFor="mlp-ep">Training Epochs</label><span className="font-mono text-violet-300">{mlpEpochs}</span></div>
                <input id="mlp-ep" type="range" className="nx-slider" min={40} max={240} step={20} value={mlpEpochs} onChange={(e) => setMlpEpochs(Number(e.target.value))} />
              </div>
            </div>
          )}

          <div className="text-xs font-mono text-cyan-200 bg-[#060B17] p-3 rounded border border-slate-800">{view.stat}</div>
        </div>
      </div>

      <AlgoMetaCard {...view.meta} />
    </div>
  );
};
