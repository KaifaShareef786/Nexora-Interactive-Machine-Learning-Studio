import React, { useState } from 'react';
import { MathTex } from './MathTex';
import { InteractiveScene3D, type SceneVariant } from './InteractiveScene3D';

interface GallerySceneSpec {
  id: SceneVariant;
  code: string;
  title: string;
  formula: string;
  explanation: string;
  axes: [string, string, string];
  p1Label: string;
  p1Display: (v: number) => string;
  p2Label: string;
  p2Display: (v: number) => string;
  defaultP1: number;
  defaultP2: number;
  limitationNote?: string;
}

const FLAGSHIP_SCENES: GallerySceneSpec[] = [
  {
    id: 'decision-space',
    code: 'A',
    title: '3D ML Decision Space',
    formula: String.raw`\hat{y}(\mathbf{x}) = \mathbb{I}\!\left(f(x_1, x_2, x_3) \ge 0\right)`,
    explanation: 'Three-dimensional feature space with interactive X1, X2, X3 axes, colored class clouds, and a curved 3D separating decision surface.',
    axes: ['Feature X1', 'Feature X3', 'Feature X2'],
    p1Label: 'Boundary Curvature / Tilt',
    p1Display: (v) => ((v - 0.5) * 1.1).toFixed(2),
    p2Label: 'Class Dispersion (σ)',
    p2Display: (v) => (0.35 + v * 0.6).toFixed(2),
    defaultP1: 0.55,
    defaultP2: 0.45,
  },
  {
    id: 'linear-regression',
    code: 'B',
    title: '3D Linear Regression Plane',
    formula: String.raw`\hat{y} = w_0 + w_1 x_1 + w_2 x_2, \quad \min_{\mathbf{w}}\sum_{i=1}^n (y_i - \hat{y}_i)^2`,
    explanation: 'Solves the exact 3×3 Ordinary Least Squares Normal Equation in real time over X1, X2, and Target Y, rendering the fitted plane and crimson residual error vectors.',
    axes: ['X1', 'Target Y', 'X2'],
    p1Label: 'True X1 Slope',
    p1Display: (v) => (0.45 + (v - 0.5) * 0.9).toFixed(2),
    p2Label: 'Observation Noise (σ)',
    p2Display: (v) => (0.12 + v * 0.65).toFixed(2),
    defaultP1: 0.6,
    defaultP2: 0.3,
  },
  {
    id: 'logistic-regression',
    code: 'C',
    title: '3D Logistic Regression Surface',
    formula: String.raw`P(y=1 \mid x_1, x_2) = \frac{1}{1 + e^{-(w_1 x_1 + w_2 x_2 + b)}}`,
    explanation: 'Displays the continuous 3D sigmoid probability manifold rising smoothly from 0 to 1, intersected by the amber P = 0.50 classification decision plane.',
    axes: ['X1', 'P(y=1|x)', 'X2'],
    p1Label: 'Sigmoid Steepness (‖w‖)',
    p1Display: (v) => (0.8 + v * 2.4).toFixed(2),
    p2Label: 'Decision Bias (b)',
    p2Display: (v) => ((v - 0.5) * 2.0).toFixed(2),
    defaultP1: 0.55,
    defaultP2: 0.5,
  },
  {
    id: 'svm-hyperplane',
    code: 'D',
    title: '3D Support Vector Machine',
    formula: String.raw`\mathbf{w}^\top \mathbf{x} + b = 0, \quad \text{Margin} = \frac{2}{\|\mathbf{w}\|_2}`,
    explanation: 'Max-margin separating hyperplane (cyan), parallel ±1 violet margin planes, positive/negative classes, and pulsing wireframe halos marking active support vectors.',
    axes: ['X1', 'X3', 'X2'],
    p1Label: 'Hyperplane Tilt',
    p1Display: (v) => ((v - 0.5) * 1.1).toFixed(2),
    p2Label: 'Margin Half-Width',
    p2Display: (v) => (0.32 + v * 0.72).toFixed(2),
    defaultP1: 0.62,
    defaultP2: 0.45,
  },
  {
    id: 'pca-projection',
    code: 'E',
    title: '3D PCA Dimensionality Reduction',
    formula: String.raw`\Sigma \mathbf{v}_k = \lambda_k \mathbf{v}_k, \quad \mathbf{Z} = \tilde{\mathbf{X}}[\mathbf{v}_1, \mathbf{v}_2]`,
    explanation: 'Computes exact 3×3 covariance eigendecomposition via Jacobi rotations, rendering PC1, PC2, PC3 axes and smoothly projecting 3D points onto the 2D principal subspace.',
    axes: ['X1', 'X3', 'X2'],
    p1Label: 'Anisotropy Stretch',
    p1Display: (v) => (1.2 + v * 2.0).toFixed(2),
    p2Label: '3D → 2D Projection Blend',
    p2Display: (v) => `${Math.round(v * 100)}%`,
    defaultP1: 0.55,
    defaultP2: 0.35,
  },
  {
    id: 'kmeans-clusters',
    code: 'F',
    title: '3D K-Means Clustering',
    formula: String.raw`J = \sum_{k=1}^{K}\sum_{\mathbf{x}_i \in C_k}\|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2`,
    explanation: 'Runs genuine 3D K-Means clustering with rotating octahedral centroids, point-to-centroid tethers, and an interactive iteration slider to step through convergence.',
    axes: ['X1', 'X3', 'X2'],
    p1Label: 'Clusters (K)',
    p1Display: (v) => `${Math.max(2, Math.min(5, Math.round(2 + v * 3)))}`,
    p2Label: 'Iteration Step',
    p2Display: (v) => `Iter ${Math.max(1, Math.min(12, Math.round(1 + v * 11)))}`,
    defaultP1: 0.35,
    defaultP2: 0.8,
  },
  {
    id: 'decision-tree-rf',
    code: 'G',
    title: '3D Decision Tree & Random Forest',
    formula: String.raw`\hat{P}_{\text{RF}}(y=1 \mid \mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} h_b(\mathbf{x})`,
    explanation: 'Spatial 3D CART/Random Forest hierarchy displaying Gini impurity reduction from amber root to cyan/emerald leaves alongside 3D feature importance towers.',
    axes: ['Split Space', 'Tree Depth', 'Feature Imp.'],
    p1Label: 'Max Tree Depth',
    p1Display: (v) => `Depth ${Math.max(2, Math.min(4, Math.round(2 + v * 2)))}`,
    p2Label: 'Ensemble Trees Displayed',
    p2Display: (v) => `${Math.max(1, Math.min(3, Math.round(1 + v * 2)))} Tree(s)`,
    defaultP1: 0.5,
    defaultP2: 0.5,
  },
  {
    id: 'neural-network',
    code: 'H',
    title: '3D Neural Network (Live Signals)',
    formula: String.raw`\mathbf{a}^{(l)} = \sigma\!\left(\mathbf{W}^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}\right)`,
    explanation: '3D Multi-Layer Perceptron topology with input, hidden, and output layers, signed synaptic weights, and continuously animated forward-propagating signal pulses.',
    axes: ['Layer Depth', 'Neuron Index', 'Spatial Z'],
    p1Label: 'Hidden Layer Width',
    p1Display: (v) => `${Math.max(3, Math.min(7, Math.round(3 + v * 4)))} Neurons`,
    p2Label: 'Hidden Layers',
    p2Display: (v) => `${Math.max(1, Math.min(3, Math.round(1 + v * 2)))} Layer(s)`,
    defaultP1: 0.5,
    defaultP2: 0.5,
    limitationNote: 'Spatial Z offsets separate neurons visually for unobstructed layer inspection; full MLP weights reside in matrix space R^(m×n).',
  },
  {
    id: 'gradient-descent',
    code: 'I',
    title: '3D Gradient Descent Trajectory',
    formula: String.raw`\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta \nabla \mathcal{L}(\mathbf{w}^{(t)})`,
    explanation: 'Exact gradient descent optimization path on an elliptic paraboloid with an animated traveling bead illustrating convergence speed vs learning-rate oscillation.',
    axes: ['w1', 'Loss L(w)', 'w2'],
    p1Label: 'Learning Rate (η)',
    p1Display: (v) => (0.04 + v * 0.36).toFixed(2),
    p2Label: 'Iteration Count',
    p2Display: (v) => `${Math.max(8, Math.round(10 + v * 24))} Steps`,
    defaultP1: 0.3,
    defaultP2: 0.5,
  },
  {
    id: 'pnd-stockout-surface',
    code: 'J',
    title: '3D PND FMCG Stockout Space',
    formula: String.raw`\text{Risk} = f_{\text{RF}}\!\left(\text{Days Cover},\;\text{Demand CV},\;\text{Lead Time}\right)`,
    explanation: 'Maps the 18 synthetic demonstration FMCG SKUs for Pak National Distributors (Multan) in 3D inventory-risk coordinates with live hover diagnostics.',
    axes: ['Days Cover', 'Lead Time (d)', 'Demand CV'],
    p1Label: 'Scene Focus',
    p1Display: (v) => `${Math.round(v * 100)}%`,
    p2Label: 'Risk Plane Tilt',
    p2Display: (v) => `${Math.round(v * 100)}%`,
    defaultP1: 0.5,
    defaultP2: 0.5,
    limitationNote: 'Visualizes 3 primary engineered features of the 8-feature PND Random Forest synthetic demonstration dataset.',
  },
];

export const Visualization3DLab: React.FC = () => {
  const [activeId, setActiveId] = useState<SceneVariant>('decision-space');
  const activeSpec = FLAGSHIP_SCENES.find((s) => s.id === activeId) ?? FLAGSHIP_SCENES[0];
  const [p1, setP1] = useState<number>(activeSpec.defaultP1);
  const [p2, setP2] = useState<number>(activeSpec.defaultP2);

  const selectScene = (spec: GallerySceneSpec) => {
    setActiveId(spec.id);
    setP1(spec.defaultP1);
    setP2(spec.defaultP2);
  };

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">
          Section 12 · Elite Three.js WebGL Spatial Gallery (Auto-Rotating by Default)
        </div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">
          Advanced 3D Visualization Laboratory
        </h1>
        <p className="text-sm text-slate-300 max-w-4xl">
          Every 3D model renders with genuine three-dimensional perspective, labeled X/Y/Z coordinate axes, legends, raycasted hover tooltips, and continuous automatic rotation enabled by default. Drag or touch to rotate, scroll or pinch to zoom, pause auto-rotation, or adjust live mathematical parameters.
        </p>
      </header>

      {/* Flagship 10-Scene Selector Grid (A–J) */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
        {FLAGSHIP_SCENES.map((s) => {
          const active = s.id === activeId;
          return (
            <button
              key={s.id}
              type="button"
              onClick={() => selectScene(s)}
              className={`text-left px-3.5 py-2.5 rounded-xl border transition-all ${
                active
                  ? 'bg-gradient-to-br from-cyan-500/20 to-violet-500/20 border-cyan-400/70 text-cyan-100 shadow-lg shadow-cyan-950/40'
                  : 'bg-[#0B1326] border-slate-800 text-slate-300 hover:border-cyan-500/40'
              }`}
            >
              <div className="text-[11px] font-mono text-cyan-400">MODEL {s.code}</div>
              <div className="text-xs sm:text-sm font-semibold mt-0.5 leading-snug">{s.title}</div>
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-8">
          <InteractiveScene3D
            variant={activeSpec.id}
            title={`Model ${activeSpec.code}: ${activeSpec.title}`}
            p1={p1}
            p2={p2}
            height={470}
            axisLabels={activeSpec.axes}
            limitationNote={activeSpec.limitationNote}
          />
        </div>

        <aside className="lg:col-span-4 space-y-4">
          <div className="nx-panel p-5 space-y-4">
            <h2 className="text-base font-semibold text-slate-100">Live 3D Parameters</h2>

            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <label htmlFor="viz3d-p1" className="text-slate-300">{activeSpec.p1Label}</label>
                <span className="font-mono text-cyan-300 tabular-nums">{activeSpec.p1Display(p1)}</span>
              </div>
              <input
                id="viz3d-p1"
                type="range"
                className="nx-slider"
                min={0}
                max={1}
                step={0.02}
                value={p1}
                onChange={(e) => setP1(Number(e.target.value))}
              />
            </div>

            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <label htmlFor="viz3d-p2" className="text-slate-300">{activeSpec.p2Label}</label>
                <span className="font-mono text-violet-300 tabular-nums">{activeSpec.p2Display(p2)}</span>
              </div>
              <input
                id="viz3d-p2"
                type="range"
                className="nx-slider"
                min={0}
                max={1}
                step={0.02}
                value={p2}
                onChange={(e) => setP2(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="nx-panel p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-100">Mathematical Formulation</h3>
            <div className="p-3 rounded-lg bg-[#060B17] border border-slate-800">
              <MathTex tex={activeSpec.formula} block />
            </div>
            <p className="text-xs leading-relaxed text-slate-300">{activeSpec.explanation}</p>
            <div className="pt-2 border-t border-slate-800 text-[11px] text-slate-400 space-y-1">
              <div><strong className="text-cyan-300">Axes:</strong> {activeSpec.axes.join(' · ')}</div>
              <div><strong className="text-violet-300">Performance Guard:</strong> Auto-pauses WebGL loop when scrolled off-screen or tab is hidden.</div>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
};
