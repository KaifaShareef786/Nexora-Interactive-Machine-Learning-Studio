import React, { useMemo, useState } from 'react';
import type { PlotlyTrace } from 'plotly.js-dist-min';
import { MathTex } from './MathTex';
import { PlotlyChart } from './PlotlyChart';
import { DualVizPanel } from './DualVizPanel';
import { SeededRNG } from '../lib/rng';
import { CB_PALETTE } from '../lib/plotlyTheme';

/* =========================================================================
   SECTION 5: LINEAR ALGEBRA (VECTORS, MATRICES, MULTIPLICATION, EIGENVALUES)
   ========================================================================= */
export const LinearAlgebraPage: React.FC = () => {
  const [a, setA] = useState(1.4);
  const [b, setB] = useState(0.5);
  const [c, setC] = useState(-0.3);
  const [d, setD] = useState(1.1);

  const linalg = useMemo(() => {
    const det = a * d - b * c;
    const tr = a + d;
    const disc = tr * tr - 4 * det;
    const eigText =
      disc >= 0
        ? `λ₁ = ${((tr + Math.sqrt(disc)) / 2).toFixed(2)}, λ₂ = ${((tr - Math.sqrt(disc)) / 2).toFixed(2)} (real)`
        : `λ = ${(tr / 2).toFixed(2)} ± ${(Math.sqrt(-disc) / 2).toFixed(2)}i (complex rotation)`;

    const square = [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
      [0, 0],
    ];
    const transformed = square.map(([x, y]) => [a * x + b * y, c * x + d * y]);

    const traces: PlotlyTrace[] = [
      { type: 'scatter', mode: 'lines', name: 'Unit Square', x: square.map((p) => p[0]), y: square.map((p) => p[1]), line: { color: '#64748b', dash: 'dot', width: 2 } },
      { type: 'scatter', mode: 'lines', fill: 'toself', fillcolor: 'rgba(34,211,238,0.16)', name: 'Transformed A·S', x: transformed.map((p) => p[0]), y: transformed.map((p) => p[1]), line: { color: CB_PALETTE[0], width: 2.5 } },
      { type: 'scatter', mode: 'lines+markers', name: 'A·e₁ (col 1)', x: [0, a], y: [0, c], line: { color: CB_PALETTE[3], width: 3 }, marker: { size: 7 } },
      { type: 'scatter', mode: 'lines+markers', name: 'A·e₂ (col 2)', x: [0, b], y: [0, d], line: { color: CB_PALETTE[1], width: 3 }, marker: { size: 7 } },
    ];
    return { det, tr, eigText, traces };
  }, [a, b, c, d]);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 05 · Mathematical Foundations (2D + 3D Interactive)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Linear Algebra: Vectors, Matrices, Multiplication &amp; Eigenvalues</h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Manipulate matrix entries live to observe how linear transformations stretch, shear, and scale space in both 2D area |det(A)| and 3D parallelepiped volume with invariant eigenvector directions.
        </p>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7">
          <DualVizPanel
            title="Matrix Transformation y = Ax & Eigenvector Space"
            subtitle={`det(A) = ${linalg.det.toFixed(2)} | trace(A) = ${linalg.tr.toFixed(2)} | ${linalg.eigText}`}
            render2D={() => (
              <PlotlyChart
                data={linalg.traces}
                layout={{
                  title: { text: '2D Geometric Action of Matrix Multiplication y = Ax' },
                  xaxis: { title: 'x₁', range: [-3.2, 3.2] },
                  yaxis: { title: 'x₂', range: [-3.2, 3.2], scaleanchor: 'x' },
                }}
                height={400}
                ariaLabel="2D linear transformation of unit square by matrix A"
              />
            )}
            scene3D={{
              variant: 'linear-algebra-transform',
              title: '3D Matrix Basis Transformation & Dominant Eigenvector',
              p1: Math.max(0, Math.min(1, (a + 1) / 3)),
              p2: Math.max(0, Math.min(1, (b + 1.5) / 3)),
              height: 400,
              limitationNote: 'Extends the 2×2 interactive matrix into a 3×3 spatial block transform to visualize 3D basis deformation and volume scaling |det(A)|.',
            }}
          />
        </div>

        <aside className="lg:col-span-5 space-y-4">
          <div className="nx-panel p-5 space-y-4">
            <h2 className="text-sm font-semibold text-slate-100">Matrix Entries A ∈ ℝ²ˣ²</h2>
            <MathTex
              tex={String.raw`\mathbf{A} = \begin{bmatrix} ${a.toFixed(1)} & ${b.toFixed(1)} \\ ${c.toFixed(1)} & ${d.toFixed(1)} \end{bmatrix}, \quad \det(\mathbf{A}) = ${linalg.det.toFixed(2)}`}
              block
            />
            <div className="grid grid-cols-2 gap-3">
              {[
                { id: 'la-a', label: 'a₁₁', val: a, set: setA },
                { id: 'la-b', label: 'a₁₂', val: b, set: setB },
                { id: 'la-c', label: 'a₂₁', val: c, set: setC },
                { id: 'la-d', label: 'a₂₂', val: d, set: setD },
              ].map((s) => (
                <div key={s.id}>
                  <div className="flex justify-between text-xs mb-1">
                    <label htmlFor={s.id} className="text-slate-300 font-mono">{s.label}</label>
                    <span className="font-mono text-cyan-300 tabular-nums">{s.val.toFixed(1)}</span>
                  </div>
                  <input id={s.id} type="range" className="nx-slider" min={-2} max={2} step={0.1} value={s.val} onChange={(e) => s.set(Number(e.target.value))} />
                </div>
              ))}
            </div>
          </div>

          <div className="nx-panel p-5 space-y-2.5">
            <h3 className="text-sm font-semibold text-cyan-300">Matrix Multiplication, Eigenvalues &amp; Eigenvectors</h3>
            <MathTex tex={String.raw`(\mathbf{A}\mathbf{B})_{ij} = \sum_{k=1}^{m} A_{ik} B_{kj}, \quad \mathbf{A}\mathbf{v} = \lambda \mathbf{v}`} block />
            <div className="text-xs font-mono text-violet-300 bg-[#060B17] p-2.5 rounded border border-slate-800">{linalg.eigText}</div>
            <p className="text-xs text-slate-300">
              In Machine Learning, design matrices <MathTex tex={String.raw`\mathbf{X}\in\mathbb{R}^{n\times d}`} /> represent datasets, neural layers multiply weights <MathTex tex={String.raw`\mathbf{W}\mathbf{x}`} />, and PCA diagonalizes symmetric covariance <MathTex tex={String.raw`\Sigma`} />.
            </p>
          </div>
        </aside>
      </div>
    </div>
  );
};

/* =========================================================================
   SECTION 6: PROBABILITY, BAYES' THEOREM & STATISTICS (2D + 3D)
   ========================================================================= */
export const ProbabilityStatsPage: React.FC = () => {
  const [prior, setPrior] = useState(0.2);
  const [sensitivity, setSensitivity] = useState(0.88);
  const [falsePos, setFalsePos] = useState(0.12);
  const [targetRho, setTargetRho] = useState(0.75);

  const bayes = useMemo(() => {
    const pEvidence = sensitivity * prior + falsePos * (1 - prior);
    const posterior = pEvidence > 0 ? (sensitivity * prior) / pEvidence : 0;
    const traces: PlotlyTrace[] = [
      {
        type: 'bar',
        x: ['Prior P(Risk)', 'Likelihood P(Alert|Risk)', 'Evidence P(Alert)', 'Posterior P(Risk|Alert)'],
        y: [prior, sensitivity, pEvidence, posterior],
        marker: { color: [CB_PALETTE[4], CB_PALETTE[1], CB_PALETTE[3], CB_PALETTE[0]] },
        text: [prior, sensitivity, pEvidence, posterior].map((v) => `${(v * 100).toFixed(1)}%`),
        textposition: 'outside',
      },
    ];
    return { pEvidence, posterior, traces };
  }, [prior, sensitivity, falsePos]);

  const stats = useMemo(() => {
    const rng = new SeededRNG(461);
    const n = 70;
    const xs: number[] = [];
    const ys: number[] = [];
    for (let i = 0; i < n; i++) {
      const u = rng.normal(0, 1);
      const v = rng.normal(0, 1);
      const x = u * 10 + 50;
      const y = (targetRho * u + Math.sqrt(Math.max(0, 1 - targetRho * targetRho)) * v) * 10 + 50;
      xs.push(x);
      ys.push(y);
    }
    const meanX = xs.reduce((a, b) => a + b, 0) / n;
    const meanY = ys.reduce((a, b) => a + b, 0) / n;
    const sortedX = [...xs].sort((a, b) => a - b);
    const medianX = 0.5 * (sortedX[n / 2 - 1] + sortedX[n / 2]);
    const varX = xs.reduce((s, v) => s + (v - meanX) ** 2, 0) / (n - 1);
    const varY = ys.reduce((s, v) => s + (v - meanY) ** 2, 0) / (n - 1);
    const covXY = xs.reduce((s, v, i) => s + (v - meanX) * (ys[i] - meanY), 0) / (n - 1);
    const corr = covXY / Math.sqrt(varX * varY);

    const traces: PlotlyTrace[] = [
      { type: 'scatter', mode: 'markers', name: 'Bivariate Samples', x: xs, y: ys, marker: { color: CB_PALETTE[0], size: 7 } },
    ];
    return { meanX, medianX, varX, covXY, corr, traces };
  }, [targetRho]);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 06 · Mathematical Foundations (2D + 3D Interactive)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Probability Theory, Bayes&apos; Theorem &amp; Descriptive Statistics</h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Interactive Bayesian belief updating and bivariate covariance/correlation modeling with both 2D analytical plots and 3D continuous joint probability density surfaces.
        </p>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="space-y-4">
          <div className="nx-panel p-5 space-y-3">
            <h2 className="text-base font-semibold text-cyan-300">Interactive Bayes&apos; Theorem Updater</h2>
            <MathTex tex={String.raw`P(H \mid E) = \frac{P(E \mid H)\,P(H)}{P(E \mid H)\,P(H) + P(E \mid \neg H)\,P(\neg H)}`} block />
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="b-prior" className="text-slate-300">Prior P(H)</label>
                  <span className="font-mono text-cyan-300">{(prior * 100).toFixed(0)}%</span>
                </div>
                <input id="b-prior" type="range" className="nx-slider" min={0.02} max={0.8} step={0.02} value={prior} onChange={(e) => setPrior(Number(e.target.value))} />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="b-sens" className="text-slate-300">P(E | H)</label>
                  <span className="font-mono text-violet-300">{(sensitivity * 100).toFixed(0)}%</span>
                </div>
                <input id="b-sens" type="range" className="nx-slider" min={0.2} max={0.99} step={0.01} value={sensitivity} onChange={(e) => setSensitivity(Number(e.target.value))} />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="b-fp" className="text-slate-300">P(E | ¬H)</label>
                  <span className="font-mono text-amber-300">{(falsePos * 100).toFixed(0)}%</span>
                </div>
                <input id="b-fp" type="range" className="nx-slider" min={0.01} max={0.6} step={0.01} value={falsePos} onChange={(e) => setFalsePos(Number(e.target.value))} />
              </div>
            </div>
          </div>

          <DualVizPanel
            title="Bayes' Posterior & 3D Density Surface"
            subtitle={`Posterior P(Risk | Alert) = ${(bayes.posterior * 100).toFixed(1)}% · Toggle 3D to view continuous Bayesian posterior density.`}
            render2D={() => (
              <PlotlyChart
                data={bayes.traces}
                layout={{ yaxis: { title: 'Probability', range: [0, 1.12] }, margin: { l: 48, r: 16, t: 24, b: 48 } }}
                height={300}
                ariaLabel="Bayes theorem probability bars"
              />
            )}
            scene3D={{
              variant: 'probability-bayes',
              title: '3D Bayesian Posterior Probability Density',
              p1: 0.5 + (bayes.posterior - 0.5) * 0.6,
              p2: 0.3 + prior * 0.6,
              height: 300,
              limitationNote: 'Visualizes a continuous bivariate Bayesian posterior bell over two correlated risk signals.',
            }}
          />
        </div>

        <div className="space-y-4">
          <div className="nx-panel p-5 space-y-3">
            <h2 className="text-base font-semibold text-violet-300">Statistics: Mean, Median, Variance, Covariance &amp; Correlation</h2>
            <MathTex tex={String.raw`\operatorname{Cov}(X,Y)=\frac{1}{n-1}\sum (x_i-\bar{x})(y_i-\bar{y}), \quad r=\frac{\operatorname{Cov}(X,Y)}{s_X s_Y}`} block />
            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="st-rho" className="text-slate-300">Target Correlation ρ</label>
                <span className="font-mono text-cyan-300">{targetRho.toFixed(2)}</span>
              </div>
              <input id="st-rho" type="range" className="nx-slider" min={-0.95} max={0.95} step={0.05} value={targetRho} onChange={(e) => setTargetRho(Number(e.target.value))} />
            </div>
            <div className="grid grid-cols-3 gap-2 text-center">
              <div className="bg-[#060B17] rounded-lg p-2 border border-slate-800">
                <div className="text-[11px] text-slate-400">Mean / Med</div>
                <div className="text-xs font-mono text-cyan-300 mt-0.5 tabular-nums">{stats.meanX.toFixed(1)} / {stats.medianX.toFixed(1)}</div>
              </div>
              <div className="bg-[#060B17] rounded-lg p-2 border border-slate-800">
                <div className="text-[11px] text-slate-400">Var(X)</div>
                <div className="text-xs font-mono text-violet-300 mt-0.5 tabular-nums">{stats.varX.toFixed(1)}</div>
              </div>
              <div className="bg-[#060B17] rounded-lg p-2 border border-slate-800">
                <div className="text-[11px] text-slate-400">Cov / r</div>
                <div className="text-xs font-mono text-emerald-300 mt-0.5 tabular-nums">{stats.covXY.toFixed(1)} / {stats.corr.toFixed(2)}</div>
              </div>
            </div>
          </div>

          <DualVizPanel
            title="Bivariate Correlation — 2D Scatter & 3D Joint Density"
            subtitle="Switch to 3D View to observe how correlation ρ rotates and elongates the joint Gaussian peak."
            render2D={() => (
              <PlotlyChart
                data={stats.traces}
                layout={{ xaxis: { title: 'Feature X' }, yaxis: { title: 'Feature Y' }, margin: { l: 48, r: 16, t: 24, b: 44 } }}
                height={300}
                ariaLabel="Bivariate correlation scatter plot"
              />
            )}
            scene3D={{
              variant: 'probability-bayes',
              title: '3D Bivariate Joint Distribution f(x, y)',
              p1: (targetRho + 1) / 2,
              p2: 0.45,
              height: 300,
            }}
          />
        </div>
      </div>
    </div>
  );
};

/* =========================================================================
   SECTION 7: CALCULUS, PARTIAL DERIVATIVES, OPTIMIZATION, DISTANCE METRICS & LOSS FUNCTIONS
   ========================================================================= */
export const CalculusMetricsPage: React.FC = () => {
  const [lr, setLr] = useState(0.18);
  const [px, setPx] = useState(2.2);
  const [py, setPy] = useState(1.6);
  const [ripple, setRipple] = useState(0.45);

  const calc = useMemo(() => {
    let x = 2.6;
    let y = 1.9;
    const wx: number[] = [x];
    const wy: number[] = [y];
    for (let t = 0; t < 18; t++) {
      x -= lr * x;
      y -= lr * (2.8 * y);
      wx.push(Math.max(-3.5, Math.min(3.5, x)));
      wy.push(Math.max(-3.5, Math.min(3.5, y)));
    }
    const grid = Array.from({ length: 30 }, (_, i) => -3 + (6 * i) / 29);
    const z = grid.map((yv) => grid.map((xv) => 0.5 * xv * xv + 1.4 * yv * yv));

    const traces: PlotlyTrace[] = [
      { type: 'contour', x: grid, y: grid, z, colorscale: 'Cividis', opacity: 0.45, showscale: false, name: 'Loss Contours' },
      { type: 'scatter', mode: 'lines+markers', name: `GD Path (η=${lr.toFixed(2)})`, x: wx, y: wy, line: { color: CB_PALETTE[0], width: 2.5 }, marker: { size: 6, color: CB_PALETTE[3] } },
    ];
    return { traces, finalLoss: 0.5 * x * x + 1.4 * y * y };
  }, [lr]);

  const metrics = useMemo(() => {
    const l2 = Math.hypot(px, py);
    const l1 = Math.abs(px) + Math.abs(py);
    const theta = Array.from({ length: 81 }, (_, i) => (2 * Math.PI * i) / 80);
    const traces: PlotlyTrace[] = [
      { type: 'scatter', mode: 'lines', name: 'L₂ Unit Circle (Euclidean)', x: theta.map((t) => Math.cos(t)), y: theta.map((t) => Math.sin(t)), line: { color: CB_PALETTE[0], width: 2.5 } },
      { type: 'scatter', mode: 'lines', name: 'L₁ Unit Diamond (Manhattan)', x: [1, 0, -1, 0, 1], y: [0, 1, 0, -1, 0], line: { color: CB_PALETTE[1], width: 2.5 } },
      { type: 'scatter', mode: 'lines+markers', name: 'Euclidean Segment', x: [0, px], y: [0, py], line: { color: CB_PALETTE[2], width: 2.5 }, marker: { size: 8 } },
      { type: 'scatter', mode: 'lines', name: 'Manhattan Path', x: [0, px, px], y: [0, 0, py], line: { color: CB_PALETTE[3], dash: 'dash', width: 2.5 } },
    ];
    return { l2, l1, traces };
  }, [px, py]);

  const lossComparison = useMemo(() => {
    const errs = Array.from({ length: 61 }, (_, i) => -3 + (6 * i) / 60);
    const delta = 1.0;
    const traces: PlotlyTrace[] = [
      { type: 'scatter', mode: 'lines', name: 'MSE (L2): e²', x: errs, y: errs.map((e) => e * e), line: { color: CB_PALETTE[0], width: 2.5 } },
      { type: 'scatter', mode: 'lines', name: 'MAE (L1): |e|', x: errs, y: errs.map((e) => Math.abs(e)), line: { color: CB_PALETTE[1], width: 2.5 } },
      { type: 'scatter', mode: 'lines', name: 'Huber (δ=1)', x: errs, y: errs.map((e) => (Math.abs(e) <= delta ? 0.5 * e * e : delta * (Math.abs(e) - 0.5 * delta))), line: { color: CB_PALETTE[2], width: 2.5, dash: 'dash' } },
    ];
    return traces;
  }, []);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 07 · Mathematical Foundations (2D + 3D Interactive)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Calculus, Partial Derivatives, Optimization, Distance Metrics &amp; Loss Functions</h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Inspect partial derivatives and gradient descent convergence, Euclidean vs Manhattan metric unit balls, and convex vs non-convex loss landscapes in both 2D and 3D.
        </p>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="space-y-4">
          <div className="nx-panel p-5 space-y-3">
            <h2 className="text-base font-semibold text-cyan-300">Partial Derivatives &amp; Gradient Descent</h2>
            <MathTex tex={String.raw`\nabla \mathcal{L}(w_1,w_2)=\begin{bmatrix}\frac{\partial \mathcal{L}}{\partial w_1} \\ \frac{\partial \mathcal{L}}{\partial w_2}\end{bmatrix}=\begin{bmatrix}w_1 \\ 2.8 w_2\end{bmatrix}`} block />
            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="calc-lr" className="text-slate-300">Step Size η (oscillates above 0.70)</label>
                <span className="font-mono text-cyan-300">{lr.toFixed(2)}</span>
              </div>
              <input id="calc-lr" type="range" className="nx-slider" min={0.04} max={0.76} step={0.02} value={lr} onChange={(e) => setLr(Number(e.target.value))} />
            </div>
          </div>

          <DualVizPanel
            title="Gradient Descent — 2D Contours & 3D Elliptic Bowl"
            subtitle={`Final loss after 18 steps: ${calc.finalLoss.toFixed(5)}`}
            render2D={() => (
              <PlotlyChart
                data={calc.traces}
                layout={{ xaxis: { title: 'w₁', range: [-3.2, 3.2] }, yaxis: { title: 'w₂', range: [-3.2, 3.2] } }}
                height={320}
                ariaLabel="2D gradient descent contour trajectory"
              />
            )}
            scene3D={{
              variant: 'gradient-descent',
              title: '3D Gradient Descent Trajectory on Paraboloid',
              p1: Math.min(1, lr / 0.76),
              p2: 0.55,
              height: 320,
            }}
          />
        </div>

        <div className="space-y-4">
          <div className="nx-panel p-5 space-y-3">
            <h2 className="text-base font-semibold text-violet-300">Distance Metrics: Euclidean (L₂) vs Manhattan (L₁)</h2>
            <MathTex tex={String.raw`d_2(\mathbf{0},\mathbf{p})=\sqrt{p_x^2+p_y^2}=${metrics.l2.toFixed(2)}, \quad d_1(\mathbf{0},\mathbf{p})=|p_x|+|p_y|=${metrics.l1.toFixed(2)}`} block />
            <div className="grid grid-cols-2 gap-3">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="dist-x" className="text-slate-300">Point pₓ</label>
                  <span className="font-mono text-cyan-300">{px.toFixed(1)}</span>
                </div>
                <input id="dist-x" type="range" className="nx-slider" min={-2.5} max={2.5} step={0.1} value={px} onChange={(e) => setPx(Number(e.target.value))} />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="dist-y" className="text-slate-300">Point pᵧ</label>
                  <span className="font-mono text-violet-300">{py.toFixed(1)}</span>
                </div>
                <input id="dist-y" type="range" className="nx-slider" min={-2.5} max={2.5} step={0.1} value={py} onChange={(e) => setPy(Number(e.target.value))} />
              </div>
            </div>
          </div>

          <DualVizPanel
            title="Norm Unit Balls — 2D Circle/Diamond & 3D Sphere/Octahedron"
            subtitle="Switch to 3D View to compare L₁ Octahedron ⊂ L₂ Euclidean Sphere ⊂ L∞ Cube."
            render2D={() => (
              <PlotlyChart
                data={metrics.traces}
                layout={{ xaxis: { title: 'x₁', range: [-2.8, 2.8] }, yaxis: { title: 'x₂', range: [-2.8, 2.8], scaleanchor: 'x' } }}
                height={320}
                ariaLabel="Euclidean versus Manhattan distance geometry"
              />
            )}
            scene3D={{
              variant: 'distance-metrics',
              title: '3D Minkowski Norm Unit Balls (L1, L2, L∞)',
              p1: 0.5,
              p2: 0.5,
              height: 320,
            }}
          />
        </div>
      </div>

      {/* Dedicated Loss Functions Module (2D + 3D) */}
      <div className="space-y-3">
        <div className="nx-panel p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="space-y-1">
            <h2 className="text-base font-semibold text-emerald-300">Loss Functions: MSE, MAE, Huber &amp; Non-Convex Optimization Surfaces</h2>
            <p className="text-xs text-slate-300">
              Compare how quadratic penalties amplify outliers while Huber transitions smoothly to linear L₁ slopes, and inspect 3D non-convex ripple basins.
            </p>
          </div>
          <div className="w-full sm:w-56">
            <div className="flex justify-between text-xs mb-1">
              <label htmlFor="loss-ripple" className="text-slate-300">3D Non-Convex Ripple</label>
              <span className="font-mono text-cyan-300">{ripple.toFixed(2)}</span>
            </div>
            <input id="loss-ripple" type="range" className="nx-slider" min={0} max={1} step={0.05} value={ripple} onChange={(e) => setRipple(Number(e.target.value))} />
          </div>
        </div>

        <DualVizPanel
          title="Loss Functions — 2D Residual Penalty Curves & 3D Parameter Loss Landscape"
          subtitle="Toggle 3D View to rotate the multi-modal loss surface L(w₁, w₂) with local minima."
          render2D={() => (
            <PlotlyChart
              data={lossComparison}
              layout={{ title: { text: '2D Loss Penalty vs Prediction Error e = y - ŷ' }, xaxis: { title: 'Residual Error e' }, yaxis: { title: 'Loss ℓ(e)' } }}
              height={330}
              ariaLabel="Comparison of MSE, MAE, and Huber loss functions"
            />
          )}
          scene3D={{
            variant: 'loss-manifold',
            title: '3D Convex vs Non-Convex Parameter Loss Surface',
            p1: 0.35,
            p2: ripple,
            height: 330,
          }}
        />
      </div>
    </div>
  );
};
