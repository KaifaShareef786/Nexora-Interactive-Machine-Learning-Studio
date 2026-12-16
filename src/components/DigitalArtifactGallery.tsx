import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight } from 'lucide-react';
import { MathTex } from './MathTex';

interface ArtifactItem {
  id: string;
  category: '3D Scientific Model' | 'Interactive Chart' | 'Algorithm Workflow' | 'Project Demo' | 'Mathematical Diagram';
  title: string;
  description: string;
  purpose: string;
  formula: string;
  to: string;
}

const ARTIFACTS: ArtifactItem[] = [
  {
    id: 'art-hero-3d',
    category: '3D Scientific Model',
    title: 'Interactive Neural-Tensor Orbital Assembly',
    description: 'Real-time Three.js metallic core, eigen-plane orbital rings, and raycasted conceptual nodes.',
    purpose: 'Communicates the unity of linear algebra, optimization manifolds, and ensemble learning on entry.',
    formula: String.raw`\Sigma\mathbf{v}=\lambda\mathbf{v} \;\oplus\; \hat{P}_{\text{RF}}(y\mid\mathbf{x})`,
    to: '/',
  },
  {
    id: 'art-3d-suite',
    category: '3D Scientific Model',
    title: '8-Scene WebGL Spatial ML Laboratory',
    description: 'Loss Manifold, SVM Hyperplane, Neural Net, PCA, K-Means, Decision Tree, Gradient Descent, and 3D Data.',
    purpose: 'Builds geometric intuition in three dimensions where 2D plots cannot show curvature or separating planes.',
    formula: String.raw`\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta\nabla\mathcal{L}(\mathbf{w}^{(t)})`,
    to: '/viz-3d',
  },
  {
    id: 'art-pnd-rf',
    category: 'Project Demo',
    title: 'PND FMCG Stockout Risk Random Forest Dashboard',
    description: 'End-to-end synthetic FMCG inventory triage for Pak National Distributors, Multan.',
    purpose: 'Demonstrates how bootstrap ensembles transform engineered stock ratios into actionable Low/Medium/High alerts.',
    formula: String.raw`\text{inv\_pos\_ratio}=\frac{S_{\text{cur}}+S_{\text{transit}}}{\bar{D}\cdot L}`,
    to: '/pnd-dashboard',
  },
  {
    id: 'art-rf-studio',
    category: 'Algorithm Workflow',
    title: 'Single Tree vs Random Forest Variance Comparator',
    description: 'Live side-by-side CART decision regions, OOB error convergence, and per-tree majority vote inspector.',
    purpose: 'Proves empirically why bagging + feature subsampling suppresses decision-boundary variance.',
    formula: String.raw`\operatorname{Var}(\bar{h}) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2`,
    to: '/algorithms/random-forest',
  },
  {
    id: 'art-2d-charts',
    category: 'Interactive Chart',
    title: '12-Chart Plotly.js 2D Analytical Suite',
    description: 'Interactive regressions, SVM margins, PCA scree, confusion matrix, correlation heatmap, and loss curves.',
    purpose: 'Enables parameter sensitivity inspection across every foundational supervised and unsupervised method.',
    formula: String.raw`r_{ij} = \frac{\operatorname{Cov}(X_i, X_j)}{\sigma_{X_i}\sigma_{X_j}}`,
    to: '/viz-2d',
  },
  {
    id: 'art-animations',
    category: 'Algorithm Workflow',
    title: '6-Engine Stepwise Execution Animator',
    description: 'Play/Pause/Step-Forward replay of Random Forest growth, CART splitting, K-Means, GD, SMO SVM, and PCA.',
    purpose: 'Exposes the internal mathematical iterations rather than treating algorithms as black boxes.',
    formula: String.raw`\Delta G = G(S) - \frac{|S_L|}{|S|}G(S_L) - \frac{|S_R|}{|S|}G(S_R)`,
    to: '/animations',
  },
  {
    id: 'art-linalg',
    category: 'Mathematical Diagram',
    title: 'Live 2×2 Matrix Transformation & Eigenvalue Lab',
    description: 'Interactive unit-square mapping computing exact determinant scaling and real/complex eigenvalues.',
    purpose: 'Connects BS Mathematics linear algebra directly to covariance eigenspaces and neural weight matrices.',
    formula: String.raw`\det(\mathbf{A}-\lambda\mathbf{I}) = 0`,
    to: '/math/linear-algebra',
  },
  {
    id: 'art-bayes',
    category: 'Mathematical Diagram',
    title: 'Bayesian Posterior Updater & Metric Geometry',
    description: 'Live Bayes rule alert calibration and Euclidean (L2) vs Manhattan (L1) unit-ball geometry.',
    purpose: 'Illustrates probabilistic decision calibration and norm geometry underlying kNN and regularization.',
    formula: String.raw`P(H\mid E)=\frac{P(E\mid H)P(H)}{P(E)}`,
    to: '/math/probability-stats',
  },
  {
    id: 'art-simulator',
    category: 'Project Demo',
    title: 'Interactive SKU Stockout Risk Simulator',
    description: '9-slider live inference workbench with perturbation-based factor contribution bars.',
    purpose: 'Allows evaluators and supply-chain learners to stress-test hypothetical FMCG SKU scenarios safely.',
    formula: String.raw`\hat{P}_{\text{RF}}(Y=1\mid \mathbf{x}) \in [0, 1]`,
    to: '/simulator',
  },
];

const CATEGORIES = ['All', '3D Scientific Model', 'Interactive Chart', 'Algorithm Workflow', 'Project Demo', 'Mathematical Diagram'] as const;

export const DigitalArtifactGallery: React.FC = () => {
  const [filter, setFilter] = useState<(typeof CATEGORIES)[number]>('All');
  const shown = filter === 'All' ? ARTIFACTS : ARTIFACTS.filter((a) => a.category === filter);

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 21 · Curated Interactive Artifacts</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Digital Artifact Gallery</h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Every visual diagram, 3D WebGL scene, algorithm workflow, and PND demonstration tool built inside NEXORA—linking mathematical definitions directly to live interactive execution.
        </p>
      </header>

      <div className="flex flex-wrap gap-2">
        {CATEGORIES.map((cat) => (
          <button
            key={cat}
            type="button"
            onClick={() => setFilter(cat)}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition-colors ${
              filter === cat
                ? 'bg-cyan-500/15 border-cyan-400 text-cyan-100'
                : 'bg-[#0B1326] border-slate-800 text-slate-300 hover:border-slate-600'
            }`}
          >
            {cat}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {shown.map((art) => (
          <article key={art.id} className="nx-panel nx-panel-hover p-5 flex flex-col justify-between gap-4">
            <div className="space-y-2.5">
              <div className="text-[11px] font-mono text-cyan-400">{art.category}</div>
              <h2 className="text-base font-bold text-slate-100 leading-snug">{art.title}</h2>
              <p className="text-xs text-slate-300 leading-relaxed">{art.description}</p>
              <div className="p-2.5 rounded-lg bg-[#060B17] border border-slate-800">
                <MathTex tex={art.formula} block />
              </div>
              <p className="text-[11px] text-slate-400 leading-relaxed">
                <strong className="text-slate-200">Educational Purpose:</strong> {art.purpose}
              </p>
            </div>

            <Link
              to={art.to}
              className="inline-flex items-center justify-between px-3.5 py-2 rounded-lg bg-cyan-500/10 border border-cyan-500/35 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/20 transition-colors"
            >
              Open Live Artifact
              <ArrowUpRight className="w-3.5 h-3.5" />
            </Link>
          </article>
        ))}
      </div>
    </div>
  );
};
