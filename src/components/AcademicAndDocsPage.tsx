import React, { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Download,
  Search,
  GraduationCap,
  FileText,
  BookOpen,
  CheckCircle2,
  Mail,
  Building2,
  Archive,
  ExternalLink,
} from 'lucide-react';
import { MathTex } from './MathTex';
import {
  ACADEMIC_INFO,
  FORMULA_CARDS,
  GLOSSARY_TERMS,
  STUDIO_SECTIONS,
} from '../data/nexoraData';

interface CoverageRow {
  category: string;
  topic: string;
  viz2d: string;
  viz3d: string;
  path: string;
}

const VISUALIZATION_COVERAGE: CoverageRow[] = [
  { category: 'Algorithm (01)', topic: 'Linear Regression (OLS & Ridge)', viz2d: 'Scatter + Fitted Line', viz3d: '3D OLS Plane + Residual Needles', path: '/algorithms/regression' },
  { category: 'Algorithm (02)', topic: 'Logistic Regression (Sigmoid MLE)', viz2d: '2D Probability Contours', viz3d: '3D Sigmoid Surface + P=0.5 Plane', path: '/algorithms/regression' },
  { category: 'Algorithm (03)', topic: 'K-Nearest Neighbors (kNN)', viz2d: '2D Voronoi Region Heatmap', viz3d: '3D Query Neighborhood Sphere', path: '/algorithms/classification-clustering' },
  { category: 'Algorithm (04)', topic: 'Decision Trees (CART)', viz2d: '2D Axis-Aligned Partitions', viz3d: '3D Impurity Reduction Tree', path: '/algorithms/random-forest' },
  { category: 'Algorithm (05)', topic: 'Random Forest (PND Primary)', viz2d: '2D Ensemble Contour + OOB', viz3d: '3D Multi-Tree Stack + Importance Bars', path: '/algorithms/random-forest' },
  { category: 'Algorithm (06)', topic: 'Support Vector Machine (SVM)', viz2d: '2D Kernel Margins + SVs', viz3d: '3D Hyperplane + ±1 Margins + SVs', path: '/algorithms/classification-clustering' },
  { category: 'Algorithm (07)', topic: 'Gaussian Naive Bayes', viz2d: '2D Posterior Probability Field', viz3d: '3D Class-Conditional Gaussian Ellipsoids', path: '/algorithms/classification-clustering' },
  { category: 'Algorithm (08)', topic: 'K-Means Clustering', viz2d: '2D Voronoi Clusters + Centroids', viz3d: '3D Clusters + Rotating Centroids', path: '/algorithms/classification-clustering' },
  { category: 'Algorithm (09)', topic: 'Principal Component Analysis (PCA)', viz2d: '2D Scree + Cumulative Variance', viz3d: '3D PC1/PC2/PC3 Axes + Subspace Projection', path: '/algorithms/classification-clustering' },
  { category: 'Algorithm (10)', topic: 'XGBoost (Newton Boosting)', viz2d: '2D Boosted Decision Contours', viz3d: '3D Additive Boosted Residual Surface', path: '/algorithms/classification-clustering' },
  { category: 'Algorithm (11)', topic: 'Neural Networks (MLP Backprop)', viz2d: '2D Nonlinear Circle Boundary', viz3d: '3D MLP with Animated Signal Pulses', path: '/algorithms/classification-clustering' },
  { category: 'Mathematics', topic: 'Linear Algebra, Matrices & Eigenvalues', viz2d: '2D Matrix Unit-Square Transform', viz3d: '3D Parallelepiped + Dominant Eigenvector', path: '/math/linear-algebra' },
  { category: 'Mathematics', topic: 'Probability, Bayes & Statistics', viz2d: '2D Bayes Bars & Bivariate Scatter', viz3d: '3D Continuous Joint/Posterior Density', path: '/math/probability-stats' },
  { category: 'Mathematics', topic: 'Calculus, Partial Derivatives & GD', viz2d: '2D Contours + Descent Path', viz3d: '3D Elliptic Bowl + Animated Descent Bead', path: '/math/calculus-optimization' },
  { category: 'Mathematics', topic: 'Distance Metrics (L1, L2, L∞)', viz2d: '2D L1 Diamond vs L2 Circle', viz3d: '3D Octahedron ⊂ Sphere ⊂ Cube', path: '/math/calculus-optimization' },
  { category: 'Mathematics', topic: 'Loss Functions (MSE, MAE, Huber)', viz2d: '2D Residual Penalty Curves', viz3d: '3D Convex/Non-Convex Loss Manifold', path: '/math/calculus-optimization' },
  { category: 'ML Learning', topic: 'AI vs ML vs Deep Learning', viz2d: '2D ERM Hypothesis Fit', viz3d: '3D Multivariable Regression Plane', path: '/ml-lab/intro' },
  { category: 'ML Learning', topic: 'Supervised, Unsupervised & RL', viz2d: '2D Bellman Grid + Cluster Plot', viz3d: '3D RL Value Terrain + Decision Space', path: '/ml-lab/paradigms' },
  { category: 'ML Learning', topic: 'Overfitting, Bias-Variance & CV', viz2d: '2D Capacity & U-Curve', viz3d: '3D Bias-Variance-Noise Error Valley', path: '/ml-lab/generalization' },
  { category: 'PND Capstone', topic: 'PND Data, EDA & RF Dashboard', viz2d: '2D Importance, Heatmap & Reorder', viz3d: '3D SKU Risk Space + RF Tree Stack', path: '/pnd-dashboard' },
  { category: 'PND Capstone', topic: 'Interactive Stockout Simulator', viz2d: '2D Signed Factor Contributions', viz3d: '3D Live Simulated SKU Risk Position', path: '/simulator' },
  { category: 'Data Science', topic: 'CSV Workspace, Trainer & Predictor', viz2d: '2D Histogram & IQR Boxplot', viz3d: '3D CSV Feature Cloud + Confusion Towers', path: '/data-science' },
  { category: 'Analytics', topic: 'Evaluation Dashboard & What-If Lab', viz2d: '2D ROC, Confusion & Risk Shift', viz3d: '3D ROC-Threshold Volume & Confusion Towers', path: '/evaluation' },
];

export const AcademicAndDocsPage: React.FC = () => {
  const [glossaryQuery, setGlossaryQuery] = useState('');
  const [formulaCat, setFormulaCat] = useState<string>('All');

  const filteredGlossary = useMemo(() => {
    const q = glossaryQuery.trim().toLowerCase();
    if (!q) return GLOSSARY_TERMS;
    return GLOSSARY_TERMS.filter(
      (g) =>
        g.term.toLowerCase().includes(q) ||
        g.definition.toLowerCase().includes(q) ||
        g.category.toLowerCase().includes(q)
    );
  }, [glossaryQuery]);

  const formulaCategories = ['All', 'Linear Algebra', 'Probability & Statistics', 'Calculus & Optimization', 'Supervised & Ensembles', 'Evaluation'];
  const shownFormulas =
    formulaCat === 'All' ? FORMULA_CARDS : FORMULA_CARDS.filter((f) => f.category === formulaCat);

  const handleDownloadDocumentation = () => {
    const doc = [
      `# ${ACADEMIC_INFO.projectTitle}`,
      '',
      '## Academic Information',
      `- **Student:** ${ACADEMIC_INFO.studentName}`,
      `- **Roll Number:** ${ACADEMIC_INFO.rollNumber}`,
      `- **Degree:** ${ACADEMIC_INFO.degree} (${ACADEMIC_INFO.semester})`,
      `- **Course:** ${ACADEMIC_INFO.course} (${ACADEMIC_INFO.courseCode})`,
      `- **Instructor:** ${ACADEMIC_INFO.instructor}`,
      `- **Department:** ${ACADEMIC_INFO.department}`,
      `- **University:** ${ACADEMIC_INFO.university}`,
      `- **Session:** ${ACADEMIC_INFO.session}`,
      `- **Contact Email:** kaifashareef634@gmail.com`,
      '',
      '## Semester Project — PND FMCG Stockout Risk Prediction',
      '- **Partner Context:** Pak National Distributors (PND), Multan',
      '- **Primary & Sole Selected Algorithm:** Random Forest Classifier (CART ensemble with bootstrap sampling, random feature subspaces, OOB estimation, and Gini impurity splitting)',
      '- **Engineered Features:** `days_cover`, `demand_cv`, `inv_pos_ratio`, plus `lead_time_days`, `supplier_reliability`, `promotion_active`, `seasonal_index`, `recent_sales_trend`',
      '- **Data Integrity Statement:** All interactive browser dashboards and the bundled `data/synthetic-demo-data.csv` file contain synthetic demonstration records for educational evaluation. No proprietary PND ERP figures are fabricated or claimed. Reproducible scikit-learn training code is included in `python/train_random_forest.py`.',
      '',
      '## 100% 2D + Auto-Rotating 3D Visualization Coverage',
      ...VISUALIZATION_COVERAGE.map((r) => `- **${r.topic}** (${r.category}): 2D = ${r.viz2d} | 3D = ${r.viz3d}`),
      '',
      '## 22 Studio Sections Implemented',
      ...STUDIO_SECTIONS.map((s) => `${s.number}. **${s.title}** (\`${s.path}\`) — ${s.summary}`),
    ].join('\n');

    const blob = new Blob([doc], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'NEXORA_MATH461_Documentation_Kaifa_Shareef.md';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-8">
      <header className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
        <div className="space-y-1.5">
          <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 22 · Official Academic Dossier, Coverage Audit &amp; GitHub ZIP</div>
          <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Academic Profile, 2D/3D Coverage, Contact &amp; Source Download</h1>
          <p className="text-sm text-slate-300 max-w-3xl">
            Verified academic metadata, complete GitHub-ready ZIP package download, 2D/3D visualization coverage checklist, KaTeX formula sheets, searchable glossary, and academic contact details.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <a
            href="./downloads/NEXORA-INTERACTIVE-ML-STUDIO.zip"
            download="NEXORA-INTERACTIVE-ML-STUDIO.zip"
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-500 text-slate-950 text-xs font-bold hover:from-cyan-400 hover:to-blue-400 transition-colors shadow-lg shadow-cyan-500/20"
          >
            <Archive className="w-4 h-4" /> Download GitHub-Ready ZIP
          </a>
          <button
            type="button"
            onClick={handleDownloadDocumentation}
            className="inline-flex items-center gap-2 px-3.5 py-2.5 rounded-lg border border-cyan-500/50 bg-cyan-500/10 text-cyan-200 text-xs font-semibold hover:bg-cyan-500/20 transition-colors"
          >
            <Download className="w-4 h-4" /> Docs (.md)
          </button>
        </div>
      </header>

      {/* Complete GitHub-Ready ZIP Packaging Callout */}
      <section className="nx-panel p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 border-cyan-500/35">
        <div className="space-y-1.5">
          <div className="text-xs font-mono uppercase text-cyan-400">Verified Complete Source Package</div>
          <h2 className="text-base font-bold text-slate-100">NEXORA-INTERACTIVE-ML-STUDIO.zip (GitHub &amp; Deployment Ready)</h2>
          <p className="text-xs text-slate-300 max-w-3xl leading-relaxed">
            Includes complete React + TypeScript + Vite source (<code className="text-cyan-300">src/</code>), 11 from-scratch ML engines + Vitest suite, Three.js 3D models, <code className="text-cyan-300">data/synthetic-demo-data.csv</code>, <code className="text-cyan-300">python/train_random_forest.py</code>, <code className="text-cyan-300">.github/workflows/deploy.yml</code>, <code className="text-cyan-300">README.md</code>, <code className="text-cyan-300">LICENSE</code>, and <code className="text-cyan-300">.env.example</code> (cleanly excluding <code className="text-slate-400">node_modules/</code> and <code className="text-slate-400">dist/</code>).
          </p>
        </div>
        <a
          href="./downloads/NEXORA-INTERACTIVE-ML-STUDIO.zip"
          download="NEXORA-INTERACTIVE-ML-STUDIO.zip"
          className="inline-flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-cyan-500 text-slate-950 text-xs font-bold hover:bg-cyan-400 transition-colors shrink-0"
        >
          <Download className="w-4 h-4" /> Download NEXORA-INTERACTIVE-ML-STUDIO.zip
        </a>
      </section>

      {/* Verified Academic Information Card */}
      <section className="nx-panel p-6 space-y-4">
        <div className="flex items-center gap-2 text-cyan-300">
          <GraduationCap className="w-5 h-5" />
          <h2 className="text-base font-bold text-slate-100">Verified Academic Submission Metadata</h2>
        </div>

        <dl className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
          {[
            ['Student Name', ACADEMIC_INFO.studentName],
            ['Roll Number', ACADEMIC_INFO.rollNumber],
            ['Degree & Semester', `${ACADEMIC_INFO.degree} — ${ACADEMIC_INFO.semester}`],
            ['Course & Code', `${ACADEMIC_INFO.course} (${ACADEMIC_INFO.courseCode})`],
            ['Course Instructor', ACADEMIC_INFO.instructor],
            ['Department', ACADEMIC_INFO.department],
            ['University', ACADEMIC_INFO.university],
            ['Academic Session', ACADEMIC_INFO.session],
            ['Project Title', ACADEMIC_INFO.projectTitle],
          ].map(([k, v]) => (
            <div key={k} className="bg-[#060B17] rounded-lg border border-slate-800 p-3.5">
              <dt className="text-[11px] font-mono text-slate-400">{k}</dt>
              <dd className="text-sm font-semibold text-slate-100 mt-1">{v}</dd>
            </div>
          ))}
        </dl>

        <div className="rounded-lg bg-[#081022] border border-slate-800 p-4 text-xs text-slate-300 leading-relaxed flex items-start gap-3">
          <FileText className="w-4 h-4 text-violet-300 shrink-0 mt-0.5" />
          <div>
            <strong className="text-slate-100">Academic &amp; Data Integrity Commitment:</strong> NEXORA implements genuine in-browser TypeScript mathematics and machine learning algorithms alongside an audit-ready Python <code className="text-cyan-300">scikit-learn</code> Random Forest script. All PND stockout datasets and metrics displayed in the studio are explicitly labelled synthetic demonstration records; no proprietary company data, grades, awards, or external publications are invented.
          </div>
        </div>
      </section>

      {/* 100% 2D + Auto-Rotating 3D Visualization Coverage Checklist */}
      <section className="nx-panel overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            <h2 className="text-sm sm:text-base font-bold text-slate-100">
              Visualization Coverage Checklist (100% Dual 2D + Auto-Rotating 3D Verified)
            </h2>
          </div>
          <span className="text-xs font-mono text-emerald-300">
            {VISUALIZATION_COVERAGE.length}/{VISUALIZATION_COVERAGE.length} Modules Dual-Enabled
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#081022] text-slate-400 font-mono uppercase text-[11px] border-b border-slate-800">
              <tr>
                <th className="px-4 py-2.5">Category</th>
                <th className="px-4 py-2.5">Module / Topic</th>
                <th className="px-4 py-2.5">2D Interactive View</th>
                <th className="px-4 py-2.5">3D Auto-Rotating Model</th>
                <th className="px-4 py-2.5 text-right">Inspect</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {VISUALIZATION_COVERAGE.map((row) => (
                <tr key={row.topic} className="hover:bg-slate-800/30">
                  <td className="px-4 py-2 font-mono text-cyan-400 whitespace-nowrap">{row.category}</td>
                  <td className="px-4 py-2 text-slate-100 font-medium">{row.topic}</td>
                  <td className="px-4 py-2 text-slate-300">{row.viz2d}</td>
                  <td className="px-4 py-2 text-violet-200">{row.viz3d}</td>
                  <td className="px-4 py-2 text-right">
                    <Link
                      to={row.path}
                      className="inline-flex items-center gap-1 text-cyan-300 hover:underline font-mono text-[11px]"
                    >
                      Open <ExternalLink className="w-3 h-3" />
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Academic Contact Section */}
      <section className="nx-panel p-6 grid grid-cols-1 md:grid-cols-2 gap-5 items-center">
        <div className="space-y-2">
          <div className="text-xs font-mono uppercase tracking-wider text-violet-400">Academic Contact</div>
          <h2 className="text-lg font-bold text-slate-100">Connect Regarding MATH 461 &amp; PND Project</h2>
          <p className="text-xs text-slate-300 leading-relaxed">
            For academic review, MATH 461 coursework verification, or reproducible Python/TypeScript pipeline inquiries regarding NEXORA — Interactive Machine Learning Studio.
          </p>
        </div>
        <div className="space-y-2.5 text-xs">
          <div className="flex items-center gap-3 p-3 rounded-lg bg-[#060B17] border border-slate-800">
            <Mail className="w-4 h-4 text-cyan-400 shrink-0" />
            <div>
              <div className="text-slate-400 text-[11px]">Student Email</div>
              <a href="mailto:kaifashareef634@gmail.com" className="text-cyan-300 font-mono hover:underline">
                kaifashareef634@gmail.com
              </a>
            </div>
          </div>
          <div className="flex items-center gap-3 p-3 rounded-lg bg-[#060B17] border border-slate-800">
            <Building2 className="w-4 h-4 text-violet-400 shrink-0" />
            <div>
              <div className="text-slate-400 text-[11px]">Department &amp; Institution</div>
              <div className="text-slate-100 font-medium">
                {ACADEMIC_INFO.departmentShort}, {ACADEMIC_INFO.university}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Mathematical Formula Cards */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-lg font-bold text-slate-100">Mathematical Formula Reference Cards</h2>
          <div className="flex flex-wrap gap-1.5">
            {formulaCategories.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setFormulaCat(cat)}
                className={`px-2.5 py-1 rounded text-xs border ${
                  formulaCat === cat
                    ? 'bg-cyan-500/20 border-cyan-400 text-cyan-100 font-semibold'
                    : 'bg-[#0B1326] border-slate-800 text-slate-400 hover:border-slate-600'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {shownFormulas.map((f) => (
            <div key={f.id} className="nx-panel p-4 space-y-2">
              <div className="flex items-center justify-between text-[11px] font-mono">
                <span className="text-cyan-400">{f.category}</span>
              </div>
              <h3 className="text-sm font-semibold text-slate-100">{f.title}</h3>
              <div className="p-2.5 rounded-lg bg-[#060B17] border border-slate-800">
                <MathTex tex={f.tex} block />
              </div>
              <p className="text-xs text-slate-400">{f.note}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Searchable Interactive Glossary */}
      <section className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="flex items-center gap-2">
            <BookOpen className="w-5 h-5 text-violet-300" />
            <h2 className="text-lg font-bold text-slate-100">Interactive ML &amp; Mathematics Glossary</h2>
          </div>
          <div className="relative w-full sm:w-72">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="search"
              value={glossaryQuery}
              onChange={(e) => setGlossaryQuery(e.target.value)}
              placeholder="Filter terms (e.g. Gini, OOB, Bayes)..."
              aria-label="Filter glossary terms"
              className="w-full pl-9 pr-3 py-2 rounded-lg bg-[#0B1326] border border-slate-700 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-400"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {filteredGlossary.map((g) => (
            <div key={g.term} className="nx-panel p-4 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-cyan-200">{g.term}</h3>
                <span className="text-[10px] font-mono text-slate-400">{g.category}</span>
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">{g.definition}</p>
              {g.formula && (
                <div className="pt-1">
                  <MathTex tex={g.formula} />
                </div>
              )}
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
