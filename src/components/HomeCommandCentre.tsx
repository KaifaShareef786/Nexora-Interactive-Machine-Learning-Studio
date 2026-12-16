import React from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Box,
  Cpu,
  BarChart3,
  PackageCheck,
  Sparkles,
  BookOpen,
  Layers,
  Activity,
} from 'lucide-react';
import { HeroScene3D } from './HeroScene3D';
import { ACADEMIC_INFO, STUDIO_SECTIONS, type StudioGroup } from '../data/nexoraData';

interface HomeCommandCentreProps {
  completedIds: string[];
}

const GROUPS: StudioGroup[] = [
  'ML & Math Labs',
  'Algorithm Explorer',
  'Visual & 3D Studios',
  'PND Capstone & Data',
  'AI & Academic',
];

export const HomeCommandCentre: React.FC<HomeCommandCentreProps> = ({ completedIds }) => {
  const completionPct = Math.round((completedIds.length / STUDIO_SECTIONS.length) * 100);

  return (
    <div className="space-y-10">
      {/* Hero Intelligence Command Centre */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-7 items-center pt-2">
        <div className="lg:col-span-6 space-y-5">
          <div className="inline-flex items-center gap-2.5 text-xs font-mono text-cyan-300">
            <span>{ACADEMIC_INFO.courseCode}</span>
            <span className="text-slate-600">·</span>
            <span>{ACADEMIC_INFO.departmentShort}, BZU Multan</span>
            <span className="text-slate-600">·</span>
            <span>{ACADEMIC_INFO.session}</span>
          </div>

          <h1 className="text-3xl sm:text-4xl lg:text-[42px] font-extrabold tracking-tight text-slate-50 leading-[1.12]">
            NEXORA — Interactive{' '}
            <span className="bg-gradient-to-r from-cyan-300 via-blue-400 to-violet-400 bg-clip-text text-transparent">
              Machine Learning Studio
            </span>
          </h1>

          <p className="text-sm sm:text-base text-slate-300 leading-relaxed max-w-xl">
            An interactive BS Mathematics academic research laboratory uniting rigorous mathematical formulations, live browser-computed Machine Learning engines, 2D/3D spatial visualizations, and the{' '}
            <strong className="text-cyan-200 font-semibold">PND FMCG Stockout Risk Prediction</strong> capstone powered by Random Forest.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link
              to="/ml-lab/intro"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-cyan-500 text-slate-950 text-sm font-bold hover:bg-cyan-400 transition-colors shadow-lg shadow-cyan-500/20"
            >
              Explore Studio <ArrowRight className="w-4 h-4" />
            </Link>
            <Link
              to="/pnd-dashboard"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[#0D1830] border border-cyan-500/45 text-cyan-200 text-sm font-semibold hover:bg-cyan-500/15 transition-colors"
            >
              View PND Project <PackageCheck className="w-4 h-4" />
            </Link>
            <Link
              to="/viz-3d"
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg border border-slate-700/90 text-slate-200 text-sm font-medium hover:border-violet-400/70 hover:text-violet-200 transition-colors"
            >
              3D Lab <Box className="w-4 h-4" />
            </Link>
          </div>

          {/* Academic attribution compact strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3 border-t border-slate-800/80 text-xs">
            <div>
              <div className="text-slate-500 text-[11px]">Student</div>
              <div className="text-slate-100 font-semibold mt-0.5">{ACADEMIC_INFO.studentName}</div>
              <div className="font-mono text-cyan-400 text-[11px]">{ACADEMIC_INFO.rollNumber}</div>
            </div>
            <div>
              <div className="text-slate-500 text-[11px]">Program</div>
              <div className="text-slate-100 font-semibold mt-0.5">{ACADEMIC_INFO.degree}</div>
              <div className="text-slate-400 text-[11px]">{ACADEMIC_INFO.semester}</div>
            </div>
            <div>
              <div className="text-slate-500 text-[11px]">Instructor</div>
              <div className="text-slate-100 font-semibold mt-0.5">{ACADEMIC_INFO.instructor}</div>
              <div className="text-slate-400 text-[11px]">{ACADEMIC_INFO.courseCode}</div>
            </div>
            <div>
              <div className="text-slate-500 text-[11px]">Studio Progress</div>
              <div className="text-cyan-300 font-mono font-bold mt-0.5 tabular-nums">
                {completedIds.length}/{STUDIO_SECTIONS.length} ({completionPct}%)
              </div>
              <div className="w-full h-1.5 rounded-full bg-slate-800 mt-1 overflow-hidden">
                <div className="h-full bg-gradient-to-r from-cyan-400 to-violet-400" style={{ width: `${completionPct}%` }} />
              </div>
            </div>
          </div>
        </div>

        {/* Interactive 3D Scientific Visualization */}
        <div className="lg:col-span-6">
          <HeroScene3D />
        </div>
      </section>

      {/* Meaningful Studio Capabilities Bar */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          { icon: Layers, label: 'Studio Modules', value: '22', sub: '100% Dual 2D + Auto-Rotating 3D', to: '/academic', color: 'text-cyan-300' },
          { icon: Cpu, label: 'Live ML Engines', value: '11', sub: 'OLS, Logistic, kNN, Trees, RF, SVM, NB, k-Means, PCA, XGBoost, MLP', to: '/algorithms/classification-clustering', color: 'text-blue-300' },
          { icon: Box, label: 'Distinct 3D Models', value: '22', sub: 'Auto-rotating Three.js WebGL scenes', to: '/viz-3d', color: 'text-violet-300' },
          { icon: BarChart3, label: 'Interactive 2D Lab', value: '12+', sub: 'Live Plotly.js analytical canvases', to: '/viz-2d', color: 'text-emerald-300' },
        ].map((stat) => {
          const Icon = stat.icon;
          return (
            <Link key={stat.label} to={stat.to} className="nx-panel nx-panel-hover p-4 flex flex-col justify-between group">
              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-400">{stat.label}</span>
                <Icon className={`w-4 h-4 ${stat.color}`} />
              </div>
              <div className={`text-3xl font-extrabold font-mono tabular-nums mt-2 ${stat.color}`}>{stat.value}</div>
              <div className="text-xs text-slate-400 mt-1 group-hover:text-slate-200 transition-colors">{stat.sub}</div>
            </Link>
          );
        })}
      </section>

      {/* PND Capstone Spotlight */}
      <section className="nx-panel p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
        <div className="lg:col-span-8 space-y-2.5">
          <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">
            Featured Semester Project · Pak National Distributors (Multan)
          </div>
          <h2 className="text-xl sm:text-2xl font-bold text-slate-100">
            FMCG Stockout Risk Prediction using Random Forest
          </h2>
          <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
            Engineered around real-world FMCG replenishment mechanics—computing <code className="text-cyan-300">days_cover</code>,{' '}
            <code className="text-cyan-300">demand_cv</code>, and <code className="text-cyan-300">inv_pos_ratio</code>—with a live browser Random Forest dashboard, interactive SKU simulator, synthetic demonstration dataset (<code className="text-slate-200">data/synthetic-demo-data.csv</code>), and audit-ready scikit-learn training pipeline (<code className="text-slate-200">python/train_random_forest.py</code>).
          </p>
        </div>
        <div className="lg:col-span-4 flex flex-col sm:flex-row lg:flex-col gap-2.5">
          <Link to="/pnd-project" className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-cyan-500/15 border border-cyan-400/60 text-cyan-100 text-xs font-semibold hover:bg-cyan-500/25">
            <BookOpen className="w-4 h-4" /> Project Overview &amp; Data Input
          </Link>
          <Link to="/pnd-dashboard" className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-cyan-500 text-slate-950 text-xs font-bold hover:bg-cyan-400">
            <Activity className="w-4 h-4" /> Random Forest Risk Dashboard
          </Link>
          <Link to="/simulator" className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg border border-slate-700 text-slate-200 text-xs font-semibold hover:border-violet-400">
            <Sparkles className="w-4 h-4 text-violet-300" /> Interactive Stockout Simulator
          </Link>
        </div>
      </section>

      {/* Complete 22-Section Interactive Directory */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <h2 className="text-xl font-bold text-slate-100">Complete 22-Section Laboratory Directory</h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Every module in NEXORA computes live in the browser and tracks completion progress locally.
            </p>
          </div>
          <Link to="/academic" className="text-xs text-cyan-300 hover:underline">
            View Academic Profile &amp; Documentation →
          </Link>
        </div>

        <div className="space-y-5">
          {GROUPS.map((groupName) => {
            const items = STUDIO_SECTIONS.filter((s) => s.group === groupName);
            return (
              <div key={groupName} className="space-y-2.5">
                <h3 className="text-xs font-mono uppercase tracking-wider text-slate-400">{groupName}</h3>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                  {items.map((sec) => {
                    const done = completedIds.includes(sec.id);
                    return (
                      <Link
                        key={sec.id}
                        to={sec.path}
                        className="nx-panel nx-panel-hover p-4 flex flex-col justify-between gap-2"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-[11px] font-mono text-cyan-400">
                            {String(sec.number).padStart(2, '0')}
                          </span>
                          {done && (
                            <span className="text-[10px] font-mono text-emerald-300">COMPLETED</span>
                          )}
                        </div>
                        <div>
                          <div className="text-sm font-semibold text-slate-100 leading-snug">{sec.title}</div>
                          <p className="text-xs text-slate-400 mt-1 line-clamp-2 leading-relaxed">{sec.summary}</p>
                        </div>
                      </Link>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
