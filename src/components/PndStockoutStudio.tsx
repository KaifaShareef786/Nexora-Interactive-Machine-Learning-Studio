import React, { useMemo, useState } from 'react';
import type { PlotlyTrace } from 'plotly.js-dist-min';
import { Link } from 'react-router-dom';
import { AlertTriangle, Download, Plus, RotateCcw, Copy, Check, ArrowRight, ShieldCheck } from 'lucide-react';
import { PlotlyChart } from './PlotlyChart';
import { DualVizPanel } from './DualVizPanel';
import { MathTex } from './MathTex';
import { ACADEMIC_INFO, PND_SYNTHETIC_SKUS, PYTHON_RF_SCRIPT, type PndSkuRecord } from '../data/nexoraData';
import {
  PND_FEATURE_NAMES,
  engineerPndFeatures,
  predictPndSku,
  trainPndRandomForest,
  type RiskTier,
} from '../lib/pndEngine';
import { CB_PALETTE } from '../lib/plotlyTheme';

function pearson(a: number[], b: number[]): number {
  const n = a.length;
  const ma = a.reduce((s, v) => s + v, 0) / n;
  const mb = b.reduce((s, v) => s + v, 0) / n;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < n; i++) {
    const xa = a[i] - ma;
    const xb = b[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  return da * db > 1e-12 ? num / Math.sqrt(da * db) : 0;
}

const SyntheticNoticeBanner: React.FC = () => (
  <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-4 py-3 flex items-start gap-3">
    <AlertTriangle className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" />
    <div className="text-xs text-amber-100/95 leading-relaxed">
      <strong className="font-semibold text-amber-200">Synthetic Demonstration Data Notice:</strong> All inventory records, risk scores, and Random Forest metrics shown below are computed from <code className="text-amber-200 font-mono">data/synthetic-demo-data.csv</code> and a seeded synthetic FMCG cohort for academic demonstration. They do <strong>not</strong> represent confidential Pak National Distributors (PND) ERP records.
    </div>
  </div>
);

/* =========================================================================
   SECTION 14: PND STOCKOUT RISK — PROJECT OVERVIEW, DATA INPUT & ANALYSIS
   ========================================================================= */
export const PndProjectDataPage: React.FC = () => {
  const [skus, setSkus] = useState<PndSkuRecord[]>(PND_SYNTHETIC_SKUS);
  const [newSkuName, setNewSkuName] = useState('Basmati Rice Pack 5kg');
  const [newCategory, setNewCategory] = useState('Staples');
  const [newDemand, setNewDemand] = useState(110);
  const [newStock, setNewStock] = useState(290);
  const [newInTransit, setNewInTransit] = useState(50);
  const [newLeadTime, setNewLeadTime] = useState(5);
  const [newReliability, setNewReliability] = useState(0.76);
  const [newPromo, setNewPromo] = useState(1);

  const handleAddSku = (e: React.FormEvent) => {
    e.preventDefault();
    const id = `CUSTOM-${String(skus.length + 1).padStart(3, '0')}`;
    const eng = engineerPndFeatures({
      avg_daily_demand: newDemand,
      demand_std: Math.round(newDemand * 0.22),
      current_stock: newStock,
      in_transit_stock: newInTransit,
      lead_time_days: newLeadTime,
      supplier_reliability: newReliability,
      promotion_active: newPromo,
      seasonal_index: newPromo ? 1.24 : 1.05,
      recent_sales_trend: newPromo ? 0.18 : 0.05,
    });
    const record: PndSkuRecord = {
      sku_id: id,
      product_name: newSkuName.trim() || 'Custom Synthetic SKU',
      category: newCategory,
      avg_daily_demand: newDemand,
      demand_std: Math.round(newDemand * 0.22),
      current_stock: newStock,
      in_transit_stock: newInTransit,
      lead_time_days: newLeadTime,
      supplier_reliability: newReliability,
      promotion_active: newPromo,
      seasonal_index: newPromo ? 1.24 : 1.05,
      recent_sales_trend: newPromo ? 0.18 : 0.05,
      stockout_risk_label: eng.inv_pos_ratio < 1.0 ? 1 : 0,
    };
    setSkus((prev) => [record, ...prev]);
  };

  const eda = useMemo(() => {
    const engineeredRows = skus.map((s) => ({ sku: s, eng: engineerPndFeatures(s) }));
    const catMap = new Map<string, { stock: number; demand: number; count: number }>();
    for (const s of skus) {
      const cur = catMap.get(s.category) ?? { stock: 0, demand: 0, count: 0 };
      cur.stock += s.current_stock;
      cur.demand += s.avg_daily_demand;
      cur.count += 1;
      catMap.set(s.category, cur);
    }
    const categories = Array.from(catMap.keys());
    const catTraces: PlotlyTrace[] = [
      { type: 'bar', name: 'Total Current Stock', x: categories, y: categories.map((c) => catMap.get(c)!.stock), marker: { color: CB_PALETTE[0] } },
      { type: 'bar', name: '5-Day Projected Demand', x: categories, y: categories.map((c) => catMap.get(c)!.demand * 5), marker: { color: CB_PALETTE[3] } },
    ];

    const vectors = engineeredRows.map((r) => r.eng.vector);
    const cols = PND_FEATURE_NAMES.map((_, i) => vectors.map((v) => v[i]));
    const corrZ = cols.map((a) => cols.map((b) => Number(pearson(a, b).toFixed(2))));
    const corrTrace: PlotlyTrace[] = [
      {
        type: 'heatmap',
        x: [...PND_FEATURE_NAMES],
        y: [...PND_FEATURE_NAMES],
        z: corrZ,
        zmin: -1,
        zmax: 1,
        colorscale: 'RdBu',
        reversescale: true,
        text: corrZ.map((r) => r.map((v) => v.toFixed(2))),
        texttemplate: '%{text}',
        textfont: { size: 9 },
      },
    ];
    return { engineeredRows, catTraces, corrTrace };
  }, [skus]);

  return (
    <div className="space-y-6">
      <header className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
        <div className="space-y-1.5">
          <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 14 · Main Semester Project (MATH 461)</div>
          <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">
            PND FMCG Stockout Risk Prediction — Data Input &amp; Analysis
          </h1>
          <p className="text-sm text-slate-300 max-w-3xl">
            Academic capstone by <strong className="text-slate-100">{ACADEMIC_INFO.studentName} ({ACADEMIC_INFO.rollNumber})</strong> modeling Fast-Moving Consumer Goods stockout risk for <strong className="text-cyan-300">Pak National Distributors (PND), Multan</strong> using Random Forest.
          </p>
        </div>
        <Link
          to="/pnd-dashboard"
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 text-slate-950 text-xs font-bold hover:bg-cyan-400 transition-colors shrink-0"
        >
          Open Random Forest Dashboard <ArrowRight className="w-3.5 h-3.5" />
        </Link>
      </header>

      <SyntheticNoticeBanner />

      {/* Mathematical Feature Engineering Formulation */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="nx-panel p-4 space-y-1.5">
          <div className="text-xs font-mono text-cyan-400">Engineered Feature 1</div>
          <div className="text-sm font-semibold text-slate-100">Days of Inventory Cover</div>
          <MathTex tex={String.raw`\text{days\_cover} = \frac{S_{\text{cur}} + S_{\text{transit}}}{\max(1,\,\bar{D})}`} block />
        </div>
        <div className="nx-panel p-4 space-y-1.5">
          <div className="text-xs font-mono text-violet-400">Engineered Feature 2</div>
          <div className="text-sm font-semibold text-slate-100">Demand Volatility (CV)</div>
          <MathTex tex={String.raw`\text{demand\_cv} = \frac{\sigma_D}{\max(1,\,\bar{D})}`} block />
        </div>
        <div className="nx-panel p-4 space-y-1.5">
          <div className="text-xs font-mono text-emerald-400">Engineered Feature 3</div>
          <div className="text-sm font-semibold text-slate-100">Inventory Position Ratio</div>
          <MathTex tex={String.raw`\text{inv\_pos\_ratio} = \frac{S_{\text{cur}} + S_{\text{transit}}}{\max(1,\,\bar{D}\cdot L)}`} block />
        </div>
      </div>

      {/* A. Data Input Form */}
      <div className="nx-panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-100">A. Synthetic SKU Data Input</h2>
            <p className="text-xs text-slate-400">Append a custom synthetic FMCG SKU to inspect engineered ratios and category balance immediately.</p>
          </div>
          <div className="flex items-center gap-2">
            <a
              href="./data/synthetic-demo-data.csv"
              download="synthetic-demo-data.csv"
              className="inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border border-slate-700 text-slate-200 hover:border-cyan-400"
            >
              <Download className="w-3.5 h-3.5" /> Download CSV
            </a>
            <button
              type="button"
              onClick={() => setSkus(PND_SYNTHETIC_SKUS)}
              className="inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border border-slate-700 text-slate-300 hover:border-cyan-400"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset 18 SKUs
            </button>
          </div>
        </div>

        <form onSubmit={handleAddSku} className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 items-end">
          <div className="col-span-2">
            <label htmlFor="sku-name" className="block text-[11px] text-slate-400 mb-1">Product Name</label>
            <input id="sku-name" value={newSkuName} onChange={(e) => setNewSkuName(e.target.value)} className="w-full rounded-lg bg-[#060B17] border border-slate-700 px-3 py-1.5 text-xs text-slate-100" />
          </div>
          <div>
            <label htmlFor="sku-cat" className="block text-[11px] text-slate-400 mb-1">Category</label>
            <input id="sku-cat" value={newCategory} onChange={(e) => setNewCategory(e.target.value)} className="w-full rounded-lg bg-[#060B17] border border-slate-700 px-3 py-1.5 text-xs text-slate-100" />
          </div>
          <div>
            <label htmlFor="sku-stock" className="block text-[11px] text-slate-400 mb-1">Current Stock</label>
            <input id="sku-stock" type="number" min={0} value={newStock} onChange={(e) => setNewStock(Number(e.target.value))} className="w-full rounded-lg bg-[#060B17] border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-100" />
          </div>
          <div>
            <label htmlFor="sku-transit" className="block text-[11px] text-slate-400 mb-1">In-Transit</label>
            <input id="sku-transit" type="number" min={0} value={newInTransit} onChange={(e) => setNewInTransit(Number(e.target.value))} className="w-full rounded-lg bg-[#060B17] border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-100" />
          </div>
          <div>
            <label htmlFor="sku-dem" className="block text-[11px] text-slate-400 mb-1">Daily Demand</label>
            <input id="sku-dem" type="number" min={1} value={newDemand} onChange={(e) => setNewDemand(Number(e.target.value))} className="w-full rounded-lg bg-[#060B17] border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-100" />
          </div>
          <div>
            <label htmlFor="sku-lt" className="block text-[11px] text-slate-400 mb-1">Lead Time (d)</label>
            <input id="sku-lt" type="number" min={1} max={14} value={newLeadTime} onChange={(e) => setNewLeadTime(Number(e.target.value))} className="w-full rounded-lg bg-[#060B17] border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-100" />
          </div>
          <button
            type="submit"
            className="inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500 text-slate-950 text-xs font-bold hover:bg-cyan-400 transition-colors"
          >
            <Plus className="w-3.5 h-3.5" /> Add SKU
          </button>
          <div className="col-span-2 sm:col-span-4 lg:col-span-8 flex flex-wrap items-center gap-4 text-xs text-slate-300 pt-1">
            <label className="inline-flex items-center gap-2">
              Supplier Reliability:
              <input type="range" min={0.55} max={0.99} step={0.01} value={newReliability} onChange={(e) => setNewReliability(Number(e.target.value))} className="w-28 accent-cyan-400" />
              <span className="font-mono text-cyan-300">{Math.round(newReliability * 100)}%</span>
            </label>
            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={newPromo === 1} onChange={(e) => setNewPromo(e.target.checked ? 1 : 0)} className="accent-cyan-400" />
              Active Trade Promotion
            </label>
          </div>
        </form>
      </div>

      {/* B. Exploratory Data Analysis (2D + 3D) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <DualVizPanel
          title="B. Category Inventory vs 5-Day Demand (2D) & 3D SKU Risk Space"
          subtitle="Toggle 3D View to rotate all synthetic SKUs across Days Cover × Lead Time × Demand CV."
          render2D={() => (
            <PlotlyChart
              data={eda.catTraces}
              layout={{ barmode: 'group', title: { text: '2D Category Inventory vs 5-Day Projected Demand' }, yaxis: { title: 'Units' } }}
              height={340}
              ariaLabel="Category inventory versus 5-day demand"
            />
          )}
          scene3D={{
            variant: 'pnd-stockout-surface',
            title: '3D Synthetic PND SKU Distribution Space',
            pndRecords: skus.map((record) => ({
              record,
              probability: record.stockout_risk_label === 1 ? 0.8 : 0.18,
              riskTier: record.stockout_risk_label === 1 ? 'High' : 'Low',
            })),
            height: 340,
          }}
        />
        <DualVizPanel
          title="Engineered Feature Correlation Matrix (2D) & 3D PCA Variance Space"
          subtitle="Toggle 3D View to inspect covariance eigenvectors spanning the engineered feature space."
          render2D={() => (
            <PlotlyChart
              data={eda.corrTrace}
              layout={{ title: { text: '2D Feature Correlation Heatmap (Synthetic)' }, margin: { l: 100, r: 20, t: 44, b: 84 } }}
              height={340}
              ariaLabel="Feature correlation heatmap"
            />
          )}
          scene3D={{
            variant: 'pca-projection',
            title: '3D Covariance Eigenspace of Engineered Features',
            p1: 0.65,
            p2: 0.25,
            height: 340,
            limitationNote: '3D PCA projection illustrates the leading 3 orthogonal directions of the 8-feature PND synthetic feature table.',
          }}
        />
      </div>

      {/* SKU Engineered Table */}
      <div className="nx-panel overflow-hidden">
        <div className="px-5 py-3 border-b border-slate-800 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-100">Active Synthetic SKU Ledger ({skus.length} Products)</h3>
          <span className="text-xs font-mono text-slate-400">Synced with data/synthetic-demo-data.csv</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#081022] text-slate-400 font-mono uppercase text-[11px] border-b border-slate-800">
              <tr>
                <th className="px-4 py-2.5">SKU ID</th>
                <th className="px-4 py-2.5">Product</th>
                <th className="px-4 py-2.5">Category</th>
                <th className="px-4 py-2.5 text-right">Stock (+Tr.)</th>
                <th className="px-4 py-2.5 text-right">Daily Dem.</th>
                <th className="px-4 py-2.5 text-right">Lead (d)</th>
                <th className="px-4 py-2.5 text-right">Days Cover</th>
                <th className="px-4 py-2.5 text-right">Reorder Lvl</th>
                <th className="px-4 py-2.5 text-right">Inv Ratio</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 tabular-nums">
              {eda.engineeredRows.map(({ sku, eng }) => (
                <tr key={sku.sku_id} className="hover:bg-slate-800/30">
                  <td className="px-4 py-2.5 font-mono text-cyan-300">{sku.sku_id}</td>
                  <td className="px-4 py-2.5 text-slate-100 font-medium">{sku.product_name}</td>
                  <td className="px-4 py-2.5 text-slate-400">{sku.category}</td>
                  <td className="px-4 py-2.5 text-right font-mono">{sku.current_stock} (+{sku.in_transit_stock})</td>
                  <td className="px-4 py-2.5 text-right font-mono">{sku.avg_daily_demand}</td>
                  <td className="px-4 py-2.5 text-right font-mono">{sku.lead_time_days}</td>
                  <td className="px-4 py-2.5 text-right font-mono text-cyan-200">{eng.days_cover.toFixed(1)}d</td>
                  <td className="px-4 py-2.5 text-right font-mono text-slate-300">{eng.reorder_level}</td>
                  <td className={`px-4 py-2.5 text-right font-mono ${eng.inv_pos_ratio < 0.85 ? 'text-rose-400' : 'text-emerald-400'}`}>
                    {eng.inv_pos_ratio.toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

/* =========================================================================
   SECTION 15: PND STOCKOUT RISK — RANDOM FOREST DASHBOARD & BUSINESS BENEFITS
   ========================================================================= */
export const PndDashboardPage: React.FC = () => {
  const [nTrees, setNTrees] = useState(35);
  const [maxDepth, setMaxDepth] = useState(5);
  const [filterTier, setFilterTier] = useState<'All' | RiskTier>('All');
  const [copied, setCopied] = useState(false);

  const dashboard = useMemo(() => {
    const { model, trainingSize } = trainPndRandomForest(PND_SYNTHETIC_SKUS, { nTrees, maxDepth, seed: 461 });
    const scored = PND_SYNTHETIC_SKUS.map((sku) => ({
      sku,
      pred: predictPndSku(model, sku),
    })).sort((a, b) => b.pred.probability - a.pred.probability);

    const highCount = scored.filter((s) => s.pred.riskTier === 'High').length;
    const medCount = scored.filter((s) => s.pred.riskTier === 'Medium').length;
    const lowCount = scored.filter((s) => s.pred.riskTier === 'Low').length;
    const avgCover = scored.reduce((s, r) => s + r.pred.engineered.days_cover, 0) / scored.length;

    const impPaired = PND_FEATURE_NAMES.map((name, i) => ({
      name,
      pct: Number((model.featureImportances[i] * 100).toFixed(1)),
    })).sort((a, b) => a.pct - b.pct);

    const impTraces: PlotlyTrace[] = [
      {
        type: 'bar',
        orientation: 'h',
        x: impPaired.map((p) => p.pct),
        y: impPaired.map((p) => p.name),
        marker: { color: CB_PALETTE[0] },
        text: impPaired.map((p) => `${p.pct}%`),
        textposition: 'outside',
      },
    ];

    const invVsReorderTraces: PlotlyTrace[] = [
      {
        type: 'bar',
        name: 'Inventory Position (Cur + Transit)',
        x: scored.slice(0, 12).map((s) => s.sku.sku_id.replace('DEMO-', '')),
        y: scored.slice(0, 12).map((s) => s.pred.engineered.inv_pos),
        marker: { color: CB_PALETTE[0] },
      },
      {
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Safety Reorder Threshold',
        x: scored.slice(0, 12).map((s) => s.sku.sku_id.replace('DEMO-', '')),
        y: scored.slice(0, 12).map((s) => s.pred.engineered.reorder_level),
        line: { color: CB_PALETTE[5], width: 2.5 },
      },
    ];

    return { model, trainingSize, scored, highCount, medCount, lowCount, avgCover, impTraces, invVsReorderTraces };
  }, [nTrees, maxDepth]);

  const filtered = filterTier === 'All' ? dashboard.scored : dashboard.scored.filter((r) => r.pred.riskTier === filterTier);

  const handleCopyPython = () => {
    void navigator.clipboard.writeText(PYTHON_RF_SCRIPT).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    });
  };

  return (
    <div className="space-y-6">
      <header className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
        <div className="space-y-1.5">
          <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 15 · Primary Semester Capstone Dashboard</div>
          <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">
            PND Stockout Risk — Random Forest Intelligence Dashboard
          </h1>
          <p className="text-sm text-slate-300 max-w-3xl">
            Live browser-trained Random Forest ensemble classifying FMCG stockout risk into Low, Medium, and High triage tiers for Pak National Distributors, Multan.
          </p>
        </div>
        <Link
          to="/simulator"
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-violet-500/20 border border-violet-400/60 text-violet-100 text-xs font-semibold hover:bg-violet-500/30 shrink-0"
        >
          Launch Live What-If Simulator <ArrowRight className="w-3.5 h-3.5" />
        </Link>
      </header>

      <SyntheticNoticeBanner />

      {/* E. Executive KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        {[
          { label: 'Demo SKUs Scored', value: String(dashboard.scored.length), accent: 'text-slate-100', sub: `Trained on ${dashboard.trainingSize} synthetic rows` },
          { label: 'High-Risk Alerts', value: String(dashboard.highCount), accent: 'text-rose-400', sub: 'Vote probability ≥ 65%' },
          { label: 'Medium-Risk Watch', value: String(dashboard.medCount), accent: 'text-amber-300', sub: 'Vote probability 35–64%' },
          { label: 'Avg Days Cover', value: `${dashboard.avgCover.toFixed(1)}d`, accent: 'text-cyan-300', sub: 'On-hand + in-transit' },
          { label: 'Demo OOB Accuracy', value: `${((1 - (dashboard.model.oobError ?? 0)) * 100).toFixed(1)}%`, accent: 'text-emerald-300', sub: `${nTrees} trees · synthetic cohort` },
        ].map((kpi) => (
          <div key={kpi.label} className="nx-panel p-4">
            <div className="text-[11px] text-slate-400">{kpi.label}</div>
            <div className={`text-2xl font-bold font-mono tabular-nums mt-1 ${kpi.accent}`}>{kpi.value}</div>
            <div className="text-[11px] text-slate-500 mt-1">{kpi.sub}</div>
          </div>
        ))}
      </div>

      {/* C. Random Forest Hyperparameter Controls & Workflow Diagram */}
      <div className="nx-panel p-5 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5 items-center">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">C. Live Random Forest Hyperparameters</h2>
            <p className="text-xs text-slate-400 mt-1">Retrains the full TypeScript ensemble immediately on adjustment.</p>
          </div>
          <div>
            <div className="flex justify-between text-xs mb-1"><label htmlFor="pnd-trees">Trees (n_estimators)</label><span className="font-mono text-cyan-300">{nTrees}</span></div>
            <input id="pnd-trees" type="range" className="nx-slider" min={10} max={60} step={5} value={nTrees} onChange={(e) => setNTrees(Number(e.target.value))} />
          </div>
          <div>
            <div className="flex justify-between text-xs mb-1"><label htmlFor="pnd-depth">Max Depth</label><span className="font-mono text-violet-300">{maxDepth}</span></div>
            <input id="pnd-depth" type="range" className="nx-slider" min={2} max={8} step={1} value={maxDepth} onChange={(e) => setMaxDepth(Number(e.target.value))} />
          </div>
        </div>

        {/* 4-stage Random Forest Pipeline */}
        <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 pt-2 border-t border-slate-800/80">
          {[
            { step: '01', title: 'Bootstrap Sampling', desc: 'Draw B resamples with replacement from synthetic SKU cohort (~36.8% held OOB).' },
            { step: '02', title: 'Random Feature Subspace', desc: 'At each node split, test m = ⌊√8⌋ ≈ 3 random engineered features to decorrelate trees.' },
            { step: '03', title: 'Gini Impurity Splitting', desc: 'Recursively separate high-risk low-cover SKUs from buffered inventory profiles.' },
            { step: '04', title: 'Majority Vote Triage', desc: 'Aggregate B tree votes into continuous stockout probability → Low / Medium / High.' },
          ].map((stage) => (
            <div key={stage.step} className="rounded-lg bg-[#060B17] border border-slate-800 p-3">
              <div className="text-[11px] font-mono text-cyan-400">STEP {stage.step}</div>
              <div className="text-xs font-semibold text-slate-100 mt-0.5">{stage.title}</div>
              <p className="text-[11px] text-slate-400 mt-1 leading-relaxed">{stage.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Charts: Feature Importance & Inventory vs Reorder Level (2D + 3D) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <DualVizPanel
          title="Random Forest Feature Importance (2D) & 3D Ensemble Tree Stack"
          subtitle="Random Forest is the primary and sole selected model for PND Stockout Risk Prediction."
          render2D={() => (
            <PlotlyChart
              data={dashboard.impTraces}
              layout={{ title: { text: '2D Live Random Forest Feature Importance (Synthetic)' }, xaxis: { title: 'Importance (%)' }, margin: { l: 112, r: 36, t: 44, b: 48 } }}
              height={340}
              ariaLabel="Random forest feature importance chart"
            />
          )}
          scene3D={{
            variant: 'decision-tree-rf',
            title: '3D PND Random Forest Ensemble & Feature Importance Towers',
            p1: Math.min(1, (maxDepth - 2) / 6),
            p2: 1,
            height: 340,
          }}
        />
        <DualVizPanel
          title="Inventory vs Reorder Threshold (2D) & 3D Live RF Risk Landscape"
          subtitle="Toggle 3D View to explore every SKU colored by live Random Forest Low/Medium/High probability."
          render2D={() => (
            <PlotlyChart
              data={dashboard.invVsReorderTraces}
              layout={{ title: { text: '2D Inventory Position vs Safety Reorder Threshold (Top 12 Risk SKUs)' }, yaxis: { title: 'Units' } }}
              height={340}
              ariaLabel="Inventory position versus reorder threshold"
            />
          )}
          scene3D={{
            variant: 'pnd-stockout-surface',
            title: '3D Live Random Forest Stockout Risk Surface (Synthetic Cohort)',
            pndRecords: dashboard.scored.map((s) => ({
              record: s.sku,
              probability: s.pred.probability,
              riskTier: s.pred.riskTier,
            })),
            height: 340,
          }}
        />
      </div>

      {/* D. Risk Classification & Recommendations Table */}
      <div className="nx-panel overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-100">D. Predicted Stockout Risk Classification &amp; Replenishment Actions</h2>
          <div className="flex gap-1.5">
            {(['All', 'High', 'Medium', 'Low'] as const).map((tier) => (
              <button
                key={tier}
                type="button"
                onClick={() => setFilterTier(tier)}
                className={`px-2.5 py-1 rounded text-xs font-medium border ${
                  filterTier === tier ? 'bg-cyan-500/20 border-cyan-400 text-cyan-100' : 'bg-[#060B17] border-slate-800 text-slate-400'
                }`}
              >
                {tier}
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#081022] text-slate-400 font-mono uppercase text-[11px] border-b border-slate-800">
              <tr>
                <th className="px-4 py-2.5">SKU</th>
                <th className="px-4 py-2.5">Product</th>
                <th className="px-4 py-2.5 text-right">Cover</th>
                <th className="px-4 py-2.5 text-right">Tree Votes</th>
                <th className="px-4 py-2.5 text-right">Risk Prob.</th>
                <th className="px-4 py-2.5">Tier</th>
                <th className="px-4 py-2.5">Recommended Business Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 tabular-nums">
              {filtered.map(({ sku, pred }) => {
                const tierColor =
                  pred.riskTier === 'High'
                    ? 'text-rose-300 bg-rose-500/15 border-rose-500/40'
                    : pred.riskTier === 'Medium'
                      ? 'text-amber-200 bg-amber-500/15 border-amber-500/40'
                      : 'text-emerald-300 bg-emerald-500/15 border-emerald-500/40';
                return (
                  <tr key={sku.sku_id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-2.5 font-mono text-cyan-300">{sku.sku_id}</td>
                    <td className="px-4 py-2.5 text-slate-100 font-medium">{sku.product_name}</td>
                    <td className="px-4 py-2.5 text-right font-mono">{pred.engineered.days_cover.toFixed(1)}d</td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-300">{pred.treeVotesHigh}/{pred.totalTrees}</td>
                    <td className="px-4 py-2.5 text-right font-mono text-cyan-200">{(pred.probability * 100).toFixed(0)}%</td>
                    <td className="px-4 py-2.5">
                      <span className={`inline-block px-2 py-0.5 rounded border text-[11px] font-semibold ${tierColor}`}>
                        {pred.riskTier}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-slate-300 max-w-md">{pred.recommendedAction}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* F. Business Benefits & Python Integration */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5 nx-panel p-5 space-y-3">
          <div className="flex items-center gap-2 text-emerald-300">
            <ShieldCheck className="w-4 h-4" />
            <h2 className="text-sm font-semibold">F. Operational Benefits for FMCG Distribution (PND Multan)</h2>
          </div>
          <ul className="text-xs text-slate-300 space-y-2 list-disc pl-4 leading-relaxed">
            <li><strong>Proactive Stockout Prevention:</strong> Flags fast-moving SKUs before days-of-cover falls below supplier lead time.</li>
            <li><strong>Targeted Working Capital:</strong> Differentiates high-volatility promotional goods from stable staples instead of over-buffering all SKUs uniformly.</li>
            <li><strong>Promotion &amp; Seasonality Alignment:</strong> Captures nonlinear risk spikes when trade promotions coincide with unreliable vendor delivery.</li>
            <li><strong>Audit-Ready Python Pipeline:</strong> Ready to train on authorized PND ERP CSV exports using the exact scikit-learn script on the right.</li>
          </ul>
        </div>

        <div className="lg:col-span-7 nx-panel overflow-hidden flex flex-col">
          <div className="px-4 py-2.5 border-b border-slate-800 bg-[#080F20] flex items-center justify-between gap-2">
            <span className="text-xs font-mono text-cyan-300">python/train_random_forest.py (Scikit-Learn Integration)</span>
            <button
              type="button"
              onClick={handleCopyPython}
              className="inline-flex items-center gap-1.5 text-xs text-slate-200 hover:text-cyan-300 px-2.5 py-1 rounded border border-slate-700"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copied' : 'Copy Script'}
            </button>
          </div>
          <pre className="p-4 text-[11px] font-mono text-slate-300 overflow-x-auto max-h-[300px] leading-relaxed bg-[#060B17]">
            {PYTHON_RF_SCRIPT}
          </pre>
        </div>
      </div>
    </div>
  );
};
