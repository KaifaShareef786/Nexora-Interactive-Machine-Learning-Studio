import React, { useMemo, useState } from 'react';
import type { PlotlyTrace } from 'plotly.js-dist-min';
import { AlertTriangle, RotateCcw } from 'lucide-react';
import { PND_SYNTHETIC_SKUS, type PndSkuRecord } from '../data/nexoraData';
import { predictPndSku, trainPndRandomForest } from '../lib/pndEngine';
import { PlotlyChart } from './PlotlyChart';
import { DualVizPanel } from './DualVizPanel';

export const InteractiveSimulator: React.FC = () => {
  const [avgDemand, setAvgDemand] = useState(145);
  const [demandStd, setDemandStd] = useState(34);
  const [currentStock, setCurrentStock] = useState(280);
  const [inTransit, setInTransit] = useState(40);
  const [leadTime, setLeadTime] = useState(5);
  const [reliability, setReliability] = useState(0.75);
  const [promo, setPromo] = useState(1);
  const [seasonal, setSeasonal] = useState(1.25);
  const [trend, setTrend] = useState(0.2);

  // Train browser Random Forest once on synthetic PND cohort
  const rfBundle = useMemo(
    () => trainPndRandomForest(PND_SYNTHETIC_SKUS, { nTrees: 40, maxDepth: 5, seed: 461 }),
    []
  );

  const prediction = useMemo(
    () =>
      predictPndSku(rfBundle.model, {
        avg_daily_demand: avgDemand,
        demand_std: demandStd,
        current_stock: currentStock,
        in_transit_stock: inTransit,
        lead_time_days: leadTime,
        supplier_reliability: reliability,
        promotion_active: promo,
        seasonal_index: seasonal,
        recent_sales_trend: trend,
      }),
    [rfBundle, avgDemand, demandStd, currentStock, inTransit, leadTime, reliability, promo, seasonal, trend]
  );

  const pnd3DRecords = useMemo(() => {
    const simulatedSku: PndSkuRecord = {
      sku_id: 'LIVE-SIM',
      product_name: '★ Simulated Live SKU',
      category: 'Simulation',
      avg_daily_demand: avgDemand,
      demand_std: demandStd,
      current_stock: currentStock,
      in_transit_stock: inTransit,
      lead_time_days: leadTime,
      supplier_reliability: reliability,
      promotion_active: promo,
      seasonal_index: seasonal,
      recent_sales_trend: trend,
      stockout_risk_label: prediction.riskTier === 'High' ? 1 : 0,
    };
    const base = PND_SYNTHETIC_SKUS.map((record) => {
      const p = predictPndSku(rfBundle.model, record);
      return { record, probability: p.probability, riskTier: p.riskTier };
    });
    return [{ record: simulatedSku, probability: prediction.probability, riskTier: prediction.riskTier }, ...base];
  }, [rfBundle, avgDemand, demandStd, currentStock, inTransit, leadTime, reliability, promo, seasonal, trend, prediction]);

  const contribTrace: PlotlyTrace[] = useMemo(
    () => [
      {
        type: 'bar',
        orientation: 'h',
        x: prediction.contributions.slice(0, 6).map((c) => (c.riskDirection === 'reduces' ? -c.impactScore : c.impactScore)),
        y: prediction.contributions.slice(0, 6).map((c) => `${c.feature} (${c.value})`),
        marker: {
          color: prediction.contributions.slice(0, 6).map((c) =>
            c.riskDirection === 'increases' ? '#f43f5e' : c.riskDirection === 'reduces' ? '#10b981' : '#64748b'
          ),
        },
      },
    ],
    [prediction]
  );

  const applyPreset = (type: 'critical' | 'balanced' | 'buffered') => {
    if (type === 'critical') {
      setAvgDemand(175); setDemandStd(46); setCurrentStock(240); setInTransit(0); setLeadTime(6); setReliability(0.68); setPromo(1); setSeasonal(1.36); setTrend(0.28);
    } else if (type === 'balanced') {
      setAvgDemand(105); setDemandStd(22); setCurrentStock(420); setInTransit(80); setLeadTime(5); setReliability(0.82); setPromo(0); setSeasonal(1.12); setTrend(0.08);
    } else {
      setAvgDemand(85); setDemandStd(12); setCurrentStock(840); setInTransit(160); setLeadTime(4); setReliability(0.95); setPromo(0); setSeasonal(0.96); setTrend(-0.02);
    }
  };

  const tierStyle =
    prediction.riskTier === 'High'
      ? { text: 'text-rose-300', bar: 'bg-rose-500', box: 'border-rose-500/45 bg-rose-500/10' }
      : prediction.riskTier === 'Medium'
        ? { text: 'text-amber-300', bar: 'bg-amber-400', box: 'border-amber-500/45 bg-amber-500/10' }
        : { text: 'text-emerald-300', bar: 'bg-emerald-400', box: 'border-emerald-500/45 bg-emerald-500/10' };

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400">Section 16 · Real-Time Inference Playground (2D + 3D Interactive)</div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-100">Interactive ML Stockout Simulator (Random Forest)</h1>
        <p className="text-sm text-slate-300 max-w-3xl">
          Adjust FMCG SKU inventory, demand volatility, and supplier lead-time sliders to watch the browser-trained Random Forest recalculate stockout risk, 2D feature contributions, and 3D spatial risk position in real time.
        </p>
      </header>

      <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-4 py-2.5 flex items-start gap-2.5 text-xs text-cyan-100">
        <AlertTriangle className="w-4 h-4 text-cyan-300 shrink-0 mt-0.5" />
        <span>
          <strong>Browser Demonstration Model (Random Forest Primary):</strong> Predictions are computed live by a 40-tree TypeScript Random Forest trained on NEXORA&apos;s synthetic FMCG cohort ({rfBundle.trainingSize} synthetic rows). Not connected to live PND ERP systems.
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs text-slate-400 mr-1">Load Scenario Preset:</span>
        <button type="button" onClick={() => applyPreset('critical')} className="px-3 py-1.5 rounded-lg text-xs border border-rose-500/40 bg-rose-500/10 text-rose-200 hover:bg-rose-500/20">High-Risk Promo Surge</button>
        <button type="button" onClick={() => applyPreset('balanced')} className="px-3 py-1.5 rounded-lg text-xs border border-amber-500/40 bg-amber-500/10 text-amber-200 hover:bg-amber-500/20">Borderline Watchlist</button>
        <button type="button" onClick={() => applyPreset('buffered')} className="px-3 py-1.5 rounded-lg text-xs border border-emerald-500/40 bg-emerald-500/10 text-emerald-200 hover:bg-emerald-500/20">Well-Buffered Staple</button>
        <button type="button" onClick={() => applyPreset('balanced')} className="ml-auto inline-flex items-center gap-1 text-xs text-slate-300 hover:text-cyan-300">
          <RotateCcw className="w-3.5 h-3.5" /> Reset
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Feature sliders */}
        <div className="lg:col-span-7 nx-panel p-5 space-y-4">
          <h2 className="text-sm font-semibold text-slate-100">SKU Operational Parameters</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {[
              { id: 'sim-stock', label: 'Current Stock (units)', val: currentStock, set: setCurrentStock, min: 40, max: 1200, step: 10, disp: `${currentStock}` },
              { id: 'sim-transit', label: 'In-Transit Stock (units)', val: inTransit, set: setInTransit, min: 0, max: 500, step: 10, disp: `${inTransit}` },
              { id: 'sim-dem', label: 'Avg Daily Demand', val: avgDemand, set: setAvgDemand, min: 20, max: 260, step: 5, disp: `${avgDemand}/day` },
              { id: 'sim-std', label: 'Demand Std Dev (σ)', val: demandStd, set: setDemandStd, min: 4, max: 80, step: 2, disp: `±${demandStd}` },
              { id: 'sim-lt', label: 'Supplier Lead Time', val: leadTime, set: setLeadTime, min: 2, max: 12, step: 1, disp: `${leadTime} days` },
              { id: 'sim-rel', label: 'Supplier Reliability', val: reliability, set: setReliability, min: 0.5, max: 0.99, step: 0.01, disp: `${Math.round(reliability * 100)}%` },
              { id: 'sim-seas', label: 'Seasonal Index', val: seasonal, set: setSeasonal, min: 0.8, max: 1.55, step: 0.02, disp: `${seasonal.toFixed(2)}×` },
              { id: 'sim-trend', label: 'Recent Sales Trend', val: trend, set: setTrend, min: -0.2, max: 0.45, step: 0.01, disp: `${trend >= 0 ? '+' : ''}${Math.round(trend * 100)}%` },
            ].map((ctl) => (
              <div key={ctl.id} className="space-y-1.5">
                <div className="flex justify-between text-xs">
                  <label htmlFor={ctl.id} className="text-slate-300">{ctl.label}</label>
                  <span className="font-mono text-cyan-300 tabular-nums">{ctl.disp}</span>
                </div>
                <input
                  id={ctl.id}
                  type="range"
                  className="nx-slider"
                  min={ctl.min}
                  max={ctl.max}
                  step={ctl.step}
                  value={ctl.val}
                  onChange={(e) => ctl.set(Number(e.target.value))}
                />
              </div>
            ))}
          </div>

          <div className="pt-2 border-t border-slate-800 flex items-center justify-between">
            <label className="inline-flex items-center gap-2 text-xs text-slate-200 cursor-pointer">
              <input type="checkbox" checked={promo === 1} onChange={(e) => setPromo(e.target.checked ? 1 : 0)} className="accent-cyan-400 w-4 h-4" />
              Active Trade Promotion (increases short-term retail draw)
            </label>
            <span className="text-xs font-mono text-slate-400">
              Reorder Point: <strong className="text-cyan-300">{prediction.engineered.reorder_level}</strong> units
            </span>
          </div>
        </div>

        {/* Right: Live prediction & factor breakdown */}
        <div className="lg:col-span-5 space-y-4">
          <div className={`rounded-xl border p-5 space-y-3 ${tierStyle.box}`}>
            <div className="flex items-center justify-between">
              <span className="text-xs font-mono uppercase tracking-wider text-slate-300">Predicted Risk Category</span>
              <span className="text-xs font-mono text-slate-300 tabular-nums">
                {prediction.treeVotesHigh}/{prediction.totalTrees} Trees Vote High
              </span>
            </div>
            <div className="flex items-baseline justify-between">
              <div className={`text-3xl font-extrabold ${tierStyle.text}`}>{prediction.riskTier} Risk</div>
              <div className="text-2xl font-mono font-bold text-slate-100 tabular-nums">
                {(prediction.probability * 100).toFixed(1)}%
              </div>
            </div>
            <div className="w-full h-2.5 rounded-full bg-slate-900 overflow-hidden">
              <div className={`h-full transition-all duration-200 ${tierStyle.bar}`} style={{ width: `${Math.round(prediction.probability * 100)}%` }} />
            </div>
            <p className="text-xs text-slate-200 leading-relaxed pt-1">{prediction.recommendedAction}</p>
          </div>

          <div className="nx-panel p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">Engineered SKU Telemetry</h3>
              <span className="text-[11px] font-mono text-cyan-300">Live Ratios</span>
            </div>
            <div className="grid grid-cols-3 gap-2 text-center text-xs font-mono">
              <div className="rounded bg-[#060B17] border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Days Cover</div>
                <div className="text-cyan-300 font-bold mt-0.5">{prediction.engineered.days_cover.toFixed(1)}d</div>
              </div>
              <div className="rounded bg-[#060B17] border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Demand CV</div>
                <div className="text-violet-300 font-bold mt-0.5">{(prediction.engineered.demand_cv * 100).toFixed(0)}%</div>
              </div>
              <div className="rounded bg-[#060B17] border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Inv Ratio</div>
                <div className="text-emerald-300 font-bold mt-0.5">{prediction.engineered.inv_pos_ratio.toFixed(2)}</div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Dual 2D Contribution Attribution + 3D PND Stockout Risk Landscape */}
      <DualVizPanel
        title="Simulated SKU Risk Attribution (2D) & Live 3D Inventory Risk Space"
        subtitle="Toggle 3D View to rotate all 18 synthetic SKUs plus your live simulated SKU across Days Cover × Lead Time × Demand CV."
        render2D={() => (
          <PlotlyChart
            data={contribTrace}
            layout={{
              title: { text: '2D Local Perturbation Feature Contributions (+ raises risk / - buffers risk)' },
              xaxis: { title: 'Signed Risk Impact Score' },
              margin: { l: 150, r: 24, t: 44, b: 44 },
            }}
            height={340}
            ariaLabel="Local feature contribution bar chart"
          />
        )}
        scene3D={{
          variant: 'pnd-stockout-surface',
          title: '3D PND FMCG Stockout Risk Space (Including Live Simulated SKU)',
          pndRecords: pnd3DRecords,
          height: 360,
        }}
      />
    </div>
  );
};
