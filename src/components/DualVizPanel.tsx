import React, { useState } from 'react';
import { BarChart3, Box, Columns2 } from 'lucide-react';
import { InteractiveScene3D, type InteractiveScene3DProps } from './InteractiveScene3D';

export type VizMode = '2d' | '3d' | 'split';

interface DualVizPanelProps {
  title: string;
  subtitle?: string;
  defaultMode?: VizMode;
  render2D: () => React.ReactNode;
  scene3D: InteractiveScene3DProps;
  className?: string;
}

/**
 * Enforces the strict NEXORA Dual-Visualization standard:
 * Every algorithm, mathematical concept, ML topic, PND module, workspace, and evaluation view
 * provides BOTH an interactive 2D visualization and a genuine auto-rotating 3D WebGL model,
 * with instant switching between 2D, 3D, and Split Side-by-Side views.
 */
export const DualVizPanel: React.FC<DualVizPanelProps> = ({
  title,
  subtitle,
  defaultMode = '2d',
  render2D,
  scene3D,
  className = '',
}) => {
  const [mode, setMode] = useState<VizMode>(defaultMode);

  return (
    <div className={`nx-panel p-4 sm:p-5 space-y-4 ${className}`}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-sm sm:text-base font-semibold text-slate-100">{title}</h3>
          {subtitle && <p className="text-xs text-slate-400 mt-0.5">{subtitle}</p>}
        </div>

        <div
          role="tablist"
          aria-label={`Visualization dimension selector for ${title}`}
          className="inline-flex items-center rounded-lg border border-slate-700/80 bg-[#060B17] p-0.5 text-xs"
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === '2d'}
            onClick={() => setMode('2d')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md font-medium transition-colors ${
              mode === '2d'
                ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/50'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            <span>2D View</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={mode === '3d'}
            onClick={() => setMode('3d')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md font-medium transition-colors ${
              mode === '3d'
                ? 'bg-violet-500/25 text-violet-200 border border-violet-400/60'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            <Box className="w-3.5 h-3.5" />
            <span>3D View</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={mode === 'split'}
            onClick={() => setMode('split')}
            className={`hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md font-medium transition-colors ${
              mode === 'split'
                ? 'bg-blue-500/20 text-blue-200 border border-blue-400/50'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            <Columns2 className="w-3.5 h-3.5" />
            <span>2D + 3D</span>
          </button>
        </div>
      </div>

      {mode === '2d' && <div className="w-full">{render2D()}</div>}

      {mode === '3d' && (
        <InteractiveScene3D
          {...scene3D}
          height={scene3D.height ?? 390}
        />
      )}

      {mode === 'split' && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4 items-stretch">
          <div className="min-w-0">{render2D()}</div>
          <div className="min-w-0">
            <InteractiveScene3D {...scene3D} height={scene3D.height ?? 360} />
          </div>
        </div>
      )}
    </div>
  );
};
