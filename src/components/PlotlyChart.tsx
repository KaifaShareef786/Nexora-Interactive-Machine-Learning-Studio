import React, { useEffect, useRef } from 'react';
import Plotly, { type PlotlyConfig, type PlotlyLayout, type PlotlyTrace } from 'plotly.js-dist-min';
import { useTheme } from '../context/ThemeContext';
import { buildThemedLayout } from '../lib/plotlyTheme';

interface PlotlyChartProps {
  data: PlotlyTrace[];
  layout?: PlotlyLayout;
  config?: PlotlyConfig;
  height?: number;
  ariaLabel: string;
  caption?: string;
  className?: string;
  onPointClick?: (x: number, y: number) => void;
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout = {},
  config = {},
  height = 380,
  ariaLabel,
  caption,
  className = '',
  onPointClick,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const { resolvedTheme } = useTheme();

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const themedLayout = buildThemedLayout(resolvedTheme, {
      height,
      ...layout,
    });

    const finalConfig: PlotlyConfig = {
      responsive: true,
      displaylogo: false,
      displayModeBar: 'hover',
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      ...config,
    };

    let active = true;
    void Plotly.react(el, data, themedLayout, finalConfig).then((gd) => {
      if (!active || !onPointClick || !gd.on) return;
      if (gd.removeAllListeners) gd.removeAllListeners('plotly_click');
      gd.on('plotly_click', (ev: unknown) => {
        const e = ev as { points?: Array<{ x?: unknown; y?: unknown }> };
        const pt = e?.points?.[0];
        if (pt && typeof pt.x === 'number' && typeof pt.y === 'number') {
          onPointClick(pt.x, pt.y);
        }
      });
    });

    return () => {
      active = false;
    };
  }, [data, layout, config, height, resolvedTheme, onPointClick]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver(() => {
      try {
        Plotly.Plots.resize(el);
      } catch {
        // ignore resize before mount
      }
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
      try {
        Plotly.purge(el);
      } catch {
        // ignore
      }
    };
  }, []);

  return (
    <figure className={`w-full overflow-hidden rounded-lg ml-surface ${className}`}>
      <div
        ref={containerRef}
        role="img"
        aria-label={ariaLabel}
        className="w-full"
        style={{ minHeight: `${height}px` }}
      />
      {caption && (
        <figcaption className="px-4 py-2.5 text-xs ml-text-muted border-t border-[var(--border-hairline)]">
          {caption}
        </figcaption>
      )}
    </figure>
  );
};
