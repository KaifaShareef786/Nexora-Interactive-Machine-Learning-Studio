declare module 'plotly.js-dist-min' {
  export interface PlotlyTrace {
    type?: string;
    mode?: string;
    name?: string;
    x?: (number | string)[];
    y?: (number | string)[];
    z?: (number | number[])[];
    text?: string[] | string[][];
    hoverinfo?: string;
    hovertemplate?: string;
    showlegend?: boolean;
    legendgroup?: string;
    marker?: Record<string, unknown>;
    line?: Record<string, unknown>;
    colorscale?: unknown;
    showscale?: boolean;
    opacity?: number;
    contours?: Record<string, unknown>;
    colorbar?: Record<string, unknown>;
    fill?: string;
    fillcolor?: string;
    orientation?: 'v' | 'h';
    zsmooth?: string | false;
    [key: string]: unknown;
  }

  export interface PlotlyLayout {
    title?: string | Record<string, unknown>;
    xaxis?: Record<string, unknown>;
    yaxis?: Record<string, unknown>;
    scene?: Record<string, unknown>;
    margin?: Record<string, number>;
    paper_bgcolor?: string;
    plot_bgcolor?: string;
    font?: Record<string, unknown>;
    legend?: Record<string, unknown>;
    hovermode?: string | false;
    shapes?: Record<string, unknown>[];
    annotations?: Record<string, unknown>[];
    height?: number;
    autosize?: boolean;
    barmode?: string;
    showlegend?: boolean;
    [key: string]: unknown;
  }

  export interface PlotlyConfig {
    responsive?: boolean;
    displayModeBar?: boolean | 'hover';
    displaylogo?: boolean;
    modeBarButtonsToRemove?: string[];
    [key: string]: unknown;
  }

  export interface PlotlyHTMLElement extends HTMLElement {
    on?: (event: string, cb: (data: unknown) => void) => void;
    removeAllListeners?: (event: string) => void;
  }

  const Plotly: {
    react: (
      root: HTMLElement,
      data: PlotlyTrace[],
      layout?: PlotlyLayout,
      config?: PlotlyConfig
    ) => Promise<PlotlyHTMLElement>;
    purge: (root: HTMLElement) => void;
    Plots: {
      resize: (root: HTMLElement) => void;
    };
  };

  export default Plotly;
}
