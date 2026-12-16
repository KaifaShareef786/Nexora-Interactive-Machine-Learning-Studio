import React from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode; labName?: string },
  State
> {
  constructor(props: { children: React.ReactNode; labName?: string }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || 'Unexpected rendering error' };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="nx-panel p-6 my-4 space-y-3" role="alert">
          <div className="flex items-center gap-2 font-semibold text-rose-400">
            <AlertTriangle className="w-5 h-5" />
            <span>{this.props.labName ? `${this.props.labName} encountered an error` : 'NEXORA Studio component error'}</span>
          </div>
          <p className="text-sm text-slate-300">{this.state.message}</p>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: '' })}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 text-xs font-semibold text-cyan-200 hover:border-cyan-400"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Retry Module
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
