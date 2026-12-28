import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  message: string;
}

export default class ErrorBoundary extends Component<Props, State> {
  public state: State = { hasError: false, message: '' };

  public static getDerivedStateFromError(err: Error): State {
    return {
      hasError: true,
      message: err?.message || 'Unexpected rendering error.',
    };
  }

  public componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('[ErrorBoundary] Caught UI error:', error, info);
  }

  public render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-zinc-950 text-zinc-100 flex items-center justify-center p-6 font-mono">
          <div className="max-w-md w-full rounded border border-rose-500/40 bg-zinc-900/80 p-5 text-center space-y-3">
            <div className="text-sm font-semibold text-rose-300">
              DulyaIndustry · 3D View Recovered
            </div>
            <p className="text-xs text-zinc-400 break-words">
              {this.state.message}
            </p>
            <div className="flex items-center justify-center gap-2 pt-2">
              <button
                type="button"
                onClick={() => this.setState({ hasError: false, message: '' })}
                className="rounded border border-emerald-500/50 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/25"
              >
                ลองใหม่ (RETRY)
              </button>
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="rounded border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800"
              >
                รีโหลดหน้า
              </button>
            </div>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
