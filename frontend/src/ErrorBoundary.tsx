import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
  /** Naming the pane makes the message actionable ("the Operations pane failed"). */
  pane?: string;
}

interface State {
  error: Error | null;
}

/**
 * Keeps one broken pane from blanking the whole dashboard.
 *
 * A render error is a bug in the UI (the API failures are handled where they happen), so the
 * message says so, offers a reload of just this pane, and points at the browser console rather
 * than pretending the data is missing.
 */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    // One line, no payloads: enough to correlate with the console, safe to paste into a report.
    console.error(`[enzyme-x] ${this.props.pane ?? "pane"} crashed: ${error.message}`, info.componentStack);
  }

  render(): ReactNode {
    if (!this.state.error) return this.props.children;
    const pane = this.props.pane ?? "This pane";
    return (
      <div className="error-box" role="alert">
        <div className="error-head">
          <span className="badge bad">UI error</span>
          <strong>{pane} could not be drawn.</strong>
          <button type="button" className="btn secondary small" onClick={() => this.setState({ error: null })}>
            Try again
          </button>
        </div>
        <div className="mono error-message">{this.state.error.message}</div>
        <div className="error-hint">
          This is a rendering bug, not missing data. The API may still be healthy — reload the page
          and, if it repeats, attach the browser console output to a report. The CLI shows the same
          records: <code>enzyme-x harness status</code>.
        </div>
      </div>
    );
  }
}
