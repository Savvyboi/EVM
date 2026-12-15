import { Component, StrictMode, type ErrorInfo, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import './index.css';
import App from './App';

async function clearServiceWorkerCachesAndReload(): Promise<void> {
  try {
    if ('serviceWorker' in navigator) {
      const regs = await navigator.serviceWorker.getRegistrations();
      await Promise.all(regs.map((r) => r.unregister()));
    }
    if ('caches' in window) {
      const keys = await caches.keys();
      await Promise.all(keys.map((k) => caches.delete(k)));
    }
  } catch {
    // Ignore storage cleanup errors before reload
  }
  window.location.reload();
}

interface ErrorBoundaryState {
  error: Error | null;
}

class AppErrorBoundary extends Component<{ children: ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Stabilized EVM render error:', error, info);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="flex min-h-screen flex-col items-center justify-center bg-[var(--bg-canvas)] p-6 text-center text-[var(--text-primary)]">
          <div className="max-w-md rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-6 shadow-md">
            <h1 className="text-base font-bold">Unable to render Stabilized EVM</h1>
            <p className="mt-2 font-mono text-xs text-[var(--danger-text)]">
              {this.state.error.message || 'Unexpected runtime error'}
            </p>
            <button
              type="button"
              onClick={() => void clearServiceWorkerCachesAndReload()}
              className="mt-4 cursor-pointer rounded-xl bg-[var(--accent-color)] px-4 py-2 text-xs font-semibold text-[var(--accent-text)]"
            >
              Clear Cache &amp; Reload
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

window.addEventListener('vite:preloadError', (event) => {
  event.preventDefault();
  try {
    if (!sessionStorage.getItem('evm_preload_reloaded')) {
      sessionStorage.setItem('evm_preload_reloaded', '1');
      window.location.reload();
    }
  } catch {
    window.location.reload();
  }
});

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <AppErrorBoundary>
      <App />
    </AppErrorBoundary>
  </StrictMode>,
);

if ('serviceWorker' in navigator && import.meta.env.PROD) {
  window.addEventListener('load', () => {
    const swUrl = `${import.meta.env.BASE_URL}sw.js`;
    const hadController = Boolean(navigator.serviceWorker.controller);
    let reloadingForSw = false;

    navigator.serviceWorker.addEventListener('controllerchange', () => {
      if (hadController && !reloadingForSw) {
        reloadingForSw = true;
        window.location.reload();
      }
    });

    navigator.serviceWorker
      .register(swUrl, { updateViaCache: 'none' })
      .then((reg) => {
        void reg.update().catch(() => {});
      })
      .catch(() => {
        // Non-fatal if SW registration fails in private browsing
      });
  });
}
