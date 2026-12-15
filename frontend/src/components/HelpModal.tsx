import { HelpCircle, X } from 'lucide-react';

interface HelpModalProps {
  onClose: () => void;
}

export function HelpModal({ onClose }: HelpModalProps) {
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Stabilized EVM Quick-Start Guide"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
    >
      <div className="max-h-[88vh] w-full max-w-2xl overflow-y-auto rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-5 shadow-xl">
        <div className="mb-4 flex items-center justify-between border-b border-[var(--border-subtle)] pb-3">
          <div className="flex items-center gap-2">
            <HelpCircle className="h-5 w-5 text-[var(--accent-color)]" aria-hidden="true" />
            <h2 className="text-base font-bold text-[var(--text-primary)]">
              Stabilized EVM + LokaPulse + MoVVAT Field Guide
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close help modal"
            className="cursor-pointer rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] p-1.5 text-[var(--text-primary)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex flex-col gap-4 text-xs text-[var(--text-secondary)]">
          {/* Diagram SVG */}
          <div className="rounded-xl border border-[var(--border-subtle)] bg-slate-950 p-3">
            <svg viewBox="0 0 420 72" className="w-full">
              <rect x="6" y="12" width="90" height="48" rx="8" fill="#1e293b" stroke="#38bdf8" />
              <text x="51" y="33" textAnchor="middle" fill="#f8fafc" fontSize="9" fontWeight="bold">
                1. Capture / Trim
              </text>
              <text x="51" y="46" textAnchor="middle" fill="#94a3b8" fontSize="7.5">
                Selfie / Video / Share
              </text>
              <line x1="96" y1="36" x2="112" y2="36" stroke="#38bdf8" strokeWidth="1.5" />
              <rect x="112" y="12" width="92" height="48" rx="8" fill="#1e293b" stroke="#10b981" />
              <text x="158" y="33" textAnchor="middle" fill="#f8fafc" fontSize="9" fontWeight="bold">
                2. ROI / Mask
              </text>
              <text x="158" y="46" textAnchor="middle" fill="#94a3b8" fontSize="7.5">
                Track Box / Brush / Pins
              </text>
              <line x1="204" y1="36" x2="220" y2="36" stroke="#10b981" strokeWidth="1.5" />
              <rect x="220" y="12" width="92" height="48" rx="8" fill="#1e293b" stroke="#f59e0b" />
              <text x="266" y="33" textAnchor="middle" fill="#f8fafc" fontSize="9" fontWeight="bold">
                3. Filter / Riesz
              </text>
              <text x="266" y="46" textAnchor="middle" fill="#94a3b8" fontSize="7.5">
                Amplify or Suppress (-1x)
              </text>
              <line x1="312" y1="36" x2="328" y2="36" stroke="#f59e0b" strokeWidth="1.5" />
              <rect x="328" y="12" width="86" height="48" rx="8" fill="#1e293b" stroke="#ec4899" />
              <text x="371" y="33" textAnchor="middle" fill="#f8fafc" fontSize="9" fontWeight="bold">
                4. Inspect
              </text>
              <text x="371" y="46" textAnchor="middle" fill="#94a3b8" fontSize="7.5">
                Orbit / Kymo / Audio
              </text>
            </svg>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/40 p-3">
              <h3 className="mb-1 font-semibold text-[var(--text-primary)]">
                Target Selection &amp; Brush Mask
              </h3>
              <p>
                Draw an ROI box over a moving object (arm, pipe, motor) to activate motion-compensated
                tracking. Use the <strong>Mask</strong> tab to paint/erase weighted zones or run{' '}
                <strong>Auto-Skin</strong> for non-contact pulse isolation.
              </p>
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/40 p-3">
              <h3 className="mb-1 font-semibold text-[var(--text-primary)]">
                Directional Filter &amp; Motion Suppression
              </h3>
              <p>
                Filter motion strictly along <strong>Horizontal</strong>, <strong>Vertical</strong>,{' '}
                <strong>Radial</strong>, or a custom angle using sharpness <em>p</em>. Toggle{' '}
                <strong>Suppress (-1&times;)</strong> to attenuate unwanted tremor or vibration in the target band.
              </p>
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/40 p-3">
              <h3 className="mb-1 font-semibold text-[var(--text-primary)]">
                Visual Microphone &amp; Diagnostics
              </h3>
              <p>
                In Motion Riesz mode, micro-phase shifts synthesize a 1D acoustic waveform you can audition
                with <strong>Play Vibration Audio</strong> (1&times;/10&times;/50&times;) or export as PCM WAV. Inspect{' '}
                <strong>Residual</strong>, <strong>Freq/Phase Map</strong>, <strong>Kymograph</strong>, and <strong>X/Y Orbit</strong>.
              </p>
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/40 p-3">
              <h3 className="mb-1 font-semibold text-[var(--text-primary)]">
                Selfie Pulse, Offline PWA &amp; History
              </h3>
              <p>
                Launch <strong>Live Cam</strong> and tap <strong>Selfie Pulse</strong> for a 5-second hands-free
                facial heart-rate &amp; HRV RMSSD capture. Share mobile videos directly to the installed PWA and save
                readings to IndexedDB Session History.
              </p>
            </div>

            <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/40 p-3 sm:col-span-2">
              <h3 className="mb-1 font-semibold text-[var(--text-primary)]">
                Microphone &amp; Multi-Sensor Acoustic Fusion
              </h3>
              <p>
                Enable <strong>Mic</strong> in Live Cam or tap <strong>Mic Tune</strong> in Controls to sample high-frequency
                buzz/RPM via your microphone and lock onto stroboscopic alias frequencies. Arm the{' '}
                <strong>Knock Trigger</strong> for ring-down modal damping (&zeta; &amp; &tau;), place an{' '}
                <strong>Audio Probe</strong> crosshair to hear optical motion live, or inspect the{' '}
                <strong>Acoustic Map</strong> &amp; <strong>PCG+rPPG Pulse Transit Time</strong> on captured clips.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
