import { useEffect, useMemo, useState } from 'react';
import { History, Mic, Trash2, TrendingUp, X } from 'lucide-react';
import {
  deleteSession,
  listSessions,
  saveSession,
  type MeasurementSession,
} from '../storage/sessionDb';

interface SpeechRecognitionResultEventLike {
  results: ArrayLike<ArrayLike<{ transcript: string }>>;
}

interface SpeechRecognitionInstanceLike {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  onresult: ((event: SpeechRecognitionResultEventLike) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
}

type SpeechRecognitionCtorLike = new () => SpeechRecognitionInstanceLike;

interface WindowWithSpeech {
  SpeechRecognition?: SpeechRecognitionCtorLike;
  webkitSpeechRecognition?: SpeechRecognitionCtorLike;
}

interface SessionHistoryProps {
  refreshTrigger: number;
  onClose: () => void;
}

export function SessionHistory({ refreshTrigger, onClose }: SessionHistoryProps) {
  const [sessions, setSessions] = useState<MeasurementSession[]>([]);
  const [filterPreset, setFilterPreset] = useState<'all' | MeasurementSession['preset']>('all');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [noteDraft, setNoteDraft] = useState('');
  const [tagDraft, setTagDraft] = useState('');
  const [isListening, setIsListening] = useState(false);

  const load = async () => {
    const rows = await listSessions();
    setSessions(rows);
  };

  useEffect(() => {
    void load();
  }, [refreshTrigger]);

  const filtered = useMemo(
    () =>
      filterPreset === 'all'
        ? sessions
        : sessions.filter((s) => s.preset === filterPreset),
    [sessions, filterPreset],
  );

  const stats = useMemo(() => {
    if (filtered.length === 0) return null;
    const allHaveBpm = filtered.every((s) => s.bpm !== undefined);
    const vals = filtered.map((s) => (allHaveBpm ? (s.bpm as number) : s.dominantHz));
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
    return { min, avg, max, unit: allHaveBpm ? 'BPM' : 'Hz', vals: vals.slice(0, 14).reverse() };
  }, [filtered]);

  const speechCtor =
    typeof window !== 'undefined'
      ? (window as unknown as WindowWithSpeech).SpeechRecognition ??
        (window as unknown as WindowWithSpeech).webkitSpeechRecognition
      : undefined;

  const startVoiceDictation = () => {
    if (!speechCtor || isListening) return;
    try {
      const rec = new speechCtor();
      rec.lang = 'en-US';
      rec.interimResults = false;
      rec.maxAlternatives = 1;
      setIsListening(true);
      rec.onresult = (ev) => {
        const text = ev.results[0]?.[0]?.transcript ?? '';
        if (text) setNoteDraft((prev) => (prev ? `${prev} ${text}` : text));
      };
      rec.onerror = () => setIsListening(false);
      rec.onend = () => setIsListening(false);
      rec.start();
    } catch {
      setIsListening(false);
    }
  };

  const handleSaveEdit = async (s: MeasurementSession) => {
    const updated: MeasurementSession = {
      ...s,
      note: noteDraft.trim(),
      tags: tagDraft
        .split(',')
        .map((t) => t.trim())
        .filter(Boolean),
    };
    await saveSession(updated);
    setEditingId(null);
    await load();
  };

  const handleDelete = async (id: string) => {
    await deleteSession(id);
    await load();
  };

  const wW = 280;
  const wH = 68;
  const pad = 8;

  return (
    <section
      aria-label="Measurement session history"
      className="flex flex-col gap-4 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-xs sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <History className="h-4 w-4 text-[var(--accent-color)]" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            Longitudinal Session History ({sessions.length})
          </h2>
        </div>

        <button
          type="button"
          onClick={onClose}
          className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-2.5 py-1 text-xs font-semibold text-[var(--text-primary)]"
        >
          <X className="h-3.5 w-3.5" aria-hidden="true" />
          Close
        </button>
      </div>

      <div className="flex flex-wrap gap-1.5 text-xs">
        {(['all', 'pulse', 'breathing', 'tremor', 'vibration'] as const).map((p) => (
          <button
            key={p}
            type="button"
            onClick={() => setFilterPreset(p)}
            className={`cursor-pointer rounded-lg border px-2.5 py-1 font-semibold capitalize ${
              filterPreset === p
                ? 'border-[var(--accent-color)] bg-[var(--accent-soft)] text-[var(--accent-color)]'
                : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
            }`}
          >
            {p}
          </button>
        ))}
      </div>

      {stats && (
        <div className="flex flex-col gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/50 p-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-col gap-1 text-xs">
            <span className="inline-flex items-center gap-1 font-semibold text-[var(--text-primary)]">
              <TrendingUp className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
              Session Trend ({stats.unit})
            </span>
            <div className="flex gap-3 font-mono text-[11px] text-[var(--text-secondary)]">
              <span>Min: {stats.min.toFixed(1)}</span>
              <span>Avg: {stats.avg.toFixed(1)}</span>
              <span>Max: {stats.max.toFixed(1)}</span>
            </div>
          </div>

          {stats.vals.length >= 2 && (
            <svg viewBox={`0 0 ${wW} ${wH}`} className="h-16 w-full max-w-xs">
              <polyline
                fill="none"
                stroke="var(--accent-color)"
                strokeWidth={2}
                strokeLinejoin="round"
                points={stats.vals
                  .map((v, i) => {
                    const x = pad + (i / Math.max(1, stats.vals.length - 1)) * (wW - 2 * pad);
                    const span = Math.max(1e-3, stats.max - stats.min);
                    const y = wH - pad - ((v - stats.min) / span) * (wH - 2 * pad);
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(' ')}
              />
            </svg>
          )}
        </div>
      )}

      {filtered.length === 0 ? (
        <p className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/40 p-4 text-center text-xs text-[var(--text-muted)]">
          No saved sessions yet. Run an analysis and click &ldquo;Save Session&rdquo; to track trends over time.
        </p>
      ) : (
        <div className="grid grid-cols-1 gap-2.5">
          {filtered.map((s) => (
            <div
              key={s.id}
              className="flex flex-col gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/40 p-3 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {s.thumbnailDataUrl && (
                    <img
                      src={s.thumbnailDataUrl}
                      alt=""
                      className="h-9 w-14 rounded border border-[var(--border-strong)] object-cover"
                    />
                  )}
                  <div>
                    <div className="flex items-center gap-1.5 font-semibold text-[var(--text-primary)]">
                      <span className="capitalize">{s.preset}</span>
                      <span className="font-mono text-[var(--accent-color)]">
                        {s.dominantHz.toFixed(2)} Hz
                        {s.bpm != null ? ` (${s.bpm.toFixed(0)} BPM)` : ''}
                      </span>
                      {s.hrvRmssdMs != null && (
                        <span className="font-mono text-rose-400">HRV {s.hrvRmssdMs.toFixed(0)}ms</span>
                      )}
                    </div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      {new Date(s.createdAt).toLocaleString()} &middot; SNR {s.snrDb.toFixed(1)} dB
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      setEditingId(editingId === s.id ? null : s.id);
                      setNoteDraft(s.note);
                      setTagDraft(s.tags.join(', '));
                    }}
                    className="cursor-pointer rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 text-[11px] font-semibold"
                  >
                    {editingId === s.id ? 'Cancel' : 'Edit Note'}
                  </button>
                  <button
                    type="button"
                    aria-label="Delete session"
                    onClick={() => void handleDelete(s.id)}
                    className="cursor-pointer rounded border border-[var(--danger-border)] bg-[var(--danger-bg)] p-1 text-[var(--danger-text)]"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              {editingId === s.id ? (
                <div className="flex flex-col gap-2 pt-1">
                  <div className="flex gap-1.5">
                    <input
                      type="text"
                      placeholder="Notes..."
                      value={noteDraft}
                      onChange={(e) => setNoteDraft(e.target.value)}
                      className="flex-1 rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
                    />
                    {speechCtor && (
                      <button
                        type="button"
                        onClick={startVoiceDictation}
                        title="Dictate note via microphone"
                        className={`cursor-pointer rounded border px-2 py-1 text-xs ${
                          isListening
                            ? 'border-rose-500 bg-rose-500/20 text-rose-400'
                            : 'border-[var(--border-strong)] bg-[var(--bg-surface)]'
                        }`}
                      >
                        <Mic className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      placeholder="Tags (comma-separated)..."
                      value={tagDraft}
                      onChange={(e) => setTagDraft(e.target.value)}
                      className="flex-1 rounded border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
                    />
                    <button
                      type="button"
                      onClick={() => void handleSaveEdit(s)}
                      className="cursor-pointer rounded bg-[var(--accent-color)] px-3 py-1 font-semibold text-[var(--accent-text)]"
                    >
                      Save
                    </button>
                  </div>
                </div>
              ) : (
                (s.note || s.tags.length > 0) && (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--text-secondary)]">
                    {s.tags.map((t) => (
                      <span
                        key={t}
                        className="rounded bg-[var(--accent-soft)] px-1.5 py-0.5 font-medium text-[var(--accent-color)]"
                      >
                        #{t}
                      </span>
                    ))}
                    {s.note && <span>{s.note}</span>}
                  </div>
                )
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
