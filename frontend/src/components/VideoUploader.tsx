import { useId, useRef, useState } from 'react';
import {
  Activity,
  Camera,
  Film,
  Hand,
  Info,
  Loader2,
  RefreshCw,
  Upload,
  Waves,
} from 'lucide-react';
import type { UploadResponse } from '../api/client';

interface VideoUploaderProps {
  video: UploadResponse | null;
  isLoading: boolean;
  loadingLabel: string | null;
  onUploadFile: (file: File) => void;
  onLoadDemo: (signalType: 'motion' | 'color' | 'moving_arm') => void;
  onResetVideo: () => void;
}

const ACCEPTED_EXTENSIONS = '.mp4,.mov,.avi,.webm,.mkv';

export function VideoUploader({
  video,
  isLoading,
  loadingLabel,
  onUploadFile,
  onLoadDemo,
  onResetVideo,
}: VideoUploaderProps) {
  const fileInputId = useId();
  const cameraInputId = useId();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFileChange = (files: FileList | null) => {
    const file = files?.[0];
    if (file && !isLoading) {
      onUploadFile(file);
    }
  };

  if (video) {
    return (
      <section
        aria-label="Loaded video summary"
        className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3 shadow-xs"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex min-w-0 flex-wrap items-center gap-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[var(--accent-soft)] text-[var(--accent-color)]">
              <Film className="h-5 w-5" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-[var(--text-primary)]">
                {video.filename}
              </p>
              <div className="mt-0.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-[var(--text-muted)]">
                <span>
                  {video.width} &times; {video.height}
                </span>
                <span aria-hidden="true">&bull;</span>
                <span>{video.fps.toFixed(2).replace(/\.00$/, '')} fps</span>
                <span aria-hidden="true">&bull;</span>
                <span>{video.frame_count} frames</span>
                <span aria-hidden="true">&bull;</span>
                <span>{video.duration_seconds.toFixed(2)}s</span>
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={onResetVideo}
            disabled={isLoading}
            className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--accent-color)] hover:text-[var(--accent-color)] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Change Video
          </button>
        </div>

        {video.clipped_notice && (
          <div className="mt-2.5 flex items-start gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]/70 px-3 py-2 text-xs text-[var(--text-secondary)]">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--accent-color)]" aria-hidden="true" />
            <span>{video.clipped_notice}</span>
          </div>
        )}
      </section>
    );
  }

  return (
    <section
      aria-label="Upload or load a demo video"
      className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 shadow-xs sm:p-6"
    >
      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (!isLoading) setIsDragging(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          setIsDragging(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          handleFileChange(e.dataTransfer.files);
        }}
        onClick={() => {
          if (!isLoading) fileInputRef.current?.click();
        }}
        onKeyDown={(e) => {
          if (!isLoading && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            fileInputRef.current?.click();
          }
        }}
        role="button"
        tabIndex={isLoading ? -1 : 0}
        aria-disabled={isLoading}
        aria-labelledby={`${fileInputId}-label`}
        className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-7 text-center transition sm:px-6 sm:py-9 ${
          isDragging
            ? 'border-[var(--accent-color)] bg-[var(--accent-soft)]'
            : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)]/60 hover:border-[var(--accent-color)]'
        } ${isLoading ? 'cursor-wait opacity-75' : 'cursor-pointer'}`}
      >
        <input
          ref={fileInputRef}
          id={fileInputId}
          type="file"
          accept={`video/*,${ACCEPTED_EXTENSIONS}`}
          className="sr-only"
          disabled={isLoading}
          onChange={(e) => {
            handleFileChange(e.target.files);
            e.target.value = '';
          }}
        />

        <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-[var(--accent-soft)] text-[var(--accent-color)]">
          {isLoading ? (
            <Loader2 className="h-6 w-6 animate-spin" aria-hidden="true" />
          ) : (
            <Upload className="h-6 w-6" aria-hidden="true" />
          )}
        </div>

        <h2
          id={`${fileInputId}-label`}
          className="text-base font-semibold text-[var(--text-primary)]"
        >
          {isLoading
            ? loadingLabel ?? 'Loading video...'
            : 'Choose a video or drag & drop'}
        </h2>
        <p className="mt-1 max-w-md text-xs text-[var(--text-muted)] sm:text-sm">
          Reveal subtle pulse, breathing, or vibrations — even on handheld footage or a moving arm.
        </p>
      </div>

      {/* Primary Mobile Actions + Demo Benchmarks */}
      <div className="mt-4 flex flex-col gap-3 border-t border-[var(--border-subtle)] pt-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={cameraInputRef}
            id={cameraInputId}
            type="file"
            accept="video/*"
            capture="environment"
            className="sr-only"
            disabled={isLoading}
            onChange={(e) => {
              handleFileChange(e.target.files);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            disabled={isLoading}
            onClick={() => cameraInputRef.current?.click()}
            className="inline-flex min-h-[44px] flex-1 cursor-pointer items-center justify-center gap-2 rounded-xl bg-[var(--accent-color)] px-4 py-2.5 text-xs font-semibold text-[var(--accent-text)] shadow-xs transition hover:bg-[var(--accent-hover)] disabled:cursor-not-allowed disabled:opacity-50 sm:flex-none"
          >
            <Camera className="h-4 w-4" aria-hidden="true" />
            Record Video
          </button>

          <button
            type="button"
            disabled={isLoading}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex min-h-[44px] flex-1 cursor-pointer items-center justify-center gap-2 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-4 py-2.5 text-xs font-semibold text-[var(--text-primary)] transition hover:border-[var(--accent-color)] hover:text-[var(--accent-color)] disabled:cursor-not-allowed disabled:opacity-50 sm:flex-none"
          >
            <Upload className="h-4 w-4" aria-hidden="true" />
            Choose Video
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="w-full text-[11px] font-medium tracking-wide text-[var(--text-muted)] uppercase sm:w-auto">
            Try demo:
          </span>

          <button
            type="button"
            disabled={isLoading}
            onClick={() => onLoadDemo('moving_arm')}
            className="inline-flex min-h-[40px] flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-3 py-2 text-xs font-semibold text-[var(--text-primary)] transition hover:border-[var(--accent-color)] hover:text-[var(--accent-color)] disabled:cursor-not-allowed disabled:opacity-50 sm:flex-none"
          >
            <Hand className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
            Moving Arm
          </button>

          <button
            type="button"
            disabled={isLoading}
            onClick={() => onLoadDemo('motion')}
            className="inline-flex min-h-[40px] flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-3 py-2 text-xs font-semibold text-[var(--text-primary)] transition hover:border-[var(--accent-color)] hover:text-[var(--accent-color)] disabled:cursor-not-allowed disabled:opacity-50 sm:flex-none"
          >
            <Waves className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
            Motion (2 Hz)
          </button>

          <button
            type="button"
            disabled={isLoading}
            onClick={() => onLoadDemo('color')}
            className="inline-flex min-h-[40px] flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-3 py-2 text-xs font-semibold text-[var(--text-primary)] transition hover:border-[var(--accent-color)] hover:text-[var(--accent-color)] disabled:cursor-not-allowed disabled:opacity-50 sm:flex-none"
          >
            <Activity className="h-3.5 w-3.5 text-[var(--accent-color)]" aria-hidden="true" />
            Pulse (1.5 Hz)
          </button>
        </div>
      </div>
    </section>
  );
}
