import { useEffect, useId, useRef, useState } from 'react';
import {
  Activity,
  Camera,
  Film,
  Hand,
  Info,
  Loader2,
  RefreshCw,
  Scissors,
  Upload,
  Video,
  Waves,
} from 'lucide-react';
import type { UploadResponse } from '../api/client';

export interface PendingTrimClip {
  file: File;
  duration: number;
  width: number;
  height: number;
  previewUrl: string;
}

interface VideoUploaderProps {
  video: UploadResponse | null;
  isLoading: boolean;
  loadingLabel: string | null;
  pendingTrim: PendingTrimClip | null;
  onUploadFile: (file: File) => void;
  onConfirmTrim: (file: File, startTime: number, endTime: number) => void;
  onCancelTrim: () => void;
  onLoadDemo: (signalType: 'motion' | 'color' | 'moving_arm') => void;
  onOpenLiveCamera: () => void;
  onResetVideo: () => void;
}

const ACCEPTED_EXTENSIONS = '.mp4,.mov,.avi,.webm,.mkv';

export function VideoUploader({
  video,
  isLoading,
  loadingLabel,
  pendingTrim,
  onUploadFile,
  onConfirmTrim,
  onCancelTrim,
  onLoadDemo,
  onOpenLiveCamera,
  onResetVideo,
}: VideoUploaderProps) {
  const fileInputId = useId();
  const cameraInputId = useId();
  const trimId = useId();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);
  const trimVideoRef = useRef<HTMLVideoElement>(null);

  const [isDragging, setIsDragging] = useState(false);
  const [trimStart, setTrimStart] = useState(0);
  const [trimLen, setTrimLen] = useState(5.0);

  useEffect(() => {
    if (pendingTrim) {
      setTrimStart(0);
      setTrimLen(Math.min(6.0, Math.max(1.0, Number(pendingTrim.duration.toFixed(1)))));
    }
  }, [pendingTrim]);

  useEffect(() => {
    if (trimVideoRef.current && pendingTrim) {
      trimVideoRef.current.currentTime = trimStart;
    }
  }, [trimStart, pendingTrim]);

  const handleFileChange = (files: FileList | null) => {
    const file = files?.[0];
    if (file && !isLoading) {
      onUploadFile(file);
    }
  };

  if (pendingTrim) {
    const maxStart = Math.max(0, Number((pendingTrim.duration - 1.0).toFixed(1)));
    const safeLen = Math.min(6.0, Number((pendingTrim.duration - trimStart).toFixed(3)));
    const actualLen = Math.min(trimLen, safeLen);
    const endTime = Number((trimStart + actualLen).toFixed(3));
    const estFps = 30;
    const stepSec = 1 / estFps;
    const totalFrames = Math.max(1, Math.round(pendingTrim.duration * estFps));
    const inFrame = Math.round(trimStart * estFps);
    const outFrame = Math.round(endTime * estFps);

    const stepIn = (deltaFrames: number) => {
      const next = Math.max(0, Math.min(maxStart, Number((trimStart + deltaFrames * stepSec).toFixed(3))));
      setTrimStart(next);
      if (trimVideoRef.current) trimVideoRef.current.currentTime = next;
    };

    const stepOut = (deltaFrames: number) => {
      const nextLen = Math.max(
        1.0,
        Math.min(Math.max(1.0, safeLen), Number((actualLen + deltaFrames * stepSec).toFixed(3))),
      );
      setTrimLen(nextLen);
      if (trimVideoRef.current) trimVideoRef.current.currentTime = Math.min(pendingTrim.duration, trimStart + nextLen);
    };

    return (
      <section
        aria-label="Trim video clip"
        className="flex flex-col gap-4 rounded-2xl border border-[var(--accent-color)] bg-[var(--bg-surface)] p-4 shadow-xs sm:p-5"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Scissors className="h-4 w-4 text-[var(--accent-color)]" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">
              Select up to 6s Window ({pendingTrim.file.name})
            </h2>
          </div>
          <span className="font-mono text-xs text-[var(--text-muted)]">
            Frames {inFrame}–{outFrame} / {totalFrames} ({pendingTrim.duration.toFixed(1)}s @ {estFps}fps grid)
          </span>
        </div>

        <video
          ref={trimVideoRef}
          src={pendingTrim.previewUrl}
          controls
          playsInline
          muted
          className="mx-auto max-h-60 w-full max-w-xl rounded-xl border border-[var(--border-strong)] bg-black object-contain"
        />

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor={`${trimId}-start`} className="font-medium text-[var(--text-secondary)]">
                Start Time (In)
              </label>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => stepIn(-1)}
                  className="cursor-pointer rounded border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-1.5 py-0.5 font-mono text-[10px] hover:border-[var(--accent-color)]"
                  title="Step In-point back 1 frame"
                >
                  -1f
                </button>
                <span className="font-mono font-semibold">{trimStart.toFixed(2)}s</span>
                <button
                  type="button"
                  onClick={() => stepIn(1)}
                  className="cursor-pointer rounded border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-1.5 py-0.5 font-mono text-[10px] hover:border-[var(--accent-color)]"
                  title="Step In-point forward 1 frame"
                >
                  +1f
                </button>
              </div>
            </div>
            <input
              id={`${trimId}-start`}
              type="range"
              min={0}
              max={maxStart}
              step={0.05}
              value={trimStart}
              onChange={(e) => setTrimStart(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor={`${trimId}-len`} className="font-medium text-[var(--text-secondary)]">
                Clip Length (max 6s)
              </label>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => stepOut(-1)}
                  className="cursor-pointer rounded border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-1.5 py-0.5 font-mono text-[10px] hover:border-[var(--accent-color)]"
                  title="Step Out-point back 1 frame"
                >
                  -1f
                </button>
                <span className="font-mono font-semibold">
                  {actualLen.toFixed(2)}s ({trimStart.toFixed(1)}–{endTime.toFixed(1)}s)
                </span>
                <button
                  type="button"
                  onClick={() => stepOut(1)}
                  className="cursor-pointer rounded border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-1.5 py-0.5 font-mono text-[10px] hover:border-[var(--accent-color)]"
                  title="Step Out-point forward 1 frame"
                >
                  +1f
                </button>
              </div>
            </div>
            <input
              id={`${trimId}-len`}
              type="range"
              min={1.0}
              max={Math.max(1.0, safeLen)}
              step={0.05}
              value={actualLen}
              onChange={(e) => setTrimLen(Number(e.target.value))}
              className="w-full"
            />
          </div>
        </div>

        <div className="flex flex-wrap justify-end gap-2">
          <button
            type="button"
            disabled={isLoading}
            onClick={onCancelTrim}
            className="min-h-[40px] cursor-pointer rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-muted)] px-4 py-2 text-xs font-semibold text-[var(--text-primary)]"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={isLoading}
            onClick={() => onConfirmTrim(pendingTrim.file, trimStart, endTime)}
            className="inline-flex min-h-[40px] cursor-pointer items-center gap-2 rounded-xl bg-[var(--accent-color)] px-4 py-2 text-xs font-semibold text-[var(--accent-text)] shadow-xs hover:bg-[var(--accent-hover)] disabled:opacity-50"
          >
            {isLoading ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                {loadingLabel ?? 'Decoding...'}
              </>
            ) : (
              'Decode Selected Clip'
            )}
          </button>
        </div>
      </section>
    );
  }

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

          <button
            type="button"
            disabled={isLoading}
            onClick={onOpenLiveCamera}
            className="inline-flex min-h-[44px] flex-1 cursor-pointer items-center justify-center gap-2 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-elevated)] px-3.5 py-2.5 text-xs font-semibold text-[var(--text-primary)] transition hover:border-[var(--accent-color)] hover:text-[var(--accent-color)] disabled:cursor-not-allowed disabled:opacity-50 sm:flex-none"
          >
            <Video className="h-4 w-4 text-[var(--accent-color)]" aria-hidden="true" />
            Live Camera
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
