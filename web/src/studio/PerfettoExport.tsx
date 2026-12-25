import { useCallback, useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Download,
  ExternalLink,
  FileJson,
  Loader2,
  MonitorPlay,
  ShieldAlert,
  Terminal,
} from 'lucide-react';
import { downloadTextFile, exportPerfetto } from '../lib/api';
import type { SimulationResult } from '../types';

export type PerfettoDownloadStatus = 'idle' | 'working' | 'done' | 'error';

export interface PerfettoDownloadState {
  status: PerfettoDownloadStatus;
  source?: 'offline' | 'live';
  filename?: string;
  events?: number;
  bytes?: number;
  error?: string;
}

export interface PerfettoDownloadController extends PerfettoDownloadState {
  download: () => Promise<void>;
}

/**
 * Shared Perfetto downloader controller used by the export panel and the
 * command bar. Serializes Chrome Trace Event JSON, triggers a browser
 * download and records the resolved trace event count and payload size.
 */
export function usePerfettoDownload(result: SimulationResult): PerfettoDownloadController {
  const [state, setState] = useState<PerfettoDownloadState>({ status: 'idle' });
  const timerRef = useRef<number | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  const resetKey = `${result.presetId}|${result.topologyId}|${result.algorithm}|${result.id}`;
  useEffect(() => {
    setState({ status: 'idle' });
  }, [resetKey]);

  const download = useCallback(async () => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    setState({ status: 'working' });
    try {
      const outcome = await exportPerfetto(result);
      const content = JSON.stringify(outcome.data, null, 2);
      const traceEvents = Array.isArray(outcome.data?.traceEvents)
        ? (outcome.data.traceEvents as unknown[]).length
        : result.gantt.tasks.length;
      const ok = downloadTextFile(outcome.filename, content, outcome.mime);
      if (!mountedRef.current) return;
      if (!ok) {
        setState({
          status: 'error',
          source: outcome.source,
          filename: outcome.filename,
          events: traceEvents,
          bytes: content.length,
          error: 'The browser blocked the download. Open the JSON in a new tab and save it manually.',
        });
        return;
      }
      setState({
        status: 'done',
        source: outcome.source,
        filename: outcome.filename,
        events: traceEvents,
        bytes: content.length,
      });
      timerRef.current = window.setTimeout(() => {
        if (mountedRef.current) setState((prev) => (prev.status === 'done' ? { ...prev, status: 'idle' } : prev));
      }, 6000);
    } catch (error) {
      if (!mountedRef.current) return;
      setState({
        status: 'error',
        error: error instanceof Error ? error.message : 'Unable to build the Perfetto trace.',
      });
    }
  }, [result]);

  return { ...state, download };
}

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

export interface PerfettoExportProps {
  result: SimulationResult;
  className?: string;
}

const GUIDE_STEPS = [
  {
    title: 'Download the Chrome Trace JSON',
    body: 'Click Download Perfetto JSON to generate a deterministic trace with per-rank compute, collective, exposed-gap and bubble slices plus link-utilization counters.',
  },
  {
    title: 'Open ui.perfetto.dev',
    body: 'Launch the Perfetto Web UI in any Chromium, Firefox or Safari tab. Nothing is uploaded to a server; all trace parsing happens locally in your browser.',
  },
  {
    title: 'Load the .perfetto.json file',
    body: 'Choose "Open trace file" in the Perfetto sidebar and pick the downloaded JSON. Each rank appears as a process with Compute, Collective, Exposed and Bubble tracks.',
  },
];

/**
 * Perfetto Chrome-Trace JSON downloader card with trace statistics and a
 * concrete ui.perfetto.dev launch guide. Works seamlessly against the Go
 * backend when online and falls back to the deterministic browser trace.
 */
export function PerfettoExport({ result, className = '' }: PerfettoExportProps) {
  const controller = usePerfettoDownload(result);
  const previewFilename = `shardcraft-${result.presetId}-${result.topologyId}-${result.algorithm}.perfetto.json`;
  const previewEvents = Array.isArray(result.perfetto?.traceEvents)
    ? (result.perfetto.traceEvents as unknown[]).length
    : result.gantt.tasks.length;
  const working = controller.status === 'working';
  const done = controller.status === 'done';
  const error = controller.status === 'error';

  return (
    <section
      aria-label="Perfetto trace exporter"
      data-testid="perfetto-exporter"
      className={['studio-panel overflow-hidden rounded-[1.4rem] p-4', className].join(' ')}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#FF5C8D]">
            <FileJson size={14} strokeWidth={2} />
          </span>
          <div>
            <p className="sc-mono-caps text-[8px] text-white/38">Trace Export</p>
            <p className="text-[12.5px] font-semibold leading-tight text-white/86">
              Perfetto Chrome Trace JSON
            </p>
          </div>
        </div>
        <span className="sc-mono inline-flex items-center gap-1.5 rounded-full border border-[#FF2E74]/22 bg-[#FF0F5B]/[0.07] px-2 py-1 text-[8px] text-[#FF8FB3]">
          <span className="size-1.5 rounded-full bg-[#FF2E74] shadow-[0_0_8px_rgba(255,46,116,0.9)]" />
          Chrome Trace Event format
        </span>
      </div>

      {/* Trace summary tiles */}
      <div className="mt-3 grid grid-cols-3 gap-1.5">
        <div className="rounded-xl border border-white/[0.055] bg-black/20 px-2.5 py-2">
          <p className="sc-mono-caps text-[7px] text-white/32">Trace events</p>
          <p className="sc-mono mt-0.5 text-[12px] font-semibold tabular-nums text-white/86">{previewEvents}</p>
        </div>
        <div className="rounded-xl border border-white/[0.055] bg-black/20 px-2.5 py-2">
          <p className="sc-mono-caps text-[7px] text-white/32">Track streams</p>
          <p className="sc-mono mt-0.5 text-[12px] font-semibold tabular-nums text-white/86">4 per rank</p>
        </div>
        <div className="rounded-xl border border-white/[0.055] bg-black/20 px-2.5 py-2">
          <p className="sc-mono-caps text-[7px] text-white/32">Step window</p>
          <p className="sc-mono mt-0.5 text-[12px] font-semibold tabular-nums text-white/86">
            {result.summary.stepMs.toFixed(2)} ms
          </p>
        </div>
      </div>

      {/* Filename + action */}
      <div className="mt-3 flex flex-wrap items-center gap-2 rounded-xl border border-white/[0.06] bg-[#070a0d]/70 p-2.5">
        <div className="min-w-0 flex-1">
          <p className="sc-mono-caps text-[7px] text-white/30">Output file</p>
          <p className="sc-mono mt-0.5 truncate text-[9.5px] text-white/68" title={previewFilename}>
            {previewFilename}
          </p>
        </div>
        <button
          type="button"
          onClick={() => void controller.download()}
          disabled={working}
          data-testid="download-perfetto"
          className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-xl border border-[#FF2E74]/35 bg-[#FF0F5B]/[0.14] px-3 text-[10.5px] font-semibold text-[#FF8FB3] transition-all duration-200 hover:bg-[#FF0F5B]/[0.24] hover:text-white disabled:cursor-wait disabled:opacity-55"
        >
          {working ? (
            <Loader2 size={13} className="animate-spin" />
          ) : done ? (
            <CheckCircle2 size={13} />
          ) : (
            <Download size={13} />
          )}
          {working ? 'Building trace...' : done ? 'Downloaded' : 'Download Perfetto JSON'}
        </button>
      </div>

      {/* Status line */}
      <div
        role="status"
        aria-live="polite"
        data-testid="perfetto-status"
        className={[
          'sc-mono mt-2 flex min-h-[18px] items-center gap-1.5 text-[8.5px]',
          error ? 'text-[#FF8FB3]' : done ? 'text-[#B4F558]' : 'text-white/34',
        ].join(' ')}
      >
        {error ? (
          <>
            <ShieldAlert size={11} /> {controller.error}
          </>
        ) : done ? (
          <>
            <CheckCircle2 size={11} /> {controller.filename} saved &middot; {controller.events} events &middot;{' '}
            {controller.bytes !== undefined ? formatSize(controller.bytes) : '0 B'} &middot; {controller.source} source
          </>
        ) : working ? (
          <>
            <Loader2 size={11} className="animate-spin" /> Resolving trace source and serializing JSON...
          </>
        ) : (
          <>
            <Terminal size={11} /> JSON trace is generated deterministically in the browser or streamed from the Go API.
          </>
        )}
      </div>

      {/* Launch guide */}
      <div className="mt-3 rounded-xl border border-[#38BDF8]/15 bg-[#38BDF8]/[0.035] p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="flex items-center gap-1.5 text-[10.5px] font-semibold text-white/82">
            <MonitorPlay size={12} className="text-[#38BDF8]" />
            Launch guide &middot; ui.perfetto.dev
          </p>
          <a
            href="https://ui.perfetto.dev/"
            target="_blank"
            rel="noopener noreferrer"
            className="sc-mono inline-flex items-center gap-1 rounded-lg border border-[#38BDF8]/25 bg-[#38BDF8]/10 px-2 py-1 text-[8.5px] text-[#7DD3FC] transition-colors hover:bg-[#38BDF8]/20 hover:text-white"
          >
            Open Perfetto UI <ExternalLink size={9} />
          </a>
        </div>
        <ol className="mt-2.5 space-y-2">
          {GUIDE_STEPS.map((step, index) => (
            <li key={step.title} className="flex items-start gap-2.5">
              <span className="sc-mono grid size-5 shrink-0 place-items-center rounded-full border border-[#38BDF8]/25 bg-[#38BDF8]/10 text-[8px] font-semibold text-[#7DD3FC]">
                {index + 1}
              </span>
              <div className="min-w-0">
                <p className="text-[10px] font-semibold text-white/78">{step.title}</p>
                <p className="sc-prose mt-0.5 text-[9.5px] leading-snug text-white/38">{step.body}</p>
              </div>
            </li>
          ))}
        </ol>
        <p className="sc-mono mt-2.5 border-t border-white/[0.055] pt-2 text-[8px] leading-relaxed text-white/30">
          Track guide: <span className="text-[#34D399]">compute</span> &middot;{' '}
          <span className="text-[#38BDF8]">collective</span> &middot;{' '}
          <span className="text-[#FF8FB3]">exposed</span> &middot;{' '}
          <span className="text-[#FCD34D]">bubble</span> &middot; link utilization counters at pid 999.
        </p>
      </div>
    </section>
  );
}

export default PerfettoExport;
