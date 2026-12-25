import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  Code2,
  Copy,
  Download,
  Eye,
  FileText,
  ShieldCheck,
  X,
} from 'lucide-react';
import { downloadTextFile, exportScorecard } from '../lib/api';
import type { SimulationResult } from '../types';

/* ------------------------------------------------------------------ */
/* Lightweight Markdown preview renderer                               */
/* ------------------------------------------------------------------ */

const INLINE_RE = /(\*\*[^*]+\*\*|`[^`]+`|_[^_]+_)/g;

function renderInline(text: string, keyPrefix: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  let lastIndex = 0;
  let index = 0;
  let match: RegExpExecArray | null;
  INLINE_RE.lastIndex = 0;
  while ((match = INLINE_RE.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(<span key={`${keyPrefix}-t${index}`}>{text.slice(lastIndex, match.index)}</span>);
      index += 1;
    }
    const token = match[0];
    if (token.startsWith('**')) {
      nodes.push(
        <strong key={`${keyPrefix}-b${index}`} className="font-semibold text-white/92">
          {token.slice(2, -2)}
        </strong>,
      );
    } else if (token.startsWith('`')) {
      nodes.push(
        <code
          key={`${keyPrefix}-c${index}`}
          className="sc-mono rounded-md border border-white/[0.08] bg-white/[0.045] px-1 py-0.5 text-[0.88em] text-[#B4F558]"
        >
          {token.slice(1, -1)}
        </code>,
      );
    } else {
      nodes.push(
        <em key={`${keyPrefix}-i${index}`} className="text-white/54">
          {token.slice(1, -1)}
        </em>,
      );
    }
    index += 1;
    lastIndex = match.index + token.length;
  }
  if (lastIndex < text.length) {
    nodes.push(<span key={`${keyPrefix}-t${index}`}>{text.slice(lastIndex)}</span>);
  }
  return nodes;
}

function splitTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((cell) => cell.trim());
}

function isSeparatorRow(line: string): boolean {
  const cells = splitTableRow(line);
  return cells.length > 0 && cells.every((cell) => /^:?-{3,}:?$/.test(cell));
}

function cellAlign(separatorCell: string | undefined): 'left' | 'right' | 'center' {
  if (!separatorCell) return 'left';
  const left = separatorCell.startsWith(':');
  const right = separatorCell.endsWith(':');
  if (left && right) return 'center';
  if (right) return 'right';
  return 'left';
}

function MarkdownPreview({ markdown }: { markdown: string }) {
  const blocks = useMemo<React.ReactNode[]>(() => {
    const lines = markdown.split(/\r?\n/);
    const out: React.ReactNode[] = [];
    let i = 0;
    let blockKey = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) {
        i += 1;
        continue;
      }

      if (trimmed.startsWith('|')) {
        const tableLines: string[] = [];
        while (i < lines.length && lines[i].trim().startsWith('|')) {
          tableLines.push(lines[i].trim());
          i += 1;
        }
        if (tableLines.length >= 2) {
          const headers = splitTableRow(tableLines[0]);
          const hasSeparator = isSeparatorRow(tableLines[1]);
          const separatorCells = hasSeparator ? splitTableRow(tableLines[1]) : [];
          const bodyRows = (hasSeparator ? tableLines.slice(2) : tableLines.slice(1)).map(splitTableRow);
          const k = blockKey++;
          out.push(
            <div key={`table-${k}`} className="my-3 overflow-x-auto rounded-xl border border-white/[0.07]">
              <table className="w-full border-collapse text-left text-[10.5px]">
                <thead>
                  <tr className="border-b border-white/[0.08] bg-white/[0.03]">
                    {headers.map((header, col) => (
                      <th
                        key={`h-${col}`}
                        scope="col"
                        className={[
                          'sc-mono-caps whitespace-nowrap px-2.5 py-2 text-[7.5px] font-semibold text-white/44',
                          cellAlign(separatorCells[col]) === 'right'
                            ? 'text-right'
                            : cellAlign(separatorCells[col]) === 'center'
                              ? 'text-center'
                              : 'text-left',
                        ].join(' ')}
                      >
                        {renderInline(header, `th-${k}-${col}`)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {bodyRows.map((cells, row) => (
                    <tr
                      key={`r-${row}`}
                      className="border-b border-white/[0.045] last:border-0 hover:bg-white/[0.022]"
                    >
                      {headers.map((_, col) => {
                        const align = cellAlign(separatorCells[col]);
                        return (
                          <td
                            key={`c-${col}`}
                            className={[
                              'px-2.5 py-2 align-top leading-snug text-white/72',
                              align === 'right'
                                ? 'sc-mono whitespace-nowrap text-right tabular-nums'
                                : align === 'center'
                                  ? 'text-center'
                                  : 'text-left',
                            ].join(' ')}
                          >
                            {renderInline(cells[col] ?? '', `td-${k}-${row}-${col}`)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>,
          );
          continue;
        }
        // Degenerate table line falls through to paragraph.
        out.push(
          <p key={`p-${blockKey++}`} className="my-1 text-[10.5px] text-white/62">
            {renderInline(trimmed, `p-${blockKey}`)}
          </p>,
        );
        continue;
      }

      if (trimmed.startsWith('# ')) {
        const k = blockKey++;
        out.push(
          <h2 key={`h1-${k}`} className="mt-1 mb-2 text-[16px] font-semibold tracking-[-0.015em] text-white/94">
            {renderInline(trimmed.slice(2), `h1-${k}`)}
          </h2>,
        );
        i += 1;
        continue;
      }

      if (trimmed.startsWith('## ')) {
        const k = blockKey++;
        out.push(
          <h3
            key={`h2-${k}`}
            className="sc-mono-caps mt-4 mb-2 flex items-center gap-2 border-t border-white/[0.055] pt-3 text-[8.5px] font-semibold text-[#FF8FB3] first:mt-1"
          >
            <span className="size-1.5 rounded-full bg-[#FF2E74]" />
            {renderInline(trimmed.slice(3), `h2-${k}`)}
          </h3>,
        );
        i += 1;
        continue;
      }

      if (trimmed.startsWith('- ')) {
        const items: string[] = [];
        while (i < lines.length && lines[i].trim().startsWith('- ')) {
          items.push(lines[i].trim().slice(2));
          i += 1;
        }
        const k = blockKey++;
        out.push(
          <ul key={`ul-${k}`} className="my-1.5 space-y-1.5">
            {items.map((item, idx) => (
              <li key={`li-${k}-${idx}`} className="flex items-start gap-2 text-[10.5px] leading-relaxed text-white/66">
                <span className="mt-[6px] size-1 shrink-0 rounded-full bg-[#B4F558]/70" />
                <span>{renderInline(item, `li-${k}-${idx}`)}</span>
              </li>
            ))}
          </ul>,
        );
        continue;
      }

      const k = blockKey++;
      out.push(
        <p key={`p-${k}`} className="my-1 text-[10.5px] leading-relaxed text-white/66">
          {renderInline(trimmed, `p-${k}`)}
        </p>,
      );
      i += 1;
    }
    return out;
  }, [markdown]);

  return <div data-testid="scorecard-rendered">{blocks}</div>;
}

/* ------------------------------------------------------------------ */
/* Clipboard helper                                                    */
/* ------------------------------------------------------------------ */

async function copyMarkdown(text: string): Promise<boolean> {
  try {
    if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* fall through to execCommand */
  }
  if (typeof document === 'undefined') return false;
  try {
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = typeof document.execCommand === 'function' && document.execCommand('copy');
    area.remove();
    return ok;
  } catch {
    return false;
  }
}

/* ------------------------------------------------------------------ */
/* Scorecard preview modal                                             */
/* ------------------------------------------------------------------ */

export interface ScorecardModalProps {
  result: SimulationResult;
  open: boolean;
  onClose: () => void;
}

/**
 * Markdown Architecture & MFU Scorecard preview modal with rendered/source
 * toggle, 1-click Copy, .md download, Escape/backdrop dismissal and focus
 * restoration. Loads the live scorecard when the Go API is reachable and
 * falls back to the deterministic browser scorecard otherwise.
 */
export function ScorecardModal({ result, open, onClose }: ScorecardModalProps) {
  const [markdown, setMarkdown] = useState(result.scorecard);
  const [source, setSource] = useState<'offline' | 'live'>('offline');
  const [mode, setMode] = useState<'preview' | 'source'>('preview');
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState(false);
  const [downloaded, setDownloaded] = useState(false);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const copyTimer = useRef<number | null>(null);
  const downloadTimer = useRef<number | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  // Reset + resolve live scorecard whenever the modal opens or result changes.
  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    setMarkdown(result.scorecard);
    setSource('offline');
    setCopied(false);
    setCopyError(false);
    setDownloaded(false);
    exportScorecard(result)
      .then((outcome) => {
        if (cancelled) return;
        setMarkdown(outcome.data);
        setSource(outcome.source);
      })
      .catch(() => {
        /* deterministic browser scorecard stays visible */
      });
    return () => {
      cancelled = true;
    };
  }, [open, result]);

  // Escape dismissal, body scroll lock and focus restoration.
  useEffect(() => {
    if (!open) return;
    const previousFocus = typeof document !== 'undefined' ? (document.activeElement as HTMLElement | null) : null;
    const previousOverflow = typeof document !== 'undefined' ? document.body.style.overflow : '';
    if (typeof document !== 'undefined') document.body.style.overflow = 'hidden';
    dialogRef.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onCloseRef.current();
      }
    };
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('keydown', onKey);
      if (typeof document !== 'undefined') document.body.style.overflow = previousOverflow;
      previousFocus?.focus?.();
    };
  }, [open]);

  useEffect(
    () => () => {
      if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
      if (downloadTimer.current !== null) window.clearTimeout(downloadTimer.current);
    },
    [],
  );

  const filename = `shardcraft-${result.presetId}-${result.topologyId}-scorecard.md`;
  const lineCount = useMemo(() => markdown.split(/\r?\n/).length, [markdown]);
  const charCount = markdown.length;

  const handleCopy = useCallback(async () => {
    const ok = await copyMarkdown(markdown);
    setCopied(ok);
    setCopyError(!ok);
    if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
    if (ok) {
      copyTimer.current = window.setTimeout(() => setCopied(false), 2200);
    }
  }, [markdown]);

  const handleDownload = useCallback(() => {
    const ok = downloadTextFile(filename, markdown, 'text/markdown');
    setDownloaded(ok);
    if (downloadTimer.current !== null) window.clearTimeout(downloadTimer.current);
    if (ok) {
      downloadTimer.current = window.setTimeout(() => setDownloaded(false), 2600);
    }
  }, [filename, markdown]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-[90] flex items-center justify-center bg-black/72 p-3 backdrop-blur-sm sm:p-6"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="scorecard-modal-title"
        data-testid="scorecard-modal"
        tabIndex={-1}
        className="flex max-h-[88vh] w-full max-w-[860px] flex-col overflow-hidden rounded-[1.5rem] border border-white/[0.11] bg-[#080b0e]/98 shadow-[0_50px_120px_-30px_rgba(0,0,0,1)] outline-none backdrop-blur-2xl"
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-white/[0.07] px-4 py-3.5 sm:px-5">
          <div className="flex min-w-0 items-center gap-2.5">
            <span className="grid size-9 shrink-0 place-items-center rounded-xl border border-[#B4F558]/25 bg-[#0F291E]/55 text-[#B4F558]">
              <FileText size={16} />
            </span>
            <div className="min-w-0">
              <p className="sc-mono-caps text-[8px] text-white/38">Architecture Export</p>
              <h2 id="scorecard-modal-title" className="truncate text-[14px] font-semibold leading-tight text-white/92">
                Architecture &amp; MFU Scorecard
              </h2>
              <p className="sc-mono mt-0.5 truncate text-[8.5px] text-white/34">
                {result.graph.name} &middot; {result.summary.topology} &middot; {(result.summary.mfu * 100).toFixed(1)}% MFU
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close scorecard preview"
            data-testid="close-scorecard"
            className="grid size-8 shrink-0 place-items-center rounded-xl border border-white/[0.08] bg-white/[0.035] text-white/48 transition-colors hover:border-white/20 hover:text-white"
          >
            <X size={14} />
          </button>
        </div>

        {/* Toolbar */}
        <div className="flex flex-wrap items-center gap-2 border-b border-white/[0.06] bg-white/[0.018] px-4 py-2.5 sm:px-5">
          <div className="flex items-center gap-1 rounded-xl border border-white/[0.08] bg-black/25 p-0.5" role="tablist" aria-label="Scorecard view">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'preview'}
              onClick={() => setMode('preview')}
              className={[
                'sc-mono inline-flex h-7 items-center gap-1.5 rounded-lg px-2.5 text-[9.5px] transition-colors',
                mode === 'preview' ? 'bg-white/[0.09] text-white' : 'text-white/42 hover:text-white/78',
              ].join(' ')}
            >
              <Eye size={11} /> Preview
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'source'}
              onClick={() => setMode('source')}
              className={[
                'sc-mono inline-flex h-7 items-center gap-1.5 rounded-lg px-2.5 text-[9.5px] transition-colors',
                mode === 'source' ? 'bg-white/[0.09] text-white' : 'text-white/42 hover:text-white/78',
              ].join(' ')}
            >
              <Code2 size={11} /> Markdown
            </button>
          </div>

          <span className="sc-mono hidden items-center gap-1.5 rounded-full border border-white/[0.07] bg-black/20 px-2 py-1 text-[8px] text-white/36 sm:inline-flex">
            {source === 'live' ? (
              <>
                <ShieldCheck size={9} className="text-[#B4F558]" /> live API scorecard
              </>
            ) : (
              <>offline deterministic scorecard</>
            )}
          </span>
          <span className="sc-mono hidden text-[8px] text-white/28 md:inline">
            {lineCount} lines &middot; {charCount.toLocaleString()} chars
          </span>

          <div className="ml-auto flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={handleDownload}
              data-testid="download-scorecard"
              className="sc-mono inline-flex h-8 items-center gap-1.5 rounded-xl border border-white/[0.09] bg-white/[0.035] px-2.5 text-[9.5px] text-white/62 transition-colors hover:border-white/20 hover:text-white"
            >
              {downloaded ? <Check size={11} className="text-[#B4F558]" /> : <Download size={11} />}
              {downloaded ? 'Saved .md' : '.md'}
            </button>
            <button
              type="button"
              onClick={() => void handleCopy()}
              aria-label="Copy scorecard Markdown"
              data-testid="copy-scorecard"
              className={[
                'sc-mono inline-flex h-8 items-center gap-1.5 rounded-xl border px-3 text-[9.5px] font-semibold transition-all duration-200',
                copied
                  ? 'border-[#B4F558]/40 bg-[#0F291E]/70 text-[#B4F558]'
                  : 'border-[#FF2E74]/35 bg-[#FF0F5B]/[0.14] text-[#FF8FB3] hover:bg-[#FF0F5B]/[0.24] hover:text-white',
              ].join(' ')}
            >
              {copied ? <Check size={11} /> : <Copy size={11} />}
              {copied ? 'Copied!' : 'Copy Markdown'}
            </button>
          </div>
        </div>

        {/* Copy feedback */}
        <div
          role="status"
          aria-live="polite"
          data-testid="scorecard-copy-status"
          className={[
            'sc-mono flex min-h-[22px] items-center gap-1.5 px-4 text-[8.5px] sm:px-5',
            copyError ? 'text-[#FF8FB3]' : copied ? 'text-[#B4F558]' : 'text-white/26',
          ].join(' ')}
        >
          {copyError ? (
            <>
              <AlertCircle size={10} /> Clipboard access was blocked. Switch to Markdown view and copy manually.
            </>
          ) : copied ? (
            <>
              <Check size={10} /> Markdown scorecard copied to clipboard - paste into docs, PRs or issues.
            </>
          ) : (
            <>Render preview or copy the raw Markdown source in one click.</>
          )}
        </div>

        {/* Preview / source body */}
        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-2 sm:px-5" data-testid="scorecard-preview">
          {mode === 'preview' ? (
            <MarkdownPreview markdown={markdown} />
          ) : (
            <pre className="sc-mono m-0 overflow-x-auto whitespace-pre-wrap break-words rounded-xl border border-white/[0.06] bg-[#06080a]/80 p-3 text-[10px] leading-relaxed text-white/68">
              {markdown}
            </pre>
          )}
        </div>

        {/* Footer */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.07] px-4 py-2.5 sm:px-5">
          <span className="sc-mono truncate text-[8px] text-white/28">{filename}</span>
          <span className="sc-mono text-[8px] text-white/28">Escape or click outside to close</span>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Export card trigger                                                 */
/* ------------------------------------------------------------------ */

export interface ScorecardCardProps {
  result: SimulationResult;
  onOpen: () => void;
  className?: string;
}

/**
 * Compact scorecard export card docked beside the Perfetto exporter with a
 * one-click trigger to open the Markdown preview modal.
 */
export function ScorecardCard({ result, onOpen, className = '' }: ScorecardCardProps) {
  const scorecard = result.scorecard;
  const lines = scorecard.split(/\r?\n/).length;
  const summaryLine = scorecard.split(/\r?\n/).find((line) => line.startsWith('**Workload:**')) ?? '';

  return (
    <section
      aria-label="Architecture and MFU scorecard export"
      data-testid="scorecard-card"
      className={['studio-panel flex flex-col overflow-hidden rounded-[1.4rem] p-4', className].join(' ')}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#B4F558]">
            <FileText size={14} strokeWidth={2} />
          </span>
          <div>
            <p className="sc-mono-caps text-[8px] text-white/38">Markdown Export</p>
            <p className="text-[12.5px] font-semibold leading-tight text-white/86">
              Architecture &amp; MFU Scorecard
            </p>
          </div>
        </div>
        <span className="sc-mono rounded-full border border-[#B4F558]/22 bg-[#0F291E]/50 px-2 py-1 text-[8px] text-[#B4F558]">
          .md
        </span>
      </div>

      <p className="sc-prose mt-3 text-[10px] leading-relaxed text-white/42">
        A complete Markdown briefing covering the executive before/after table, efficiency breakdown, synthesized
        collectives, Shardy priority rounds and topology health.
      </p>

      <div className="mt-3 grid grid-cols-3 gap-1.5">
        <div className="rounded-xl border border-white/[0.055] bg-black/20 px-2.5 py-2">
          <p className="sc-mono-caps text-[7px] text-white/32">MFU</p>
          <p className="sc-mono mt-0.5 text-[12px] font-semibold tabular-nums text-[#B4F558]">
            {(result.summary.mfu * 100).toFixed(1)}%
          </p>
        </div>
        <div className="rounded-xl border border-white/[0.055] bg-black/20 px-2.5 py-2">
          <p className="sc-mono-caps text-[7px] text-white/32">Lines</p>
          <p className="sc-mono mt-0.5 text-[12px] font-semibold tabular-nums text-white/86">{lines}</p>
        </div>
        <div className="rounded-xl border border-white/[0.055] bg-black/20 px-2.5 py-2">
          <p className="sc-mono-caps text-[7px] text-white/32">Rounds</p>
          <p className="sc-mono mt-0.5 text-[12px] font-semibold tabular-nums text-white/86">
            {result.shardy.rounds.length}
          </p>
        </div>
      </div>

      <div className="mt-3 rounded-xl border border-white/[0.055] bg-[#070a0d]/70 p-2.5">
        <p className="sc-mono-caps text-[7px] text-white/30">Scorecard excerpt</p>
        <p className="sc-mono mt-1 line-clamp-2 text-[9px] leading-relaxed text-white/56">
          {(summaryLine || scorecard.split(/\r?\n/)[0] || '').replace(/\*\*/g, '')}
        </p>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={onOpen}
          data-testid="open-scorecard"
          className="inline-flex h-9 flex-1 items-center justify-center gap-1.5 rounded-xl border border-[#B4F558]/30 bg-[#0F291E]/55 px-3 text-[10.5px] font-semibold text-[#B4F558] transition-all duration-200 hover:bg-[#0F291E]/80 hover:text-white"
        >
          <Eye size={13} /> Preview &amp; Copy Scorecard
        </button>
      </div>

      <p className="sc-mono mt-2.5 border-t border-white/[0.06] pt-2 text-[8px] text-white/28">
        Rendered preview &middot; one-click clipboard copy &middot; deterministic offline or live API source
      </p>
    </section>
  );
}

export default ScorecardModal;
