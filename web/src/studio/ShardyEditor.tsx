import { useMemo, useRef, useState } from 'react';
import { Check, Code2, Copy, RotateCcw } from 'lucide-react';
import { PRESETS } from '../offline';
import type { SimulationResult, TensorSharding } from '../types';

export interface ShardyEditorProps {
  result: SimulationResult;
  className?: string;
}

function formatSharding(axes: Record<string, string[]>, rank: number): string {
  const dims: string[] = [];
  for (let d = 0; d < rank; d++) {
    const list = axes[String(d)] ?? [];
    dims.push(list.length > 0 ? `{${list.map((a) => `"${a}"`).join(', ')}}` : '{?}');
  }
  return `[${dims.join(', ')}]`;
}

/**
 * Generates a StableHLO/Shardy-style MLIR listing from the live simulation's
 * propagated shardings, mesh and round resolutions.
 */
export function buildShardyIr(result: SimulationResult): string {
  const preset = PRESETS.find((p) => p.id === result.presetId) ?? PRESETS[0];
  const meshAxes = preset.mesh.axes.map((a) => `"${a.name}"=${a.size}`).join(', ');
  const shardy = result.shardy;
  const lines: string[] = [];

  lines.push('// SHARDCRAFT - Shardy propagation IR');
  lines.push(`// preset: ${preset.id} | mesh: ${preset.mesh.axes.map((a) => `${a.name}=${a.size}`).join(' x ')}`);
  lines.push(
    `// rounds: ${shardy.rounds.length} | changes: ${shardy.totalChanges} | converged: ${shardy.converged} | iterations: ${shardy.iterations}`,
  );
  lines.push('');
  lines.push(`sdy.mesh @mesh = <[${meshAxes}]>`);
  lines.push('');
  lines.push('module @shardcraft {');
  lines.push('  func.func @forward_step(%arg0: tensor<?x...x' + (preset.tensors[0]?.dtype.toLowerCase() ?? 'bf16') + '>) {');

  for (const round of shardy.rounds) {
    lines.push(
      `    // Round ${round.id} - ${round.name} (priority ${round.priority}) | axes: ${
        round.axes.length > 0 ? round.axes.join(', ') : 'none'
      } | ${round.changes} change${round.changes === 1 ? '' : 's'}`,
    );
  }
  if (shardy.rounds.length > 0) lines.push('');

  for (let i = 0; i < preset.tensors.length; i++) {
    const tensor = preset.tensors[i];
    const sharding: TensorSharding = shardy.shardings[tensor.name] ?? { axes: {} };
    const shape = tensor.shape.join('x');
    const dtype = tensor.dtype.toLowerCase();
    const varName = `%${tensor.name.replace(/[^a-zA-Z0-9_]/g, '_')}`;
    const dims = formatSharding(sharding.axes, tensor.shape.length);
    const unreduced = sharding.unreduced && sharding.unreduced.length > 0 ? `, unreduced={${sharding.unreduced.join(', ')}}` : '';
    lines.push(`    // ${tensor.role}: ${tensor.name} (${shape}x${dtype})`);
    lines.push(
      `    ${varName} = sdy.sharding_constraint %arg${i} {sdy.sharding = #sdy.sharding<@mesh, ${dims}${unreduced}>} : tensor<${shape}x${dtype}>`,
    );
  }

  if (shardy.barrierBlocked > 0) {
    lines.push(`    // propagation barrier: ${shardy.barrierBlocked} blocked resolution(s) due to disabled axes`);
  }
  lines.push('    return');
  lines.push('  }');
  lines.push('}');
  return lines.join('\n');
}

type TokenKind = 'comment' | 'string' | 'keyword' | 'attr' | 'number' | 'punct' | 'plain';

const TOKEN_CLASS: Record<TokenKind, string> = {
  comment: 'text-white/32 italic',
  string: 'text-[#B4F558]',
  keyword: 'text-[#FF5C8D] font-semibold',
  attr: 'text-[#7DD3FC]',
  number: 'text-[#FCD34D]',
  punct: 'text-white/38',
  plain: 'text-white/78',
};

const TOKEN_RE =
  /(\/\/.*$)|("(?:[^"\\]|\\.)*")|(#sdy\.[a-zA-Z_.]+|sdy\.[a-zA-Z_.]+)|(\b(?:module|func\.func|return|tensor|stablehlo\.[a-zA-Z_]+|bf16|fp8|fp16|f32)\b)|(\b\d+(?:\.\d+)?\b)|([{}<>()\[\],=:@?])/g;

/** Tokenizes a single IR line into syntax-highlighted spans. */
export function highlightIrLine(line: string, keyPrefix: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  let lastIndex = 0;
  let tokenIndex = 0;
  TOKEN_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = TOKEN_RE.exec(line)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(
        <span key={`${keyPrefix}-p${tokenIndex}`} className={TOKEN_CLASS.plain}>
          {line.slice(lastIndex, match.index)}
        </span>,
      );
      tokenIndex += 1;
    }
    const kind: TokenKind = match[1]
      ? 'comment'
      : match[2]
        ? 'string'
        : match[3]
          ? 'attr'
          : match[4]
            ? 'keyword'
            : match[5]
              ? 'number'
              : 'punct';
    nodes.push(
      <span key={`${keyPrefix}-t${tokenIndex}`} className={TOKEN_CLASS[kind]}>
        {match[0]}
      </span>,
    );
    tokenIndex += 1;
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < line.length) {
    nodes.push(
      <span key={`${keyPrefix}-p${tokenIndex}`} className={TOKEN_CLASS.plain}>
        {line.slice(lastIndex)}
      </span>,
    );
  }
  return nodes;
}

/**
 * Syntax-highlighted Shardy sdy.mesh / #sdy.sharding interactive code editor.
 * A transparent-text textarea overlays a tokenized highlight layer with
 * synced scrolling, line numbers, reset-to-generated and one-click copy.
 */
export function ShardyEditor({ result, className = '' }: ShardyEditorProps) {
  const generated = useMemo(() => buildShardyIr(result), [result]);
  const [code, setCode] = useState(generated);
  const [copied, setCopied] = useState(false);
  const [lastGenerated, setLastGenerated] = useState(generated);
  const preRef = useRef<HTMLPreElement | null>(null);
  const copyTimer = useRef<number | null>(null);

  // Re-sync when the underlying simulation changes (axis toggle, preset, etc.).
  if (generated !== lastGenerated) {
    setLastGenerated(generated);
    setCode(generated);
    setCopied(false);
  }

  const lines = useMemo(() => code.split('\n'), [code]);
  const dirty = code !== generated;
  const shardy = result.shardy;

  const syncScroll = (el: HTMLTextAreaElement) => {
    const pre = preRef.current;
    if (!pre) return;
    pre.scrollTop = el.scrollTop;
    pre.scrollLeft = el.scrollLeft;
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard?.writeText(code);
    } catch {
      /* clipboard unavailable - still show feedback */
    }
    setCopied(true);
    if (copyTimer.current) window.clearTimeout(copyTimer.current);
    copyTimer.current = window.setTimeout(() => setCopied(false), 1600);
  };

  return (
    <section
      aria-label="Shardy IR editor"
      data-testid="shardy-editor"
      className={['studio-panel overflow-hidden rounded-[1.4rem] p-4', className].join(' ')}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#B4F558]">
            <Code2 size={14} strokeWidth={2} />
          </span>
          <div>
            <p className="sc-mono-caps text-[8px] text-white/38">Shardy Propagation IR</p>
            <p className="text-[12.5px] font-semibold leading-tight text-white/86">
              sdy.mesh &amp; #sdy.sharding <span className="sc-mono text-[9px] font-normal text-white/34">· editable</span>
            </p>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          {dirty ? (
            <span className="sc-mono rounded-full border border-[#F59E0B]/28 bg-[#F59E0B]/10 px-2 py-1 text-[8px] text-[#FCD34D]">
              edited
            </span>
          ) : null}
          <button
            type="button"
            onClick={() => {
              setCode(generated);
              setCopied(false);
            }}
            disabled={!dirty}
            className="inline-flex h-7 items-center gap-1.5 rounded-lg border border-white/[0.08] bg-white/[0.035] px-2 text-[10px] font-medium text-white/58 transition-colors hover:border-white/20 hover:text-white disabled:cursor-not-allowed disabled:opacity-35"
          >
            <RotateCcw size={11} /> Reset IR
          </button>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex h-7 items-center gap-1.5 rounded-lg border border-[#B4F558]/25 bg-[#0F291E]/50 px-2 text-[10px] font-medium text-[#B4F558] transition-colors hover:bg-[#0F291E]/80"
          >
            {copied ? <Check size={11} /> : <Copy size={11} />}
            {copied ? 'Copied' : 'Copy IR'}
          </button>
        </div>
      </div>

      <div className="relative mt-3 h-[318px] overflow-hidden rounded-xl border border-white/[0.07] bg-[#070a0d]/85">
        <pre
          ref={preRef}
          aria-hidden="true"
          className="sc-mono pointer-events-none absolute inset-0 m-0 overflow-auto p-3 pl-[3.35rem] text-[10.5px] leading-[1.72] whitespace-pre"
        >
          {lines.map((line, index) => (
            <div key={index} className="relative min-h-[1.72em]">
              <span className="absolute -left-[2.45rem] w-[1.9rem] select-none text-right text-white/20">
                {index + 1}
              </span>
              {highlightIrLine(line, `l${index}`)}
              {index < lines.length - 1 ? '\n' : ''}
            </div>
          ))}
        </pre>
        <textarea
          data-testid="shardy-textarea"
          aria-label="Shardy sdy.mesh and sharding interactive code editor"
          value={code}
          onChange={(event) => setCode(event.target.value)}
          onScroll={(event) => syncScroll(event.currentTarget)}
          spellCheck={false}
          wrap="off"
          autoCapitalize="off"
          autoCorrect="off"
          className="sc-mono absolute inset-0 h-full w-full resize-none overflow-auto border-0 bg-transparent p-3 pl-[3.35rem] text-[10.5px] leading-[1.72] whitespace-pre text-transparent caret-white outline-none selection:bg-[#FF2E74]/30"
        />
      </div>

      <div className="sc-mono mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-white/[0.06] pt-2 text-[8.5px] text-white/40">
        <span>{shardy.rounds.length} priority rounds</span>
        <span>{shardy.steps.length} propagation steps</span>
        <span>{shardy.totalChanges} axis changes</span>
        <span>{shardy.unreduced.length} unreduced dims</span>
        <span className={`ml-auto ${shardy.converged ? 'text-[#B4F558]' : 'text-[#FCD34D]'}`}>
          {shardy.converged ? 'converged' : 'iterating'} · {lines.length} lines
        </span>
      </div>
    </section>
  );
}

export default ShardyEditor;
