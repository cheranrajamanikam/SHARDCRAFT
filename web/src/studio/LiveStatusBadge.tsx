import { useEffect } from 'react';
import { Loader2, Radio, RefreshCw, Wifi, WifiOff } from 'lucide-react';
import { SimulationSocket } from '../lib/api';
import type { StudioEngine } from './useStudioEngine';

export type LiveMode = 'live' | 'offline' | 'connecting';

/** Classifies the current connection + engine source into a single mode. */
export function resolveLiveMode(engine: StudioEngine): LiveMode {
  const { connection, source } = engine;
  if (connection.mode === 'connecting') return 'connecting';
  if (connection.wsConnected || connection.apiReachable || connection.mode === 'live' || source === 'live') {
    return 'live';
  }
  return 'offline';
}

/**
 * Keeps a dedicated resilient `/ws/sim` socket attached only while the Go API
 * is reachable. The socket updates global connection state (wsConnected),
 * which drives the live WebSocket badge. Offline mode opens zero sockets.
 */
export function useLiveWebSocket(engine: StudioEngine): void {
  const apiReachable = engine.connection.apiReachable;
  useEffect(() => {
    if (!apiReachable || typeof WebSocket === 'undefined') return;
    const socket = new SimulationSocket();
    socket.connect();
    return () => socket.disconnect();
  }, [apiReachable]);
}

export interface LiveStatusBadgeProps {
  engine: StudioEngine;
  className?: string;
}

/**
 * Live WebSocket status badge for the Studio header. Shows LIVE / OFFLINE /
 * SYNCING with a pulsing dot, API + WebSocket sub-state, and an accessible
 * description of the active execution backend.
 */
export function LiveStatusBadge({ engine, className = '' }: LiveStatusBadgeProps) {
  useLiveWebSocket(engine);
  const { connection, source, loadingLive } = engine;
  const mode = resolveLiveMode(engine);
  const live = mode === 'live';
  const connecting = mode === 'connecting';
  const wsLabel = connection.wsConnected ? 'WS live' : connection.apiReachable ? 'WS standby' : 'WS off';
  const label = connecting ? 'SYNCING' : live ? 'LIVE' : 'OFFLINE';
  const backendLabel = live ? 'Go live engine' : connecting ? 'Probing Go API' : 'Browser deterministic engine';
  const title = `${backendLabel} - ${wsLabel}${connection.message ? ` - ${connection.message}` : ''}${
    source === 'live' ? ' - displaying live API result' : ' - displaying offline result'
  }`;

  return (
    <div
      data-testid="live-status-badge"
      data-mode={mode}
      role="status"
      aria-live="polite"
      aria-label={`Studio connection mode: ${label}, ${wsLabel}, ${backendLabel}`}
      title={title}
      className={[
        'sc-mono inline-flex h-8 items-center gap-2 rounded-full border px-3 text-[8.5px] font-semibold tracking-[0.08em] transition-colors duration-300',
        connecting
          ? 'border-[#F59E0B]/35 bg-[#F59E0B]/10 text-[#FCD34D]'
          : live
            ? 'border-[#B4F558]/32 bg-[#0F291E]/60 text-[#B4F558]'
            : 'border-white/[0.09] bg-white/[0.035] text-white/58',
        className,
      ].join(' ')}
    >
      <span className="relative flex size-2 shrink-0">
        {live ? (
          <span className="absolute inline-flex size-full animate-ping rounded-full bg-[#B4F558] opacity-55" />
        ) : connecting ? (
          <span className="absolute inline-flex size-full animate-pulse rounded-full bg-[#F59E0B] opacity-60" />
        ) : null}
        <span
          className={[
            'relative inline-flex size-2 rounded-full',
            connecting ? 'bg-[#F59E0B]' : live ? 'bg-[#B4F558]' : 'bg-white/34',
          ].join(' ')}
        />
      </span>
      {connecting ? (
        <Loader2 size={11} className="animate-spin" />
      ) : live ? (
        <Wifi size={11} />
      ) : (
        <WifiOff size={11} />
      )}
      <span>{label}</span>
      <span className="hidden h-3 w-px bg-current opacity-20 sm:inline-block" />
      <span
        className={[
          'hidden items-center gap-1 rounded-full px-1.5 py-0.5 text-[7.5px] font-medium tracking-[0.04em] sm:inline-flex',
          connection.wsConnected
            ? 'bg-[#B4F558]/12 text-[#B4F558]'
            : connection.apiReachable
              ? 'bg-white/[0.06] text-white/54'
              : 'bg-black/20 text-white/36',
        ].join(' ')}
      >
        <Radio size={8} />
        {wsLabel}
      </span>
      {loadingLive ? <Loader2 size={10} className="animate-spin opacity-60" /> : null}
    </div>
  );
}

export interface ModeIndicatorProps {
  engine: StudioEngine;
  className?: string;
}

/**
 * Seamless Offline/Live execution mode indicator. A compact status rail that
 * explains which engine is serving results, reflects the WebSocket state, and
 * lets the user re-probe the Go API without leaving the cockpit.
 */
export function ModeIndicator({ engine, className = '' }: ModeIndicatorProps) {
  const { connection, source, loadingLive, refreshLive, notice } = engine;
  const mode = resolveLiveMode(engine);
  const live = mode === 'live';
  const connecting = mode === 'connecting';
  const headline = connecting
    ? 'Probing live Go engine'
    : live
      ? 'Live mode'
      : 'Offline mode';
  const detail = live
    ? source === 'live'
      ? 'Results streamed from the Go compiler API with automatic offline fallback.'
      : 'Go API reachable - waiting for the live result overlay.'
    : connecting
      ? 'Checking /api/v1/health before switching to the live backend.'
      : 'Deterministic browser engine - simulations, sweeps, chaos and exports run locally.';
  const wsText = connection.wsConnected ? 'WebSocket connected' : connection.apiReachable ? 'WebSocket standby' : 'WebSocket idle';

  return (
    <div
      data-testid="mode-indicator"
      data-mode={mode}
      role="status"
      aria-live="polite"
      className={[
        'mb-2.5 flex flex-wrap items-center justify-between gap-2 rounded-2xl border px-3 py-2 transition-colors duration-300',
        connecting
          ? 'border-[#F59E0B]/22 bg-[#F59E0B]/[0.055]'
          : live
            ? 'border-[#B4F558]/20 bg-[#0F291E]/35'
            : 'border-white/[0.065] bg-white/[0.022]',
        className,
      ].join(' ')}
    >
      <div className="flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-1">
        <span
          className={[
            'sc-mono inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2 py-0.5 text-[8px] font-semibold uppercase tracking-[0.09em]',
            connecting
              ? 'border-[#F59E0B]/30 bg-[#F59E0B]/10 text-[#FCD34D]'
              : live
                ? 'border-[#B4F558]/30 bg-[#0F291E]/65 text-[#B4F558]'
                : 'border-white/[0.09] bg-black/20 text-white/58',
          ].join(' ')}
        >
          <span
            className={[
              'size-1.5 rounded-full',
              connecting ? 'animate-pulse bg-[#F59E0B]' : live ? 'bg-[#B4F558]' : 'bg-white/36',
            ].join(' ')}
          />
          {headline}
        </span>
        <p className="sc-prose min-w-0 text-[10px] text-white/48" title={notice ?? connection.message}>
          {detail}
        </p>
      </div>

      <div className="flex shrink-0 items-center gap-2">
        <span className="sc-mono hidden items-center gap-1.5 text-[8px] text-white/34 md:inline-flex">
          <span
            className={[
              'size-1.5 rounded-full',
              connection.wsConnected
                ? 'bg-[#B4F558] shadow-[0_0_8px_rgba(180,245,88,0.8)]'
                : connection.apiReachable
                  ? 'bg-white/44'
                  : 'bg-white/18',
            ].join(' ')}
          />
          {wsText}
        </span>
        <button
          type="button"
          onClick={refreshLive}
          data-testid="mode-refresh"
          aria-label="Re-probe live API connection"
          title="Re-probe /api/v1/health and refresh the live result"
          className="sc-mono inline-flex h-7 items-center gap-1.5 rounded-lg border border-white/[0.08] bg-white/[0.03] px-2 text-[8.5px] text-white/48 transition-colors hover:border-white/20 hover:text-white"
        >
          <RefreshCw size={10} className={loadingLive ? 'animate-spin' : ''} />
          {loadingLive ? 'Probing' : 'Re-probe'}
        </button>
      </div>
    </div>
  );
}

export default LiveStatusBadge;
