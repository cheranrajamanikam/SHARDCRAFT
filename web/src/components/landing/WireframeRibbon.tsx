import { useEffect, useRef } from 'react';
import { usePrefersReducedMotion } from '../../hooks/useReducedMotion';

export interface WireframeRibbonProps {
  className?: string;
  /** Number of parallel mesh ribbon strands. */
  strands?: number;
  /** Animation speed multiplier. */
  speed?: number;
  /** Draw faint bandwidth pulses racing along the strands. */
  pulses?: boolean;
}

interface ProjectedPoint {
  x: number;
  y: number;
  z: number;
  scale: number;
}

const CAMERA_Z = 4.4;
const ROWS = 5;
const COLS = 58;

function project(x: number, y: number, z: number, cx: number, cy: number, fov: number): ProjectedPoint {
  const denom = Math.max(0.5, CAMERA_Z - z);
  const scale = fov / denom;
  return { x: cx + x * scale, y: cy + y * scale, z, scale };
}

/**
 * Flowing 3D wireframe mesh bandwidth ribbon rendered on a DPR-capped 2D
 * canvas. Multiple ribbon strands undulate through perspective space with
 * crimson edge highlights and racing bandwidth pulses. Pauses offscreen and
 * renders a single static frame when reduced motion is requested; degrades to
 * a no-op when a 2D context is unavailable.
 */
export function WireframeRibbon({
  className = '',
  strands = 4,
  speed = 1,
  pulses = true,
}: WireframeRibbonProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameRef = useRef<number | null>(null);
  const pointerRef = useRef({ x: 0, y: 0, tx: 0, ty: 0 });
  const reduced = usePrefersReducedMotion();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let visible = true;
    let lastTime = 0;
    let elapsed = 1.8;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      width = Math.max(1, rect.width);
      height = Math.max(1, rect.height);
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const strandCount = Math.max(1, Math.min(7, Math.round(strands)));
    const rowCount = ROWS;

    const pointAt = (
      strand: number,
      u: number,
      row: number,
      t: number,
      cx: number,
      cy: number,
      fov: number,
    ): ProjectedPoint => {
      const strandOffset = (strand - (strandCount - 1) / 2) * 0.36;
      const rowOffset = (row - (rowCount - 1) / 2) / (rowCount - 1);
      const twist = Math.sin(u * Math.PI * 1.35 + t * 0.55 + strand * 0.7) * 0.42;
      const width = 0.34 + Math.sin(Math.PI * Math.min(1, Math.max(0, u))) * 0.76;
      const worldX = (u - 0.5) * 7.2;
      const wave = Math.sin(u * Math.PI * 2.6 - t * 0.95 + strand * 0.55) * 0.5;
      const wave2 = Math.cos(u * Math.PI * 1.7 + t * 0.62 + strand * 0.3) * 0.24;
      const worldY = (wave + wave2 + strandOffset + rowOffset * width) * 0.98;
      const worldZ = Math.cos(u * Math.PI * 2.1 - t * 0.72 + strand * 0.4) * 0.86 + rowOffset * twist - 0.35;

      // Subtle pointer parallax camera tilt.
      const tiltX = pointerRef.current.y * 0.16;
      const tiltY = pointerRef.current.x * 0.2;
      const cosX = Math.cos(tiltX);
      const sinX = Math.sin(tiltX);
      const y1 = worldY * cosX - worldZ * sinX;
      const z1 = worldY * sinX + worldZ * cosX;
      const cosY = Math.cos(tiltY);
      const sinY = Math.sin(tiltY);
      const x2 = worldX * cosY + z1 * sinY;
      const z2 = -worldX * sinY + z1 * cosY;
      return project(x2, y1, z2, cx, cy, fov);
    };

    const draw = (t: number) => {
      ctx.clearRect(0, 0, width, height);
      const cx = width / 2;
      const cy = height * 0.5;
      const fov = Math.min(width, height * 1.8) * 0.62;

      ctx.globalCompositeOperation = 'lighter';

      for (let s = 0; s < strandCount; s++) {
        const rows: ProjectedPoint[][] = [];
        for (let r = 0; r < rowCount; r++) {
          const row: ProjectedPoint[] = [];
          for (let c = 0; c <= COLS; c++) {
            row.push(pointAt(s, c / COLS, r, t, cx, cy, fov));
          }
          rows.push(row);
        }

        const strandAlpha = 0.24 + (s / Math.max(1, strandCount - 1)) * 0.28;
        const isHero = s === Math.floor(strandCount / 2);

        // Long edge lines (bandwidth lanes).
        for (let r = 0; r < rowCount; r++) {
          ctx.beginPath();
          for (let c = 0; c <= COLS; c++) {
            const p = rows[r][c];
            if (c === 0) ctx.moveTo(p.x, p.y);
            else ctx.lineTo(p.x, p.y);
          }
          const grad = ctx.createLinearGradient(0, 0, width, 0);
          const edge = r === 0 || r === rowCount - 1;
          grad.addColorStop(0, 'rgba(255,46,116,0)');
          grad.addColorStop(0.18, edge ? 'rgba(255,46,116,0.68)' : 'rgba(255,143,179,0.32)');
          grad.addColorStop(0.5, isHero && edge ? 'rgba(255,190,214,0.86)' : 'rgba(255,90,146,0.48)');
          grad.addColorStop(0.82, edge ? 'rgba(255,46,116,0.58)' : 'rgba(255,143,179,0.26)');
          grad.addColorStop(1, 'rgba(255,46,116,0)');
          ctx.strokeStyle = grad;
          ctx.lineWidth = edge ? 1.45 : 0.75;
          ctx.globalAlpha = strandAlpha * (edge ? 1 : 0.7);
          ctx.stroke();
        }

        // Cross-section wires give the mesh its wireframe depth.
        ctx.lineWidth = 0.8;
        for (let c = 0; c <= COLS; c += 2) {
          const pTop = rows[0][c];
          const pBottom = rows[rowCount - 1][c];
          ctx.beginPath();
          ctx.moveTo(pTop.x, pTop.y);
          ctx.lineTo(pBottom.x, pBottom.y);
          ctx.strokeStyle = 'rgba(255,112,160,0.22)';
          ctx.globalAlpha = strandAlpha * (0.5 + pTop.scale * 0.0002);
          ctx.stroke();
        }

        // Bandwidth pulses racing along the leading edges.
        if (pulses) {
          for (let k = 0; k < 2; k++) {
            const travel = (t * 0.14 * speed + k * 0.5 + s * 0.17) % 1;
            const idx = Math.floor(travel * COLS);
            const a = rows[0][Math.max(0, idx - 3)];
            const p = rows[0][idx];
            const b = rows[0][Math.min(COLS, idx + 4)];
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.strokeStyle = 'rgba(255,214,228,0.95)';
            ctx.lineWidth = 2.2;
            ctx.globalAlpha = Math.sin(Math.PI * travel) * 0.85;
            ctx.shadowColor = '#FF2E74';
            ctx.shadowBlur = 14;
            ctx.stroke();
            ctx.shadowBlur = 0;

            ctx.beginPath();
            ctx.arc(p.x, p.y, Math.max(1.1, p.scale * 1.7), 0, Math.PI * 2);
            ctx.fillStyle = '#FFE3EC';
            ctx.globalAlpha = Math.sin(Math.PI * travel) * 0.9;
            ctx.fill();
          }
        }
      }

      // Distant particle dust to deepen the volume.
      for (let i = 0; i < 26; i++) {
        const u = (i * 0.173 + t * 0.012) % 1;
        const px = ((i * 97) % 100) / 100;
        const py = ((i * 53) % 100) / 100;
        const depth = 0.35 + ((i * 31) % 100) / 140;
        const x = cx + (px - 0.5) * width * (0.7 + u * 0.3);
        const y = cy + (py - 0.5) * height * 0.86;
        ctx.globalAlpha = 0.08 + depth * 0.16;
        ctx.fillStyle = i % 4 === 0 ? '#FF6B9C' : '#FFFFFF';
        ctx.beginPath();
        ctx.arc(x, y, 0.6 + depth * 1.1, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
    };

    const tick = (now: number) => {
      frameRef.current = window.requestAnimationFrame(tick);
      if (!visible) return;
      const dt = Math.min(0.05, lastTime ? (now - lastTime) / 1000 : 0.016);
      lastTime = now;
      elapsed += dt * speed;

      const ptr = pointerRef.current;
      ptr.x += (ptr.tx - ptr.x) * 0.045;
      ptr.y += (ptr.ty - ptr.y) * 0.045;

      draw(elapsed);
    };

    const start = () => {
      resize();
      if (reduced) {
        draw(elapsed);
        return;
      }
      if (frameRef.current !== null) window.cancelAnimationFrame(frameRef.current);
      lastTime = 0;
      frameRef.current = window.requestAnimationFrame(tick);
    };

    const onPointerMove = (event: PointerEvent) => {
      if (typeof window === 'undefined') return;
      pointerRef.current.tx = (event.clientX / Math.max(1, window.innerWidth) - 0.5) * 2;
      pointerRef.current.ty = (event.clientY / Math.max(1, window.innerHeight) - 0.5) * 2;
    };

    let observer: IntersectionObserver | null = null;
    if (typeof IntersectionObserver !== 'undefined') {
      observer = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          visible = entry ? entry.isIntersecting : true;
        },
        { threshold: 0.02 },
      );
      observer.observe(canvas);
    }

    let resizeObserver: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      resizeObserver = new ResizeObserver(() => {
        resize();
        if (reduced) draw(elapsed);
      });
      resizeObserver.observe(canvas);
    }
    window.addEventListener('resize', resize);
    window.addEventListener('pointermove', onPointerMove, { passive: true });

    start();

    return () => {
      if (frameRef.current !== null) {
        window.cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
      observer?.disconnect();
      resizeObserver?.disconnect();
      window.removeEventListener('resize', resize);
      window.removeEventListener('pointermove', onPointerMove);
    };
  }, [reduced, strands, speed, pulses]);

  return <canvas ref={canvasRef} className={className} aria-hidden="true" />;
}

export default WireframeRibbon;
