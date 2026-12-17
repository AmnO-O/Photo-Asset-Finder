import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Trash2, Maximize2, Minimize2 } from 'lucide-react';

export interface SketchPadHandle {
  /** PNG file of the drawing, or null when the canvas is blank. */
  getSketchFile: () => Promise<File | null>;
  /** Clear the drawing and reset the ink state. */
  resetSketch: () => void;
}

interface SketchPadProps {
  onInkChange?: (hasInk: boolean) => void;
}

const CANVAS_W = 1200;
const CANVAS_H = 900;

const INKS: Array<{ name: string; value: string }> = [
  { name: 'Charcoal', value: '#1F1F24' },
  { name: 'Amber', value: '#D99B00' },
  { name: 'Slate', value: '#3B6EA5' },
  { name: 'Moss', value: '#4E7A3A' },
];

/**
 * Rough sketch input. The drawing becomes a PNG, which travels the normal
 * reference-image path, so the retrieval core sees a real image embedding.
 *
 * Strokes go into an off-screen master canvas. The visible canvas only shows a
 * copy, so expanding to the full-screen view never loses the drawing.
 */
export const SketchPad = forwardRef<SketchPadHandle, SketchPadProps>(function SketchPad(
  { onInkChange },
  ref
) {
  const masterRef = useRef<HTMLCanvasElement | null>(null);
  const viewRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const [ink, setInk] = useState(INKS[0].value);
  const [brush, setBrush] = useState(6);
  const [hasInk, setHasInk] = useState(false);
  const [expanded, setExpanded] = useState(false);

  const getMaster = useCallback(() => {
    if (!masterRef.current) {
      const canvas = document.createElement('canvas');
      canvas.width = CANVAS_W;
      canvas.height = CANVAS_H;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#FFFFFF';
        ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
      }
      masterRef.current = canvas;
    }
    return masterRef.current;
  }, []);

  /** Copy the master drawing into whichever canvas is on screen. */
  const blit = useCallback(() => {
    const master = getMaster();
    const view = viewRef.current;
    const ctx = view?.getContext('2d');
    if (!view || !ctx) return;
    ctx.clearRect(0, 0, view.width, view.height);
    ctx.drawImage(master, 0, 0);
  }, [getMaster]);

  // A remount (inline <-> expanded) needs a repaint from the master.
  useEffect(() => {
    blit();
  }, [blit, expanded]);

  const resetCanvas = useCallback(() => {
    const master = getMaster();
    const ctx = master.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
    lastPointRef.current = null;
    setHasInk(false);
    blit();
  }, [getMaster, blit]);

  // Lock page scroll and close on Escape while expanded.
  useEffect(() => {
    if (!expanded) return;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setExpanded(false);
    };
    window.addEventListener('keydown', handleKey);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener('keydown', handleKey);
    };
  }, [expanded]);

  function pointFromEvent(event: React.PointerEvent<HTMLCanvasElement>) {
    const view = viewRef.current;
    if (!view) return { x: 0, y: 0, scale: 1 };
    const rect = view.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * CANVAS_W,
      y: ((event.clientY - rect.top) / rect.height) * CANVAS_H,
      // Keep the on-screen stroke width constant at every canvas size.
      scale: CANVAS_W / Math.max(1, rect.width),
    };
  }

  function handlePointerDown(event: React.PointerEvent<HTMLCanvasElement>) {
    const ctx = getMaster().getContext('2d');
    if (!ctx) return;
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic or already-released pointers cannot be captured.
    }
    const point = pointFromEvent(event);
    drawingRef.current = true;
    lastPointRef.current = point;
    ctx.fillStyle = ink;
    ctx.beginPath();
    ctx.arc(point.x, point.y, (brush * point.scale) / 2, 0, Math.PI * 2);
    ctx.fill();
    setHasInk(true);
    blit();
  }

  function handlePointerMove(event: React.PointerEvent<HTMLCanvasElement>) {
    if (!drawingRef.current) return;
    const ctx = getMaster().getContext('2d');
    const previous = lastPointRef.current;
    if (!ctx || !previous) return;
    const point = pointFromEvent(event);
    ctx.strokeStyle = ink;
    ctx.lineWidth = brush * point.scale;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(previous.x, previous.y);
    ctx.lineTo(point.x, point.y);
    ctx.stroke();
    lastPointRef.current = point;
    blit();
  }

  function handlePointerUp() {
    drawingRef.current = false;
    lastPointRef.current = null;
  }

  useEffect(() => {
    onInkChange?.(hasInk);
  }, [hasInk, onInkChange]);

  useImperativeHandle(
    ref,
    () => ({
      getSketchFile: async () => {
        if (!hasInk) return null;
        const master = getMaster();
        const blob = await new Promise<Blob | null>((resolve) => master.toBlob(resolve, 'image/png'));
        if (!blob) return null;
        return new File([blob], `sketch-${Date.now().toString(36)}.png`, { type: 'image/png' });
      },
      resetSketch: resetCanvas,
    }),
    [hasInk, getMaster, resetCanvas]
  );

  const setView = useCallback(
    (node: HTMLCanvasElement | null) => {
      viewRef.current = node;
      if (node) blit();
    },
    [blit]
  );

  const inkSwatches = (
    <div className="flex items-center gap-1.5" role="group" aria-label="Ink colour">
      {INKS.map((entry) => {
        const active = ink === entry.value;
        return (
          <button
            key={entry.value}
            type="button"
            onClick={() => setInk(entry.value)}
            aria-label={`${entry.name} ink`}
            aria-pressed={active}
            title={entry.name}
            className={`h-6 w-6 rounded-full border transition-transform hover:scale-110 ${
              active
                ? 'border-[#0A0A0C] ring-2 ring-[#F2B705] ring-offset-1 ring-offset-white dark:border-white dark:ring-offset-[#131317]'
                : 'border-black/10 dark:border-white/20'
            }`}
            style={{ backgroundColor: entry.value }}
          />
        );
      })}
      <span className="micro-label ml-1">{hasInk ? 'Ink on' : 'Blank'}</span>
    </div>
  );

  const brushControls = (
    <div className="flex items-center gap-2">
      <label htmlFor={`sketch-brush-${expanded ? 'full' : 'inline'}`} className="sr-only">
        Brush size
      </label>
      <input
        id={`sketch-brush-${expanded ? 'full' : 'inline'}`}
        type="range"
        min="2"
        max="18"
        step="1"
        value={brush}
        onChange={(event) => setBrush(Number(event.target.value))}
        className="w-20 accent-[#D99B00] dark:accent-[#F2B705]"
        aria-label="Brush size"
      />
      <button
        type="button"
        onClick={resetCanvas}
        className="inline-flex items-center gap-1 rounded-lg border border-[#E0E0E7] bg-white px-2 py-1 text-[11px] font-medium text-[#4B4B57] transition-colors hover:border-[#D99B00] hover:text-[#111114] dark:border-[#24242C] dark:bg-[#0A0A0C] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F4F4F6]"
      >
        <Trash2 className="h-3 w-3" aria-hidden="true" />
        Clear
      </button>
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        aria-label={expanded ? 'Close expanded sketch pad' : 'Expand sketch pad'}
        title={expanded ? 'Close (Esc)' : 'Expand sketch pad'}
        className="inline-flex items-center gap-1 rounded-lg border border-[#E0E0E7] bg-white px-2 py-1 text-[11px] font-medium text-[#4B4B57] transition-colors hover:border-[#D99B00] hover:text-[#111114] dark:border-[#24242C] dark:bg-[#0A0A0C] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F4F4F6]"
      >
        {expanded ? <Minimize2 className="h-3 w-3" aria-hidden="true" /> : <Maximize2 className="h-3 w-3" aria-hidden="true" />}
        {expanded ? 'Close' : 'Expand'}
      </button>
    </div>
  );

  const canvasClassName = expanded
    ? 'block h-auto max-h-full w-auto max-w-full touch-none rounded-lg border border-[#DCDCE4] bg-white shadow-lg [cursor:crosshair] dark:border-[#2A2A33]'
    : 'aspect-[4/3] w-full touch-none rounded-lg border border-[#DCDCE4] bg-white shadow-inner [cursor:crosshair] dark:border-[#2A2A33]';

  const canvasProps = {
    width: CANVAS_W,
    height: CANVAS_H,
    'aria-label': 'Sketch drawing area',
    role: 'img',
    onPointerDown: handlePointerDown,
    onPointerMove: handlePointerMove,
    onPointerUp: handlePointerUp,
    onPointerCancel: handlePointerUp,
    onPointerLeave: handlePointerUp,
  } as const;

  if (!expanded) {
    return (
      <div className="space-y-3">
        <canvas ref={setView} {...canvasProps} className={canvasClassName} />
        <div className="flex flex-wrap items-center justify-between gap-2">
          {inkSwatches}
          {brushControls}
        </div>
        <p className="text-[11px] leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
          {hasInk
            ? 'Press Retrieve Assets to search with this sketch.'
            : 'Draw something, or use the text box and press Retrieve Assets without a sketch.'}
        </p>
      </div>
    );
  }

  return createPortal(
    <div
      className="animate-fade-in fixed inset-0 z-50 flex flex-col bg-[#0A0A0C]/70 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label="Expanded sketch pad"
    >
      <div className="mx-auto flex h-full min-h-0 w-full max-w-6xl flex-col gap-3 rounded-2xl border border-[#E4E4EA] bg-white p-4 shadow-2xl dark:border-[#24242C] dark:bg-[#131317]">
        <div className="flex shrink-0 items-center justify-between gap-3">
          <div>
            <p className="micro-label">Sketch Query</p>
            <p className="mt-0.5 text-xs text-[#686875] dark:text-[#9CA3AF]">
              Big canvas · press Esc to close. Your drawing is kept.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setExpanded(false)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E0E0E7] bg-white px-3 py-1.5 text-xs font-medium text-[#4B4B57] transition-colors hover:border-[#D99B00] hover:text-[#111114] dark:border-[#24242C] dark:bg-[#0A0A0C] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F4F4F6]"
          >
            <Minimize2 className="h-3.5 w-3.5" aria-hidden="true" />
            Close
          </button>
        </div>

        <div className="flex min-h-0 flex-1 items-center justify-center">
          <canvas ref={setView} {...canvasProps} className={canvasClassName} />
        </div>

        <div className="shrink-0 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            {inkSwatches}
            {brushControls}
          </div>
          <p className="text-[11px] leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
            Close this view, then press Retrieve Assets to search with the sketch.
          </p>
        </div>
      </div>
    </div>,
    document.body
  );
});
