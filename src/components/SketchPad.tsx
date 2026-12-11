import { useCallback, useEffect, useRef, useState } from 'react';
import { Trash2, Sparkles } from 'lucide-react';

interface SketchPadProps {
  onUseSketch: (file: File) => void | Promise<void>;
  isBusy: boolean;
}

const CANVAS_W = 480;
const CANVAS_H = 360;

const INKS: Array<{ name: string; value: string }> = [
  { name: 'Charcoal', value: '#1F1F24' },
  { name: 'Amber', value: '#D99B00' },
  { name: 'Slate', value: '#3B6EA5' },
  { name: 'Moss', value: '#4E7A3A' },
];

/**
 * Rough sketch input. The drawing becomes a PNG, which travels the normal
 * reference-image path, so the retrieval core sees a real image embedding.
 */
export function SketchPad({ onUseSketch, isBusy }: SketchPadProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const drawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const [ink, setInk] = useState(INKS[0].value);
  const [brush, setBrush] = useState(6);
  const [hasInk, setHasInk] = useState(false);

  const resetCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
    setHasInk(false);
    lastPointRef.current = null;
  }, []);

  useEffect(() => {
    resetCanvas();
  }, [resetCanvas]);

  function pointFromEvent(event: React.PointerEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * CANVAS_W,
      y: ((event.clientY - rect.top) / rect.height) * CANVAS_H,
    };
  }

  function handlePointerDown(event: React.PointerEvent<HTMLCanvasElement>) {
    const ctx = canvasRef.current?.getContext('2d');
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
    ctx.arc(point.x, point.y, brush / 2, 0, Math.PI * 2);
    ctx.fill();
    setHasInk(true);
  }

  function handlePointerMove(event: React.PointerEvent<HTMLCanvasElement>) {
    if (!drawingRef.current) return;
    const ctx = canvasRef.current?.getContext('2d');
    const previous = lastPointRef.current;
    if (!ctx || !previous) return;
    const point = pointFromEvent(event);
    ctx.strokeStyle = ink;
    ctx.lineWidth = brush;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(previous.x, previous.y);
    ctx.lineTo(point.x, point.y);
    ctx.stroke();
    lastPointRef.current = point;
  }

  function handlePointerUp() {
    drawingRef.current = false;
    lastPointRef.current = null;
  }

  async function handleUseSketch() {
    const canvas = canvasRef.current;
    if (!canvas || !hasInk) return;
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (!blob) return;
    const file = new File([blob], `sketch-${Date.now().toString(36)}.png`, { type: 'image/png' });
    await onUseSketch(file);
  }

  return (
    <div className="space-y-3">
      <canvas
        ref={canvasRef}
        width={CANVAS_W}
        height={CANVAS_H}
        aria-label="Sketch drawing area"
        role="img"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onPointerLeave={handlePointerUp}
        className="aspect-[4/3] w-full touch-none rounded-lg border border-[#DCDCE4] bg-white shadow-inner [cursor:crosshair] dark:border-[#2A2A33]"
      />

      <div className="flex flex-wrap items-center justify-between gap-2">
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

        <div className="flex items-center gap-2">
          <label htmlFor="sketch-brush" className="sr-only">
            Brush size
          </label>
          <input
            id="sketch-brush"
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
        </div>
      </div>

      <button
        type="button"
        disabled={!hasInk || isBusy}
        onClick={() => void handleUseSketch()}
        className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#111114] px-3 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-[#26262F] disabled:cursor-not-allowed disabled:opacity-40 dark:bg-[#F4F4F6] dark:text-[#0A0A0C] dark:hover:bg-white"
      >
        <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
        <span>{isBusy ? 'Encoding sketch...' : 'Use sketch as reference'}</span>
      </button>
    </div>
  );
}
