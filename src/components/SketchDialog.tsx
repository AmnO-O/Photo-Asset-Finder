import { useEffect, useRef, useState } from 'react';
import { Trash2, X } from 'lucide-react';
import { Modal } from './Modal';

const CANVAS_W = 1200;
const CANVAS_H = 900;

const INKS: Array<{ name: string; value: string }> = [
  { name: 'Charcoal', value: '#1F1F24' },
  { name: 'Amber', value: '#D99B00' },
  { name: 'Blue', value: '#3B6EA5' },
  { name: 'Green', value: '#4E7A3A' },
  { name: 'Eraser', value: '#FFFFFF' },
];

interface SketchDialogProps {
  /** Image of an earlier sketch to continue. */
  initialImage?: string;
  onUse: (file: File) => void;
  onClose: () => void;
}

/** Rough drawing input. The drawing becomes a PNG and is searched like any other photo. */
export function SketchDialog({ initialImage, onUse, onClose }: SketchDialogProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const lastPoint = useRef<{ x: number; y: number } | null>(null);
  const [ink, setInk] = useState(INKS[0].value);
  const [brush, setBrush] = useState(6);
  const [hasInk, setHasInk] = useState(false);

  function clearCanvas() {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
    setHasInk(false);
  }

  useEffect(() => {
    clearCanvas();
    if (!initialImage) return;
    let cancelled = false;
    const image = new Image();
    image.onload = () => {
      if (cancelled) return;
      canvasRef.current?.getContext('2d')?.drawImage(image, 0, 0, CANVAS_W, CANVAS_H);
      setHasInk(true);
    };
    image.src = initialImage;
    return () => {
      cancelled = true;
    };
  }, [initialImage]);

  function drawTo(event: React.PointerEvent<HTMLCanvasElement>, isStart: boolean) {
    const ctx = event.currentTarget.getContext('2d');
    if (!ctx || (!isStart && !lastPoint.current)) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const scale = CANVAS_W / Math.max(1, rect.width);
    const point = { x: (event.clientX - rect.left) * scale, y: (event.clientY - rect.top) * scale };
    const from = isStart ? point : (lastPoint.current ?? point);
    ctx.strokeStyle = ink;
    ctx.lineWidth = brush * scale;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(point.x, point.y);
    ctx.stroke();
    lastPoint.current = point;
    if (isStart && ink !== '#FFFFFF') setHasInk(true);
  }

  function handlePointerDown(event: React.PointerEvent<HTMLCanvasElement>) {
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic or already released pointers cannot be captured.
    }
    drawTo(event, true);
  }

  function stopDrawing() {
    lastPoint.current = null;
  }

  function handleUse() {
    canvasRef.current?.toBlob((blob) => {
      if (blob) onUse(new File([blob], 'your-sketch.png', { type: 'image/png' }));
    }, 'image/png');
  }

  return (
    <Modal label="Draw a sketch" onClose={onClose} className="max-w-4xl!">
      <div className="flex max-h-[calc(100dvh-1.5rem)] flex-col gap-4 overflow-y-auto p-4 md:p-5">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="text-xl font-semibold tracking-tight">Draw a sketch</h2>
            <p className="mt-0.5 text-sm text-muted">Draw a rough shape or layout. Colour helps the search too.</p>
          </div>
          <button type="button" onClick={onClose} aria-label="Close" className="btn w-10 shrink-0 px-0!">
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <canvas
          ref={canvasRef}
          width={CANVAS_W}
          height={CANVAS_H}
          role="img"
          aria-label="Drawing area"
          onPointerDown={handlePointerDown}
          onPointerMove={(event) => drawTo(event, false)}
          onPointerUp={stopDrawing}
          onPointerCancel={stopDrawing}
          className="mx-auto aspect-[4/3] w-full max-w-[calc(58dvh*4/3)] cursor-crosshair touch-none rounded-lg border border-line bg-white"
        />

        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-2" role="group" aria-label="Colour">
              {INKS.map((entry) => (
                <button
                  key={entry.name}
                  type="button"
                  onClick={() => setInk(entry.value)}
                  aria-label={entry.name}
                  aria-pressed={ink === entry.value}
                  title={entry.name}
                  className={`h-8 w-8 rounded-full border border-line focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
                    ink === entry.value ? 'ring-2 ring-accent ring-offset-2 ring-offset-surface' : ''
                  }`}
                  style={{ backgroundColor: entry.value }}
                />
              ))}
            </div>
            <label className="flex items-center gap-2 text-sm text-muted">
              Brush
              <input
                type="range"
                min="2"
                max="24"
                value={brush}
                onChange={(event) => setBrush(Number(event.target.value))}
                className="w-24 accent-accent"
              />
            </label>
          </div>
          <div className="flex gap-2">
            <button type="button" onClick={clearCanvas} disabled={!hasInk} className="btn">
              <Trash2 className="h-4 w-4" aria-hidden="true" />
              Clear
            </button>
            <button type="button" onClick={handleUse} disabled={!hasInk} className="btn btn-primary">
              Use this sketch
            </button>
          </div>
        </div>
      </div>
    </Modal>
  );
}
