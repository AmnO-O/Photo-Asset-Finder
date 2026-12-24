import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { Eraser, Trash2, Undo2, X } from 'lucide-react';
import {
  addShape,
  addStroke,
  BLANK_STEP,
  clear,
  currentStep,
  ERASER,
  hasInk,
  undo,
  type SketchMark,
  type SketchShape,
  type SketchState,
  type SketchStep,
} from '../core/sketch';
import { SKETCH_SHAPES } from '../data/sketchShapes';
import { Modal } from './Modal';

const CANVAS_W = 1200;
const CANVAS_H = 900;
const SHAPE_SIZE = 720;
const SHAPE_LINE = 10;

const INKS: Array<{ name: string; value: string }> = [
  { name: 'Charcoal', value: '#1F1F24' },
  { name: 'Amber', value: '#D99B00' },
  { name: 'Blue', value: '#3B6EA5' },
  { name: 'Green', value: '#4E7A3A' },
  { name: 'Eraser', value: ERASER },
];

type Stroke = Extract<SketchMark, { kind: 'stroke' }>;

function drawMark(ctx: CanvasRenderingContext2D, mark: SketchMark) {
  ctx.save();
  ctx.strokeStyle = mark.ink;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  if (mark.kind === 'shape') {
    const scale = SHAPE_SIZE / 100;
    ctx.translate((CANVAS_W - SHAPE_SIZE) / 2, (CANVAS_H - SHAPE_SIZE) / 2);
    ctx.scale(scale, scale);
    ctx.lineWidth = SHAPE_LINE / scale;
    ctx.stroke(new Path2D(mark.shape.path));
  } else {
    ctx.lineWidth = mark.width;
    ctx.beginPath();
    // Browsers skip lines without length, so start a little to the side: a single tap then leaves a dot.
    ctx.moveTo(mark.points[0].x - 0.1, mark.points[0].y);
    for (const point of mark.points) ctx.lineTo(point.x, point.y);
    ctx.stroke();
  }
  ctx.restore();
}

interface SketchDialogProps {
  /** An earlier sketch to continue. */
  initialStep?: SketchStep;
  /** The search text. The drawing and these words are searched together. */
  initialText: string;
  onUse: (file: File, step: SketchStep, text: string) => void;
  onClose: () => void;
}

/** Rough drawing input. The drawing becomes a PNG and is searched like any other photo. */
export function SketchDialog({ initialStep = BLANK_STEP, initialText, onUse, onClose }: SketchDialogProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const drawing = useRef<{ pointerId: number; stroke: Stroke } | null>(null);
  const [ink, setInk] = useState(INKS[0].value);
  const [brush, setBrush] = useState(6);
  const [sketch, setSketch] = useState<SketchState>({ steps: [initialStep], text: initialText });
  const step = currentStep(sketch);
  const canUse = hasInk(step);

  useEffect(() => {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
    for (const mark of step.marks) drawMark(ctx, mark);
  }, [step.marks]);

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key.toLowerCase() !== 'z' || !(event.ctrlKey || event.metaKey) || event.shiftKey) return;
      // The text box has its own undo.
      if (event.target instanceof HTMLInputElement && event.target.type === 'text') return;
      event.preventDefault();
      setSketch(undo);
    }
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  function canvasPoint(event: PointerEvent<HTMLCanvasElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const scale = CANVAS_W / Math.max(1, rect.width);
    return { x: (event.clientX - rect.left) * scale, y: (event.clientY - rect.top) * scale, scale };
  }

  function handlePointerDown(event: PointerEvent<HTMLCanvasElement>) {
    if (drawing.current || event.button !== 0) return;
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic or already released pointers cannot be captured.
    }
    const { x, y, scale } = canvasPoint(event);
    const stroke: Stroke = { kind: 'stroke', points: [{ x, y }], ink, width: brush * scale };
    drawing.current = { pointerId: event.pointerId, stroke };
    const ctx = event.currentTarget.getContext('2d');
    if (ctx) drawMark(ctx, stroke);
  }

  function handlePointerMove(event: PointerEvent<HTMLCanvasElement>) {
    if (drawing.current?.pointerId !== event.pointerId) return;
    const { stroke } = drawing.current;
    const { x, y } = canvasPoint(event);
    stroke.points.push({ x, y });
    const ctx = event.currentTarget.getContext('2d');
    if (ctx) drawMark(ctx, { ...stroke, points: stroke.points.slice(-2) });
  }

  function handlePointerEnd(event: PointerEvent<HTMLCanvasElement>) {
    if (drawing.current?.pointerId !== event.pointerId) return;
    const { stroke } = drawing.current;
    drawing.current = null;
    setSketch((prev) => addStroke(prev, stroke));
  }

  function handleShape(shape: SketchShape) {
    setSketch((prev) => addShape(prev, shape, ink === ERASER ? INKS[0].value : ink));
  }

  function handleUse() {
    canvasRef.current?.toBlob((blob) => {
      if (blob) onUse(new File([blob], 'your-sketch.png', { type: 'image/png' }), step, sketch.text.trim());
    }, 'image/png');
  }

  return (
    <Modal label="Draw a sketch" onClose={onClose} className="max-w-5xl!">
      <form
        className="flex max-h-[calc(100dvh-1.5rem)] flex-col gap-4 overflow-y-auto p-4 md:p-5"
        onSubmit={(event) => {
          event.preventDefault();
          if (canUse) handleUse();
        }}
      >
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="text-xl font-semibold tracking-tight">Draw a sketch</h2>
            <p className="mt-0.5 text-sm text-muted">Draw freely, or start from a shape.</p>
          </div>
          <button type="button" onClick={onClose} aria-label="Close" className="btn w-10 shrink-0 px-0!">
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_16.5rem] md:grid-rows-[auto_1fr] md:gap-x-5">
          <div role="group" aria-labelledby="sketch-shapes" className="md:col-start-2">
            <p id="sketch-shapes" className="mb-1.5 text-sm font-semibold">
              Start from a shape
            </p>
            <div className="grid grid-cols-4 gap-2">
              {SKETCH_SHAPES.map((shape) => (
                <button
                  key={shape.word}
                  type="button"
                  onClick={() => handleShape(shape)}
                  className="flex min-w-0 flex-col items-center gap-0.5 rounded-lg border border-line py-1.5 text-[11px] font-medium capitalize hover:border-accent-ink hover:bg-sunken focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
                >
                  <svg
                    viewBox="0 0 100 100"
                    className="h-8 w-8"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="4"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <path d={shape.path} />
                  </svg>
                  {shape.word}
                </button>
              ))}
            </div>
          </div>

          <div className="flex min-w-0 flex-col gap-3 md:col-start-1 md:row-span-2 md:row-start-1">
            <canvas
              ref={canvasRef}
              width={CANVAS_W}
              height={CANVAS_H}
              role="img"
              aria-label="Drawing area"
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerEnd}
              onPointerCancel={handlePointerEnd}
              className="mx-auto aspect-[4/3] w-full max-w-[max(16rem,calc((100dvh-14rem)*4/3))] cursor-crosshair touch-none rounded-lg border border-line bg-white"
            />
            <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-3">
              <div className="flex items-center gap-2" role="group" aria-label="Colour">
                {INKS.map((entry) => (
                  <button
                    key={entry.name}
                    type="button"
                    onClick={() => setInk(entry.value)}
                    aria-label={entry.name}
                    aria-pressed={ink === entry.value}
                    title={entry.name}
                    className={`flex h-8 w-8 items-center justify-center rounded-full border border-line text-[#1F1F24] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
                      ink === entry.value ? 'ring-2 ring-accent ring-offset-2 ring-offset-surface' : ''
                    }`}
                    style={{ backgroundColor: entry.value }}
                  >
                    {entry.value === ERASER && <Eraser className="h-4 w-4" aria-hidden="true" />}
                  </button>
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
                  className="w-20 accent-accent"
                />
              </label>
              <div className="flex gap-2">
                <button type="button" onClick={() => setSketch(undo)} disabled={sketch.steps.length < 2} className="btn">
                  <Undo2 className="h-4 w-4" aria-hidden="true" />
                  Undo
                </button>
                <button type="button" onClick={() => setSketch(clear)} disabled={!canUse} className="btn">
                  <Trash2 className="h-4 w-4" aria-hidden="true" />
                  Clear
                </button>
              </div>
            </div>
          </div>

          <div className="flex flex-col gap-4 md:col-start-2">
            <div>
              <label htmlFor="sketch-text" className="mb-1.5 block text-sm font-semibold">
                What is it?
              </label>
              <input
                id="sketch-text"
                type="text"
                maxLength={600}
                autoComplete="off"
                enterKeyHint="done"
                value={sketch.text}
                onChange={(event) => setSketch((prev) => ({ ...prev, text: event.target.value }))}
                placeholder="For example: red dress"
                aria-describedby="sketch-text-hint"
                className="field text-base! md:text-sm!"
              />
              <p id="sketch-text-hint" className="mt-1.5 text-xs text-muted">
                A drawing alone mostly finds other drawings. These words help it find real photos.
              </p>
            </div>
            <button type="submit" disabled={!canUse} className="btn btn-primary">
              Use this sketch
            </button>
          </div>
        </div>
      </form>
    </Modal>
  );
}
