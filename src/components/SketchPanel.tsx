import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { Eraser, Trash2, Undo2 } from 'lucide-react';
import {
  addStroke,
  BLANK_STEP,
  clear,
  currentStep,
  ERASER,
  hasInk,
  nameSketch,
  startFromShape,
  undo,
  type SketchMark,
  type SketchShape,
  type SketchState,
  type SketchStep,
} from '../core/sketch';
import type { GalleryAsset } from '../core/types';
import { SKETCH_SHAPES } from '../data/sketchShapes';
import { AssetVisual } from './AssetVisual';

const CANVAS_W = 1200;
const CANVAS_H = 900;
const SHAPE_SIZE = 720;
const SHAPE_LINE = 10;

/** Wait until the hand rests, so that one search covers several quick strokes. */
const DRAW_PAUSE_MS = 250;
const TYPE_PAUSE_MS = 600;

const INKS: Array<{ name: string; value: string }> = [
  { name: 'Charcoal', value: '#1F1F24' },
  { name: 'Red', value: '#C2342B' },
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

export interface SketchPanelProps {
  /** An earlier sketch to continue. */
  initialStep?: SketchStep;
  /** The search text. The drawing and these words are searched together. */
  initialText: string;
  /** Another photo in the same search. */
  otherPhoto?: GalleryAsset;
  /** What the model thinks the drawing shows, best guess first. */
  guesses: string[];
  /** The drawing or the words changed. The file is null when the canvas is blank. */
  onChange: (file: File | null, step: SketchStep, text: string) => void;
  onDone: (file: File | null, step: SketchStep, text: string) => void;
}

/** The canvas as a PNG file, or null when nothing is drawn. */
function toFile(canvas: HTMLCanvasElement | null, step: SketchStep): File | null {
  if (!canvas || !hasInk(step)) return null;
  // Not toBlob: Chrome can hold that back for a second until the page is idle.
  const base64 = canvas.toDataURL('image/png').split(',')[1];
  const bytes = Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
  return new File([bytes], 'your-sketch.png', { type: 'image/png' });
}

/** Rough drawing input beside the results. The drawing becomes a PNG and is searched after every stroke. */
export function SketchPanel({ initialStep = BLANK_STEP, initialText, otherPhoto, guesses, onChange, onDone }: SketchPanelProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const drawing = useRef<{ pointerId: number; stroke: Stroke } | null>(null);
  const [ink, setInk] = useState(INKS[0].value);
  const [brush, setBrush] = useState(6);
  const [sketch, setSketch] = useState<SketchState>({ steps: [initialStep], text: initialText });
  const { text } = sketch;
  const step = currentStep(sketch);
  const isBlank = !hasInk(step);

  const report = useRef(onChange);
  const reported = useRef({ marks: initialStep.marks, step: initialStep, text: initialText });
  useEffect(() => {
    report.current = onChange;
  });

  useEffect(() => {
    window.scrollTo({ top: 0 });
    headingRef.current?.focus({ preventScroll: true });
  }, []);

  useEffect(() => {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
    for (const mark of step.marks) drawMark(ctx, mark);
  }, [step.marks]);

  useEffect(() => {
    if (reported.current.marks === step.marks && reported.current.text === text) return;
    const isTyping = reported.current.step === step;
    const timer = window.setTimeout(
      () => {
        reported.current = { marks: step.marks, step, text };
        report.current(toFile(canvasRef.current, step), step, text);
      },
      isTyping ? TYPE_PAUSE_MS : DRAW_PAUSE_MS
    );
    return () => window.clearTimeout(timer);
  }, [step, text]);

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
    setSketch((prev) => startFromShape(prev, shape, ink === ERASER ? INKS[0].value : ink));
  }

  return (
    <form
      aria-label="Draw a sketch"
      className="surface-card flex flex-col gap-3 p-4"
      onSubmit={(event) => {
        event.preventDefault();
        onDone(toFile(canvasRef.current, step), step, text);
      }}
    >
      <div className="flex items-center gap-2">
        <h1 ref={headingRef} tabIndex={-1} className="mr-auto text-lg font-semibold tracking-tight outline-none">
          Draw a sketch
        </h1>
        <button
          type="button"
          onClick={() => setSketch(undo)}
          disabled={sketch.steps.length < 2}
          aria-label="Undo"
          title="Undo (Ctrl+Z)"
          className="btn w-10 px-0!"
        >
          <Undo2 className="h-4 w-4" aria-hidden="true" />
        </button>
        <button
          type="button"
          onClick={() => setSketch(clear)}
          disabled={isBlank}
          aria-label="Clear"
          title="Clear"
          className="btn w-10 px-0!"
        >
          <Trash2 className="h-4 w-4" aria-hidden="true" />
        </button>
        <button type="submit" className="btn btn-primary">
          Done
        </button>
      </div>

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
        className="mx-auto aspect-[4/3] w-full max-w-[max(16rem,calc((100dvh-24rem)*4/3))] cursor-crosshair touch-none rounded-lg border border-line bg-white"
      />

      <div className="flex flex-wrap items-center justify-between gap-3">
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
        <input
          type="range"
          min="2"
          max="24"
          value={brush}
          onChange={(event) => setBrush(Number(event.target.value))}
          aria-label="Brush size"
          title="Brush size"
          className="w-20 accent-accent sm:w-24"
        />
      </div>

      {isBlank ? (
        <div role="group" aria-label="Start from a shape">
          <p className="mb-1.5 text-xs text-muted">Or start from a shape</p>
          <div className="grid grid-cols-8 gap-1.5">
            {SKETCH_SHAPES.map((shape) => (
              <button
                key={shape.word}
                type="button"
                onClick={() => handleShape(shape)}
                aria-label={shape.word}
                title={shape.word}
                className="flex h-10 items-center justify-center rounded-lg border border-line hover:border-accent-ink hover:bg-sunken focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
              >
                <svg
                  viewBox="0 0 100 100"
                  className="h-7 w-7"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d={shape.path} />
                </svg>
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div role="group" aria-label="Looks like" className="min-h-16">
          {guesses.length > 0 && <p className="mb-1.5 text-xs text-muted">Looks like… pick the right word to improve the results</p>}
          <div className="flex flex-wrap gap-1.5">
            {guesses.map((guess) => {
              const isNamed = text.toLowerCase().includes(guess);
              return (
                <button
                  key={guess}
                  type="button"
                  aria-pressed={isNamed}
                  onClick={() => setSketch((prev) => nameSketch(prev, guess))}
                  className={`chip text-xs! ${isNamed ? 'chip-active' : ''}`}
                >
                  {guess}
                </button>
              );
            })}
          </div>
        </div>
      )}

      <div>
        <label htmlFor="sketch-text" className="mb-1.5 block text-sm font-semibold">
          Add words <span className="font-normal text-muted">(optional)</span>
        </label>
        <input
          id="sketch-text"
          type="text"
          maxLength={600}
          autoComplete="off"
          enterKeyHint="done"
          value={text}
          onChange={(event) => setSketch((prev) => ({ ...prev, text: event.target.value }))}
          placeholder="For example: red dress"
          className="field text-base! md:text-sm!"
        />
      </div>

      {otherPhoto && (
        <div className="flex items-center gap-2 text-xs text-muted">
          <AssetVisual asset={otherPhoto} priority className="h-8 w-8 shrink-0 rounded-md" />
          Your other photo is part of this search too.
        </div>
      )}
    </form>
  );
}
