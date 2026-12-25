/** Marks a reference photo that the person drew. The server tells the model about it. */
export const SKETCH_COLLECTION = 'Sketch';

export const ERASER = '#FFFFFF';

/** A ready-made outline. The path is drawn in a 100 by 100 box. */
export interface SketchShape {
  word: string;
  path: string;
}

export type SketchMark =
  | { kind: 'shape'; shape: SketchShape; ink: string }
  | { kind: 'stroke'; points: Array<{ x: number; y: number }>; ink: string; width: number };

export interface SketchStep {
  marks: SketchMark[];
  /** The words that a shape or a guess put at the start of the text. The rest is the person's own. */
  word: string;
  /** What this step did to the text, so that undo can take it back. */
  textChange?: { before: string; after: string };
}

export interface SketchState {
  /** Every step so far; the last one is on the canvas. */
  steps: SketchStep[];
  text: string;
}

export const BLANK_STEP: SketchStep = { marks: [], word: '' };

export function currentStep(state: SketchState): SketchStep {
  return state.steps[state.steps.length - 1] ?? BLANK_STEP;
}

export function hasInk(step: SketchStep): boolean {
  return step.marks.some((mark) => mark.ink !== ERASER);
}

/** What follows the app's words, or null when the person has changed them. */
function textAfterWord(text: string, word: string): string | null {
  if (!word || !text.toLowerCase().startsWith(word)) return null;
  const rest = text.slice(word.length);
  return /^[a-z]/i.test(rest) ? null : rest;
}

function withoutWord(rest: string): string {
  return rest.replace(/^[\s,]+/, '');
}

export function addStroke(state: SketchState, mark: Extract<SketchMark, { kind: 'stroke' }>): SketchState {
  const { marks, word } = currentStep(state);
  return { ...state, steps: [...state.steps, { marks: [...marks, mark], word }] };
}

/** Add a step that says what the drawing is. This replaces an earlier word from the app and keeps the person's text. */
function withWord(state: SketchState, marks: SketchMark[], word: string): SketchState {
  const rest = textAfterWord(state.text, currentStep(state).word);
  const own = rest ?? state.text;
  const isTyped = own.toLowerCase().includes(word);

  let text: string;
  if (isTyped) text = rest === null ? own : withoutWord(own);
  else if (rest !== null) text = word + rest;
  else text = own.trim() ? `${word}, ${own}` : word;
  const step: SketchStep = { marks, word: isTyped ? '' : word, textChange: { before: state.text, after: text } };
  return { steps: [...state.steps, step], text };
}

/** Start the drawing from a shape and put its word in the text. */
export function startFromShape(state: SketchState, shape: SketchShape, ink: string): SketchState {
  return withWord(state, [{ kind: 'shape', shape, ink }], shape.word);
}

/** Say what the drawing shows, for example after a wrong guess. */
export function nameSketch(state: SketchState, word: string): SketchState {
  return state.text.toLowerCase().includes(word) ? state : withWord(state, currentStep(state).marks, word);
}

/** Change only the words that came from the app, never what the person typed. */
function swapWord(text: string, from: string, to: string): string {
  const rest = from === to ? null : textAfterWord(text, from);
  if (rest === null) return text;
  return to ? to + rest : withoutWord(rest);
}

export function undo(state: SketchState): SketchState {
  if (state.steps.length < 2) return state;
  const steps = state.steps.slice(0, -1);
  const { word, textChange } = currentStep(state);
  const isUntouched = textChange?.after === state.text;
  return { steps, text: isUntouched ? textChange.before : swapWord(state.text, word, steps[steps.length - 1].word) };
}

export function clear(state: SketchState): SketchState {
  const text = swapWord(state.text, currentStep(state).word, '');
  return { steps: [...state.steps, { ...BLANK_STEP, textChange: { before: state.text, after: text } }], text };
}

/**
 * The text to search with a drawing. A bare word such as "dog" still ranks line drawings first;
 * "a photo of dog" finds photos. Text that already names a kind of picture stays as it is.
 */
export function textForSketch(text: string): string {
  const words = text.trim();
  const namesPicture = /\b(photo|picture|image|drawing|sketch|illustration|painting|cartoon)/i.test(words);
  return !words || namesPicture ? words : `a photo of ${words}`;
}
