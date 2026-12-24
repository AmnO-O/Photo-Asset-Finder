import test from 'node:test';
import assert from 'node:assert/strict';
import { addShape, addStroke, BLANK_STEP, clear, currentStep, ERASER, hasInk, textForSketch, undo, type SketchState } from './sketch';
import { SKETCH_SHAPES } from '../data/sketchShapes';

const INK = '#1F1F24';
const open = (text = ''): SketchState => ({ steps: [BLANK_STEP], text });
const type = (state: SketchState, text: string): SketchState => ({ ...state, text });
const draw = (state: SketchState, ink = INK) => addStroke(state, { kind: 'stroke', points: [{ x: 1, y: 1 }], ink, width: 6 });
function place(state: SketchState, word: string, ink = INK) {
  const shape = SKETCH_SHAPES.find((item) => item.word === word);
  assert.ok(shape);
  return addShape(state, shape, ink);
}
const onCanvas = (state: SketchState) =>
  currentStep(state).marks.map((mark) => (mark.kind === 'shape' ? mark.shape.word : 'stroke'));

test('a shape fills in its word, and another shape swaps both', () => {
  const dog = place(open(), 'dog');
  assert.deepEqual([onCanvas(dog), dog.text], [['dog'], 'dog']);
  const dress = place(type(dog, 'dog with long hair'), 'dress');
  assert.deepEqual([onCanvas(dress), dress.text], [['dress'], 'dress with long hair']);
  assert.deepEqual(undo(dress), type(dog, 'dog with long hair'));
});

test('a shape that was drawn on stays, and both words are used', () => {
  const both = place(draw(place(open(), 'house')), 'dog');
  assert.deepEqual([onCanvas(both), both.text], [['house', 'stroke', 'dog'], 'house and dog']);
  assert.equal(undo(both).text, 'house');
});

test('typed text is kept', () => {
  assert.equal(place(open('at night'), 'dog').text, 'dog, at night');
  assert.equal(undo(place(open('at night'), 'dog')).text, 'at night');
  // The word is already there, so undo and Clear must not take it away.
  const typed = place(open('Dress in summer'), 'dress');
  assert.equal(typed.text, 'Dress in summer');
  assert.equal(undo(typed).text, 'Dress in summer');
  assert.equal(clear(typed).text, 'Dress in summer');
  assert.equal(undo(type(place(place(open(), 'dog'), 'dress'), 'blue car')).text, 'blue car');
  assert.equal(place(type(place(open(), 'dog'), 'dogs'), 'sofa').text, 'sofa, dogs');
});

test('clear removes the shape word and can be undone', () => {
  const state = draw(place(open(), 'vase'));
  const cleared = clear(state);
  assert.deepEqual([onCanvas(cleared), cleared.text, hasInk(currentStep(cleared))], [[], '', false]);
  assert.deepEqual(undo(cleared), state);
  const own = type(state, 'vase in blue');
  assert.equal(clear(own).text, 'in blue');
  assert.deepEqual(undo(clear(own)), own);
  assert.equal(undo(type(clear(own), 'a red cup')).text, 'a red cup');
  assert.equal(place(cleared, 'sofa').text, 'sofa');
});

test('undo stops at the start, eraser marks are not ink, and a repeated click adds no step', () => {
  assert.deepEqual(undo(open('x')), open('x'));
  assert.equal(hasInk(currentStep(draw(open(), ERASER))), false);
  const dog = place(open(), 'dog');
  assert.equal(place(dog, 'dog'), dog);
  assert.equal(place(dog, 'dog', '#3B6EA5').steps.length, 3);
});

test('textForSketch asks for photos unless the text already names a kind of picture', () => {
  assert.equal(textForSketch(' red dress '), 'a photo of red dress');
  assert.equal(textForSketch('Photo of a dog'), 'Photo of a dog');
  assert.equal(textForSketch('line drawings of a dog'), 'line drawings of a dog');
  assert.equal(textForSketch('  '), '');
});
