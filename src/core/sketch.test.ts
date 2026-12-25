import test from 'node:test';
import assert from 'node:assert/strict';
import { addStroke, BLANK_STEP, clear, currentStep, ERASER, hasInk, nameSketch, startFromShape, textForSketch, undo, type SketchState } from './sketch';
import { SKETCH_SHAPES } from '../data/sketchShapes';

const INK = '#1F1F24';
const open = (text = ''): SketchState => ({ steps: [BLANK_STEP], text });
const type = (state: SketchState, text: string): SketchState => ({ ...state, text });
const draw = (state: SketchState, ink = INK) => addStroke(state, { kind: 'stroke', points: [{ x: 1, y: 1 }], ink, width: 6 });
function place(state: SketchState, word: string) {
  const shape = SKETCH_SHAPES.find((item) => item.word === word);
  assert.ok(shape);
  return startFromShape(state, shape, INK);
}
const onCanvas = (state: SketchState) =>
  currentStep(state).marks.map((mark) => (mark.kind === 'shape' ? mark.shape.word : 'stroke'));

test('a shape fills in its word, and undo takes both back', () => {
  const dog = place(open(), 'dog');
  assert.deepEqual([onCanvas(dog), dog.text], [['dog'], 'dog']);
  const longHair = type(dog, 'dog with long hair');
  const dress = place(longHair, 'dress');
  assert.deepEqual([onCanvas(dress), dress.text], [['dress'], 'dress with long hair']);
  assert.deepEqual(undo(dress), longHair);
});

test('naming a drawing swaps the word and keeps the strokes', () => {
  const horse = nameSketch(draw(open()), 'horse');
  assert.deepEqual([onCanvas(horse), horse.text], [['stroke'], 'horse']);
  const cow = nameSketch(type(horse, 'horse at night'), 'cow');
  assert.deepEqual([onCanvas(cow), cow.text], [['stroke'], 'cow at night']);
  assert.equal(undo(cow).text, 'horse at night');
  assert.equal(nameSketch(cow, 'cow'), cow);
  // The word survives the next stroke.
  assert.equal(nameSketch(draw(cow), 'dog').text, 'dog at night');
});

test('typed text is kept', () => {
  assert.equal(place(open('at night'), 'dog').text, 'dog, at night');
  assert.equal(undo(place(open('at night'), 'dog')).text, 'at night');
  assert.equal(nameSketch(draw(open('at night')), 'dog').text, 'dog, at night');
  // The word is already there, so undo and Clear must not take it away.
  const typed = place(open('Dress in summer'), 'dress');
  assert.equal(typed.text, 'Dress in summer');
  assert.equal(undo(typed).text, 'Dress in summer');
  assert.equal(clear(typed).text, 'Dress in summer');
  assert.equal(undo(type(place(open(), 'dog'), 'blue car')).text, 'blue car');
  assert.equal(nameSketch(type(place(open(), 'dog'), 'dogs'), 'sofa').text, 'sofa, dogs');
});

test('clear removes the word from the app and can be undone', () => {
  const state = draw(place(open(), 'vase'));
  const cleared = clear(state);
  assert.deepEqual([onCanvas(cleared), cleared.text, hasInk(currentStep(cleared))], [[], '', false]);
  assert.deepEqual(undo(cleared), state);
  const own = type(state, 'vase in blue');
  assert.equal(clear(own).text, 'in blue');
  assert.deepEqual(undo(clear(own)), own);
  assert.equal(undo(type(clear(own), 'a red cup')).text, 'a red cup');
});

test('undo stops at the start, and eraser marks are not ink', () => {
  assert.deepEqual(undo(open('x')), open('x'));
  assert.equal(hasInk(currentStep(draw(open(), ERASER))), false);
});

test('textForSketch asks for photos unless the text already names a kind of picture', () => {
  assert.equal(textForSketch(' red dress '), 'a photo of red dress');
  assert.equal(textForSketch('Photo of a dog'), 'Photo of a dog');
  assert.equal(textForSketch('line drawings of a dog'), 'line drawings of a dog');
  assert.equal(textForSketch('  '), '');
});
