import test from 'node:test';
import assert from 'node:assert/strict';
import { addReference, canBeReference, modeForQuery, reachableTargets, replaceReference } from './references';
import { isShareable, makeSpaceAsset, parseUrl, queryKey, searchUrl, viewUrl } from './searchUrl';
import { CURATED_GALLERY, PRESET_QUERIES } from '../data/gallery';
import type { GalleryAsset } from './types';

const SIG = '7c8b186744f2a9b8d48a2ab5b6dd882b';

function photo(id: string): GalleryAsset {
  return { ...CURATED_GALLERY[0], id, imageUrl: `data:image/png;base64,${id}` };
}

const ids = (assets: GalleryAsset[]) => assets.map((asset) => asset.id);

test('addReference fills two places, ignores duplicates and then replaces the second', () => {
  const [a, b, c] = ['a', 'b', 'c'].map(photo);
  assert.deepEqual(ids(addReference([], a)), ['a']);
  assert.deepEqual(ids(addReference([a], b)), ['a', 'b']);
  assert.deepEqual(ids(addReference([a, b], a)), ['a', 'b']);
  assert.deepEqual(ids(addReference([a, b], c)), ['a', 'c']);
  assert.deepEqual(ids(replaceReference([a, b], 'a', c)), ['c', 'b']);
});

test('modeForQuery follows from the input', () => {
  assert.equal(modeForQuery(1, 'at night'), 'composed');
  assert.equal(modeForQuery(2, '  '), 'image');
  assert.equal(modeForQuery(0, 'at night'), 'text');
  assert.equal(modeForQuery(0, '  '), null);
});

test('canBeReference rejects generated plates and accepts every preset reference', () => {
  const plate = CURATED_GALLERY.find((asset) => asset.kind === 'plate');
  assert.ok(plate);
  assert.equal(canBeReference(plate), false);

  const byId = new Map(CURATED_GALLERY.map((asset) => [asset.id, asset]));
  for (const id of PRESET_QUERIES.flatMap((preset) => preset.referenceIds)) {
    const asset = byId.get(id);
    assert.ok(asset && canBeReference(asset), `${id} must have a photo`);
  }
});

test('reachableTargets drops ground truth outside the searched index', () => {
  assert.deepEqual(reachableTargets(['a', 'b', 'a'], null), ['a', 'b']);
  assert.deepEqual(reachableTargets(['a', 'b'], new Set(['b'])), ['b']);
  assert.deepEqual(reachableTargets(['a'], new Set(['b'])), []);
});

test('a search survives the round trip through the URL', () => {
  const query = { references: [CURATED_GALLERY[0], makeSpaceAsset(SIG)], instruction: ' blue & "wet" 100% ' };
  const restored = parseUrl(searchUrl(query).slice(1));
  assert.equal(restored.view, 'search');
  assert.equal(restored.usedOwnPhoto, false);
  assert.equal(queryKey(restored), queryKey(query));
  assert.match(restored.references[1].imageUrl ?? '', new RegExp(`${SIG}\\.jpg$`));
});

test('own photos are flagged in the URL and never written to it', () => {
  const url = searchUrl({ references: [photo('custom-1')], instruction: 'at night' });
  assert.equal(isShareable(photo('custom-1')), false);
  assert.ok(!url.includes('data:') && !url.includes('custom-1'));
  assert.deepEqual(parseUrl(url.slice(1)), { view: 'search', instruction: 'at night', references: [], usedOwnPhoto: true });
});

test('parseUrl ignores unknown views and photo ids', () => {
  const state = parseUrl('?view=nope&photo=https://evil.example/x.jpg&photo=plate-01&photo=plate-01');
  assert.equal(state.view, 'search');
  assert.deepEqual(ids(state.references), ['plate-01']);
  assert.equal(parseUrl(viewUrl('browse').slice(1)).view, 'browse');
});
