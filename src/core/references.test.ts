import test from 'node:test';
import assert from 'node:assert/strict';
import { assetsForRequest, canBeReference, nextReferenceIds, reachableTargets } from './references';
import { CURATED_GALLERY, PRESET_QUERIES } from '../data/gallery';
import type { GalleryAsset } from './types';

function photo(id: string): GalleryAsset {
  return { ...CURATED_GALLERY[0], id, imageUrl: `data:image/png;base64,${id}` };
}

test('nextReferenceIds fills, replaces, clears and dedupes slots', () => {
  assert.deepEqual(nextReferenceIds([], 0, 'a'), ['a']);
  assert.deepEqual(nextReferenceIds([], 1, 'a'), ['a']);
  assert.deepEqual(nextReferenceIds(['a'], 1, 'b'), ['a', 'b']);
  assert.deepEqual(nextReferenceIds(['a', 'b'], 0, 'c'), ['c', 'b']);
  assert.deepEqual(nextReferenceIds(['a', 'b'], 1, 'a'), ['a']);
  assert.deepEqual(nextReferenceIds(['a', 'b'], 0, null), ['b']);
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

test('assetsForRequest sends only the assets the query uses', () => {
  const uploads = ['a', 'b', 'c'].map(photo);
  assert.deepEqual(assetsForRequest(['b'], uploads).map((asset) => asset.id), ['b']);
  assert.deepEqual(assetsForRequest(['plate-01'], uploads), []);
});

test('reachableTargets drops ground truth outside the searched index', () => {
  assert.deepEqual(reachableTargets(['a', 'b', 'a'], null), ['a', 'b']);
  assert.deepEqual(reachableTargets(['a', 'b'], new Set(['b'])), ['b']);
  assert.deepEqual(reachableTargets(['a'], new Set(['b'])), []);
});
