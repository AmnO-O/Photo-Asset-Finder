import test from 'node:test';
import assert from 'node:assert/strict';
import {
  dotProduct,
  encodeQuery,
  l2Normalize,
  multiImageFusion,
  projectPooler,
  runRetrievalPipeline,
} from './retrieval';
import { evaluatePredictions, metricsAtK, runBenchmarkSuite } from './evaluate';
import { BENCHMARK_QUERIES, CURATED_GALLERY } from '../data/gallery';

test('l2Normalize produces unit norm vectors', () => {
  const norm = l2Normalize([3, 4, 0]);
  assert.ok(Math.abs(norm[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(norm[1] - 0.8) < 1e-6);
  assert.ok(Math.abs(dotProduct(norm, norm) - 1.0) < 1e-6);
});

test('multiImageFusion supports mean and attention weighting across 1-2 images', () => {
  const img1 = l2Normalize([1, 0, 0, 0]);
  const img2 = l2Normalize([0, 1, 0, 0]);
  const txt = l2Normalize([0.9, 0.1, 0, 0]);

  const meanRes = multiImageFusion([img1, img2], txt, 'mean');
  assert.equal(meanRes.weights.length, 2);
  assert.ok(Math.abs(meanRes.weights[0] - 0.5) < 1e-6);
  assert.ok(Math.abs(meanRes.fused[0] - 0.5) < 1e-6);

  const attnRes = multiImageFusion([img1, img2], txt, 'attention');
  assert.equal(attnRes.weights.length, 2);
  assert.ok(Math.abs(attnRes.weights[0] + attnRes.weights[1] - 1.0) < 1e-6);
  assert.ok(attnRes.weights[0] > attnRes.weights[1]);
});

test('projectPooler maps 64-dim pooler vector to normalized 32-dim embedding', () => {
  const projected = projectPooler(CURATED_GALLERY[0].poolerOutput);
  assert.equal(projected.length, 32);
  assert.ok(Math.abs(dotProduct(projected, projected) - 1.0) < 1e-5);
});

test('composed query retrieves intended target while excluding references', () => {
  const result = runRetrievalPipeline(CURATED_GALLERY, {
    referenceIds: ['plate-01'],
    instruction: 'cool overcast coastal mist and volcanic sea stack in water',
    mode: 'composed',
    fusion: 'mean',
    topK: 5,
    excludeReferences: true,
    enableRerank: true,
    fusionAlpha: 0.35,
  });

  assert.equal(result.matches.length, 5);
  assert.ok(!result.matches.some((m) => m.asset.id === 'plate-01'));
  assert.equal(result.matches[0].asset.id, 'plate-02');
});

test('subset whitelisting restricts retrieval results strictly to allowed IDs', () => {
  const subset = ['plate-02', 'plate-03', 'plate-06'];
  const result = runRetrievalPipeline(CURATED_GALLERY, {
    referenceIds: ['plate-03'],
    instruction: 'warm golden hour sand dunes with deep shadow ridge',
    mode: 'composed',
    fusion: 'mean',
    topK: 10,
    excludeReferences: true,
    subsetIds: subset,
    enableRerank: true,
    fusionAlpha: 0.3,
  });

  assert.equal(result.matches.length, 2);
  assert.ok(result.matches.every((m) => subset.includes(m.asset.id)));
  assert.equal(result.matches[0].asset.id, 'plate-06');
});

test('encodeQuery handles text-only and image-only modes cleanly', () => {
  const textOnly = encodeQuery([], 'botanical greenhouse ferns', 'text', 'mean');
  assert.equal(textOnly.weights.length, 0);
  assert.ok(Math.abs(dotProduct(textOnly.queryVec, textOnly.queryVec) - 1.0) < 1e-5);

  const imageOnly = encodeQuery([CURATED_GALLERY[0]], 'ignored instruction', 'image', 'mean');
  assert.equal(imageOnly.weights.length, 1);
  assert.equal(imageOnly.textVec, null);
});

test('evaluatePredictions and benchmark suite produce bounded Recall@K and SubsetRecall@K', () => {
  const m = metricsAtK(['a', 'b', 'c'], ['b'], 2);
  assert.equal(m.recall, 1);
  assert.equal(m.hit, 1);
  assert.equal(m.ap, 0.5);

  const summary = runBenchmarkSuite(CURATED_GALLERY, BENCHMARK_QUERIES, {
    enableRerank: true,
    fusionAlpha: 0.35,
    fusion: 'attention',
  });
  assert.equal(summary.metrics.queries, BENCHMARK_QUERIES.length);
  assert.ok(summary.metrics['Recall@1'] >= 0.8);
  assert.ok(summary.metrics['SubsetRecall@1'] >= 0.8);
  assert.equal(evaluatePredictions({ 'cirr-001': ['plate-02'] }, [BENCHMARK_QUERIES[0]], [1])['Recall@1'], 1);
});
