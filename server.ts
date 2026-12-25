import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { BENCHMARK_QUERIES, CURATED_GALLERY, EDA_BENCHMARK_QUERIES } from './src/data/gallery';
import { runRetrievalPipeline } from './src/core/retrieval';
import { runBenchmarkSuite } from './src/core/evaluate';
import { getWordBucket, parsePinpointAnnotationsJson, type PinpointAttributionEntry } from './src/core/eda';
import { makeSpaceAsset } from './src/core/searchUrl';
import { SKETCH_COLLECTION } from './src/core/sketch';
import type { BenchmarkQuery, GalleryAsset, RankedMatch, RetrievalRequest } from './src/core/types';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Load an optional local .env file (for example LLM_API_KEY). Values that are
// already set in the real environment win over the file.
try {
  if (typeof process.loadEnvFile === 'function') {
    process.loadEnvFile(path.resolve(__dirname, '.env'));
  }
} catch {
  // No .env file: use the environment as is.
}

const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || '0.0.0.0';

type PinPointAttrEntry = [string, { original_url: string; license?: string; author?: string }];
let cachedPinpointEntries: PinPointAttrEntry[] | null = null;

function getPinpointEntries(): PinPointAttrEntry[] {
  if (cachedPinpointEntries) return cachedPinpointEntries;
  const attrPath = path.resolve(__dirname, 'data', 'pinpoint-dataset', 'image_attribution.json');
  if (!fs.existsSync(attrPath)) {
    cachedPinpointEntries = [];
    return cachedPinpointEntries;
  }
  const raw = JSON.parse(fs.readFileSync(attrPath, 'utf-8')) as Record<
    string,
    { original_url?: string; license?: string; author?: string }
  >;
  cachedPinpointEntries = Object.entries(raw)
    .filter(([, v]) => Boolean(v?.original_url))
    .map(([sig, v]) => [sig, { original_url: v.original_url!, license: v.license, author: v.author }]);
  return cachedPinpointEntries;
}

let cachedAttributionMap: Record<string, PinpointAttributionEntry> | null = null;

function getAttributionMap(): Record<string, PinpointAttributionEntry> {
  if (cachedAttributionMap) return cachedAttributionMap;
  const map: Record<string, PinpointAttributionEntry> = {};
  for (const [sig, info] of getPinpointEntries()) {
    map[sig] = info;
  }
  cachedAttributionMap = map;
  return map;
}

function makePoolerFromSig(sig: string): number[] {
  const vec = new Array<number>(64).fill(0.05);
  for (let i = 0; i < 64; i++) {
    const code = sig.charCodeAt(i % sig.length);
    vec[i] = Number((((code * (i + 7)) % 100) / 250 + 0.05).toFixed(4));
  }
  return vec;
}

const PINPOINT_DIR = process.env.PINPOINT_DIR
  ? path.resolve(process.env.PINPOINT_DIR)
  : path.resolve(__dirname, 'data', 'pinpoint-dataset');

/** True only when a licensed PinPoint file is present on local disk. */
function hasPinpointData(): boolean {
  if (!fs.existsSync(PINPOINT_DIR)) return false;
  const files = ['pinpoint_licensed.parquet', 'pinpoint_sample.json', 'annotations.json', 'test.json', 'queries.json', 'image_attribution.json'];
  return files.some((name) => fs.existsSync(path.join(PINPOINT_DIR, name)));
}

interface PinpointRawRow {
  query_id: string;
  instruction: string;
  sig1: string;
  sig2: string;
  positives: string[];
  negatives: string[];
  length: string;
  category: string;
}

interface PinpointDataset {
  source: 'local-disk' | 'bundled-sample';
  diskFile: string | null;
  queries: BenchmarkQuery[];
}

/** Reads the licensed PinPoint parquet without pandas being a Node dependency. */
const PARQUET_QUERY_SCRIPT = [
  'import json, sys, pandas as pd',
  'df = pd.read_parquet(sys.argv[1])',
  'def lst(v):',
  '    if v is None:',
  '        return []',
  '    try:',
  '        items = list(v)',
  '    except TypeError:',
  '        return []',
  '    out = []',
  '    for x in items:',
  '        s = str(x)',
  '        if s and s not in ("None", "nan"):',
  '            out.append(s)',
  '    return out',
  'def txt(v):',
  '    s = str(v)',
  '    return "" if s in ("None", "nan") else s',
  'rows = []',
  'for r in df.itertuples(index=False):',
  '    rows.append({',
  '        "query_id": txt(getattr(r, "query_id", "")),',
  '        "instruction": txt(getattr(r, "instruction", "")),',
  '        "sig1": txt(getattr(r, "query_image_signature", "")),',
  '        "sig2": txt(getattr(r, "query_image_signature2", "")),',
  '        "positives": lst(getattr(r, "positive_candidates", None)),',
  '        "negatives": lst(getattr(r, "negative_candidates", None)),',
  '        "length": txt(getattr(r, "length_category", "")),',
  '        "category": txt(getattr(r, "query_category", "")),',
  '    })',
  'sys.stdout.write(json.dumps(rows, separators=(",", ":")))',
].join('\n');

let cachedDataset: PinpointDataset | null = null;
let cachedPythonBin: string | null | undefined;

/** Probe for a Python interpreter that can read parquet (Windows ships `python`, not `python3`). */
function findPythonBin(): string | null {
  if (cachedPythonBin !== undefined) return cachedPythonBin;
  const candidates = [process.env.PYTHON_BIN, 'python', 'python3', 'py'];
  for (const bin of candidates) {
    if (!bin) continue;
    try {
      execFileSync(bin, ['-c', 'import pandas, pyarrow; print("ok")'], {
        encoding: 'utf-8',
        timeout: 30000,
        stdio: ['ignore', 'pipe', 'ignore'],
      });
      cachedPythonBin = bin;
      return bin;
    } catch {
      // Try the next interpreter candidate
    }
  }
  cachedPythonBin = null;
  return null;
}

function uniqStrings(values: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const value of values) {
    const v = String(value ?? '').trim();
    if (!v || v === 'None' || v === 'nan' || seen.has(v)) continue;
    seen.add(v);
    out.push(v);
  }
  return out;
}

/** Map one parquet row onto the shared BenchmarkQuery shape. */
function toPinpointQuery(row: PinpointRawRow): BenchmarkQuery | null {
  const instruction = String(row.instruction ?? '').trim();
  const referenceIds = uniqStrings([row.sig1, row.sig2]);
  const positiveIds = uniqStrings(row.positives).slice(0, 18);
  const negativeIds = uniqStrings(row.negatives).slice(0, 9);
  if (!instruction || referenceIds.length === 0 || positiveIds.length === 0) return null;

  const group = row.category?.trim() || 'PinPoint';
  return {
    queryId: row.query_id || `query_${referenceIds[0].slice(0, 6)}`,
    protocol: 'pinpoint',
    referenceIds,
    instruction,
    positiveIds,
    negativeIds: negativeIds.length > 0 ? negativeIds : undefined,
    subsetIds: uniqStrings([...referenceIds, ...positiveIds, ...negativeIds]),
    group,
    category: group,
  };
}

function loadParquetQueries(parquetPath: string): BenchmarkQuery[] {
  const bin = findPythonBin();
  if (!bin) throw new Error('No Python interpreter with pandas + pyarrow found');
  const stdout = execFileSync(bin, ['-c', PARQUET_QUERY_SCRIPT, parquetPath], {
    encoding: 'utf-8',
    maxBuffer: 128 * 1024 * 1024,
    timeout: 180000,
    env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
  });
  const rows = JSON.parse(stdout) as PinpointRawRow[];
  return rows.map(toPinpointQuery).filter((q): q is BenchmarkQuery => Boolean(q));
}

/** Load the real data/pinpoint-dataset once, then serve slices from memory. */
function getPinpointDataset(): PinpointDataset {
  if (cachedDataset) return cachedDataset;

  const parquetPath = path.join(PINPOINT_DIR, 'pinpoint_licensed.parquet');
  if (fs.existsSync(parquetPath)) {
    try {
      const queries = loadParquetQueries(parquetPath);
      if (queries.length > 0) {
        cachedDataset = { source: 'local-disk', diskFile: 'pinpoint_licensed.parquet', queries };
        return cachedDataset;
      }
    } catch (err) {
      console.warn(
        `[pinpoint] Could not read ${parquetPath}: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  const attributionMap = getAttributionMap();
  for (const filename of ['pinpoint_sample.json', 'annotations.json', 'test.json', 'queries.json']) {
    const full = path.join(PINPOINT_DIR, filename);
    if (!fs.existsSync(full)) continue;
    try {
      const raw = JSON.parse(fs.readFileSync(full, 'utf-8'));
      const parsed = parsePinpointAnnotationsJson(raw, CURATED_GALLERY, attributionMap);
      if (parsed.queries.length > 0) {
        cachedDataset = { source: 'local-disk', diskFile: filename, queries: parsed.queries };
        return cachedDataset;
      }
    } catch {
      // Try the next candidate file
    }
  }

  cachedDataset = { source: 'bundled-sample', diskFile: null, queries: EDA_BENCHMARK_QUERIES };
  return cachedDataset;
}

/** Resolve a PinPoint signature to a remote image URL (Flickr attribution first, Pinterest CDN second). */
function pinpointImageUrl(sig: string, attributionMap: Record<string, PinpointAttributionEntry>): string {
  const original = attributionMap[sig]?.original_url;
  if (original) return original;
  return `https://i.pinimg.com/736x/${sig.slice(0, 2)}/${sig.slice(2, 4)}/${sig.slice(4, 6)}/${sig}.jpg`;
}

/** Build gallery assets for every image referenced by the queries on one page. */
function buildPinpointAssets(queries: BenchmarkQuery[]): GalleryAsset[] {
  const attributionMap = getAttributionMap();
  const ids = new Set<string>();
  for (const query of queries) {
    for (const id of [...query.referenceIds, ...query.positiveIds, ...(query.negativeIds ?? [])]) {
      ids.add(id);
    }
  }

  return Array.from(ids).map((sig) => {
    const info = attributionMap[sig];
    const author = info?.author?.trim();
    return {
      id: sig,
      title: `PinPoint ${sig.slice(0, 8)}`,
      collection: 'PinPoint Dataset',
      year: '2026',
      medium: info?.license ? `Flickr ${info.license.split('/').pop()}` : 'Remote CDN',
      dimensions: 'Remote URL',
      lighting: 'PinPoint Query Image',
      palette: author ? `by ${author}` : 'PinPoint Dataset',
      tags: ['pinpoint', 'flickr', ...(author ? [author.toLowerCase()] : [])],
      kind: 'photo',
      imageUrl: pinpointImageUrl(sig, attributionMap),
      poolerOutput: makePoolerFromSig(sig),
    };
  });
}

function summarizeQuerySlice(queries: BenchmarkQuery[]) {
  const groupCounts = new Map<string, number>();
  const categoryCounts = new Map<string, number>();
  let singleRefCount = 0;
  let multiRefCount = 0;
  let totalWords = 0;
  const bucketCounts = { short: 0, medium: 0, long: 0 };

  for (const query of queries) {
    groupCounts.set(query.group, (groupCounts.get(query.group) ?? 0) + 1);
    const category = query.category ?? query.group;
    categoryCounts.set(category, (categoryCounts.get(category) ?? 0) + 1);
    if (query.referenceIds.length >= 2) multiRefCount += 1;
    else singleRefCount += 1;
    totalWords += query.instruction.trim().split(/\s+/).filter(Boolean).length;
    bucketCounts[getWordBucket(query.instruction)] += 1;
  }

  const toBuckets = (map: Map<string, number>) =>
    Array.from(map.entries())
      .map(([key, count]) => ({ key, label: key, count }))
      .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));

  return {
    totalQueries: queries.length,
    singleRefCount,
    multiRefCount,
    avgInstructionWords: queries.length > 0 ? totalWords / queries.length : 0,
    groups: toBuckets(groupCounts),
    categories: toBuckets(categoryCounts),
    wordBuckets: [
      { key: 'short', label: '1–4 words', count: bucketCounts.short },
      { key: 'medium', label: '5–8 words', count: bucketCounts.medium },
      { key: 'long', label: '9+ words', count: bucketCounts.long },
    ],
  };
}

function isValidExternalUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

/** Hugging Face Space adapter: one call per query, Gradio REST API. */
const HF_SPACE_URL = (process.env.HF_SPACE_URL || 'https://amno-o-photo-asset-finder.hf.space').replace(/\/+$/, '');
const HF_TIMEOUT_MS = Number(process.env.HF_TIMEOUT_MS || 180000);

interface HfImage {
  bytes: Uint8Array;
  filename: string;
  mime: string;
}

interface HfCard {
  id: string;
  score: number;
  url: string;
}

function makeHfImage(asset: GalleryAsset, buffer: Buffer, mime: string): HfImage {
  const ext = mime === 'image/png' ? 'png' : mime === 'image/webp' ? 'webp' : 'jpg';
  return { bytes: new Uint8Array(buffer), filename: `${asset.id.replace(/[^a-zA-Z0-9._-]/g, '_')}.${ext}`, mime };
}

/** Read the photo for a reference asset: data URL, bundled /images file, or remote URL. */
async function loadAssetImage(asset: GalleryAsset): Promise<HfImage | null> {
  const url = (asset.imageUrl ?? '').trim();
  if (!url) return null;
  const dataMatch = /^data:([^;,]+)?(;base64)?,(.*)$/s.exec(url);
  if (dataMatch) {
    const mime = dataMatch[1] || 'image/jpeg';
    const buffer = dataMatch[2]
      ? Buffer.from(dataMatch[3], 'base64')
      : Buffer.from(decodeURIComponent(dataMatch[3]), 'utf-8');
    return makeHfImage(asset, buffer, mime);
  }
  if (url.startsWith('/images/')) {
    const name = path.basename(url);
    const file = [path.join(__dirname, 'dist', 'images', name), path.join(__dirname, 'public', 'images', name)].find((p) => fs.existsSync(p));
    if (!file) return null;
    return makeHfImage(asset, fs.readFileSync(file), 'image/jpeg');
  }
  if (/^https?:\/\//i.test(url)) {
    const resp = await fetch(url, { signal: AbortSignal.timeout(20000) });
    if (!resp.ok) return null;
    const mime = (resp.headers.get('content-type') || 'image/jpeg').split(';')[0].trim();
    return makeHfImage(asset, Buffer.from(await resp.arrayBuffer()), mime);
  }
  return null;
}

function decodeHtmlEntities(text: string): string {
  return text
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#x27;/g, "'");
}

/** One JSON-string call to the Space's retrieve_api function; images travel as data URLs. */
async function hfCallRetrieve(
  spaceUrl: string,
  refDataUrls: string[],
  instruction: string,
  mode: 'composed' | 'image' | 'text',
  topK: number,
  /** For each reference image: did a person draw it? A Space without sketch search ignores this. */
  isSketch: boolean[]
): Promise<string> {
  const payload = JSON.stringify({ refs: refDataUrls, instruction, mode, top_k: topK, sketches: isSketch });
  const start = await fetch(`${spaceUrl}/gradio_api/call/retrieve_api`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data: [payload] }),
    signal: AbortSignal.timeout(30000),
  });
  if (!start.ok) throw new Error(`Space call failed with HTTP ${start.status}`);
  const { event_id: eventId } = (await start.json()) as { event_id?: string };
  if (!eventId) throw new Error('Space did not return an event id');
  const resp = await fetch(`${spaceUrl}/gradio_api/call/retrieve_api/${eventId}`, {
    signal: AbortSignal.timeout(HF_TIMEOUT_MS),
  });
  if (!resp.ok) throw new Error(`Space result failed with HTTP ${resp.status}`);
  const body = await resp.text();
  let event = '';
  for (const line of body.split(/\r?\n/)) {
    if (line.startsWith('event:')) {
      event = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      const value = line.slice(5).trim();
      if (event === 'error') {
        let message = value || 'Space returned an error';
        try {
          const parsed = JSON.parse(value) as { error?: string; title?: string };
          message = parsed.error || parsed.title || message;
        } catch {
          // Keep the raw message when it is not JSON.
        }
        throw new Error(message);
      }
      if (event === 'complete') {
        const payload = JSON.parse(value) as unknown[];
        return typeof payload?.[0] === 'string' ? payload[0] : '';
      }
    }
  }
  throw new Error('Space returned no result');
}

function parseHfCards(html: string): HfCard[] {
  const cards: HfCard[] = [];
  const re = /<div class="paf-card" data-id="([^"]+)" data-score="(-?[0-9.]+)" data-url="([^"]+)"/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(html))) {
    cards.push({ id: match[1], score: Number(match[2]), url: match[3] });
  }
  return cards;
}

async function startServer() {
  const app = express();
  app.set('trust proxy', 1); // Render sits behind one proxy; gives each visitor a real req.ip
  app.use(express.json({ limit: '12mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      engine: 'typescript-cir-v1',
      galleryCount: CURATED_GALLERY.length,
      pinpointData: hasPinpointData(),
      externalBridgeConfigured: Boolean(process.env.EXTERNAL_RETRIEVAL_API_URL),
      llmConfigured: Boolean(process.env.LLM_API_KEY),
    });
  });

  app.get('/api/assets', (_req, res) => {
    res.json({ assets: CURATED_GALLERY });
  });

  // The gallery index built on Kaggle (2,000 PinPoint images) stores one URL per
  // image; no image files are copied into the repo. The client loads this only
  // when the user opens the Space gallery view.
  interface HfGallery {
    count: number;
    images: Array<{ id: string; url: string }>;
  }
  let cachedHfGallery: HfGallery | null = null;
  function getHfGallery(): HfGallery | null {
    if (cachedHfGallery) return cachedHfGallery;
    const file = path.resolve(__dirname, 'hf-space', 'gallery', 'gallery.json');
    if (!fs.existsSync(file)) return null;
    const raw = JSON.parse(fs.readFileSync(file, 'utf-8')) as {
      count?: number;
      images?: Array<{ id: string; url: string }>;
    };
    // The file also holds build details; the browser only needs the id and URL.
    const images = (raw.images ?? [])
      .filter((img) => typeof img.id === 'string' && typeof img.url === 'string')
      .map(({ id, url }) => ({ id, url }));
    cachedHfGallery = { count: Number(raw.count) || images.length, images };
    return cachedHfGallery;
  }

  app.get('/api/hf-gallery', (_req, res) => {
    try {
      const gallery = getHfGallery();
      if (!gallery) return res.status(404).json({ error: 'Space gallery.json was not found on the server.' });
      return res.json({ source: 'huggingface-space', count: gallery.count, images: gallery.images });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to load Space gallery';
      return res.status(500).json({ error: message });
    }
  });

  // Download one gallery photo. The image host sends no CORS headers, so the
  // browser cannot save it directly. Only photos listed in gallery.json are served.
  app.get('/api/photos/:id', async (req, res) => {
    try {
      const image = getHfGallery()?.images.find((img) => img.id === req.params.id);
      if (!image) return res.status(404).json({ error: 'This photo is not in the gallery.' });
      const upstream = await fetch(image.url, { signal: AbortSignal.timeout(20000) });
      const type = (upstream.headers.get('content-type') ?? '').split(';')[0].trim();
      if (!upstream.ok || !type.startsWith('image/')) {
        return res.status(502).json({ error: 'The photo host did not return this image. Try again later.' });
      }
      res.setHeader('Content-Type', type);
      res.setHeader('Content-Disposition', `attachment; filename="photo-${image.id.slice(0, 8)}.${type === 'image/png' ? 'png' : 'jpg'}"`);
      res.setHeader('Cache-Control', 'public, max-age=86400');
      return res.send(Buffer.from(await upstream.arrayBuffer()));
    } catch {
      return res.status(502).json({ error: 'Could not reach the photo host. Try again later.' });
    }
  });

  app.get('/api/pinpoint-assets', (req, res) => {
    try {
      const loadAll = req.query.all === 'true' || req.query.all === '1';
      const offset = Math.max(0, Number(req.query.offset ?? 0) || 0);
      const entries = getPinpointEntries();
      const limit = loadAll
        ? Math.max(1, entries.length - offset)
        : Math.min(500, Math.max(1, Number(req.query.limit ?? 24) || 24));
      const slice = entries.slice(offset, offset + limit);
      const assets: GalleryAsset[] = slice.map(([sig, info]) => ({
        id: sig,
        title: `PinPoint ${sig.slice(0, 8)}`,
        collection: 'PinPoint Gallery',
        year: '2026',
        medium: 'Flickr CC',
        dimensions: 'Remote URL',
        lighting: 'PinPoint Dataset',
        palette: `by ${info.author || 'Unknown'}`,
        tags: ['pinpoint', 'flickr', info.author ? info.author.toLowerCase() : 'photo'],
        kind: 'photo',
        imageUrl: info.original_url,
        poolerOutput: makePoolerFromSig(sig),
      }));
      res.json({
        assets,
        offset,
        limit,
        total: entries.length,
        hasMore: offset + slice.length < entries.length,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to load PinPoint assets';
      res.status(500).json({ error: message });
    }
  });

  app.get('/api/pinpoint-eda', (req, res) => {
    try {
      const dataset = getPinpointDataset();
      const limit = Math.min(24, Math.max(1, Number(req.query.limit ?? 9) || 9));
      const requestedOffset = Math.max(0, Number(req.query.offset ?? 0) || 0);

      const searchTerm = String(req.query.q ?? '').trim().toLowerCase();
      const groupFilter = String(req.query.group ?? 'All');
      const lengthFilter = String(req.query.length ?? 'all');
      const refsFilter = String(req.query.refs ?? 'all');

      const filtered = dataset.queries.filter((query) => {
        if (groupFilter !== 'All' && query.group !== groupFilter) return false;
        if (lengthFilter !== 'all' && getWordBucket(query.instruction) !== lengthFilter) return false;
        if (refsFilter === '1' && query.referenceIds.length !== 1) return false;
        if (refsFilter === '2' && query.referenceIds.length < 2) return false;
        if (searchTerm) {
          const haystack = `${query.queryId} ${query.instruction} ${query.group}`.toLowerCase();
          if (!haystack.includes(searchTerm)) return false;
        }
        return true;
      });

      const pageCount = Math.max(1, Math.ceil(filtered.length / limit));
      const pageIndex = Math.min(pageCount - 1, Math.floor(requestedOffset / limit));
      const offset = pageIndex * limit;
      const queries = filtered.slice(offset, offset + limit);

      res.json({
        source: dataset.source,
        diskFile: dataset.diskFile,
        attributionCount: getPinpointEntries().length,
        queries,
        assets: buildPinpointAssets(queries),
        offset,
        limit,
        pageIndex,
        pageCount,
        total: filtered.length,
        datasetTotal: dataset.queries.length,
        summary: summarizeQuerySlice(filtered),
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to inspect PinPoint EDA dataset';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/retrieve', async (req, res) => {
    try {
      const body = req.body as {
        request: RetrievalRequest;
        customAssets?: GalleryAsset[];
        externalBackendUrl?: string;
      };

      const targetExternal = (body.externalBackendUrl || process.env.EXTERNAL_RETRIEVAL_API_URL || '').trim();
      if (targetExternal) {
        if (!isValidExternalUrl(targetExternal)) {
          return res.status(400).json({ error: 'External inference URL must use http:// or https://' });
        }
        const upstream = await fetch(`${targetExternal.replace(/\/$/, '')}/retrieve`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body.request),
          signal: AbortSignal.timeout(8000),
        });
        if (!upstream.ok) {
          return res.status(502).json({ error: `External backend responded with HTTP ${upstream.status}` });
        }
        const externalData = await upstream.json();
        return res.json({ source: 'external-python', ...externalData });
      }

      const combinedGallery = [...CURATED_GALLERY, ...(body.customAssets ?? [])];
      const result = runRetrievalPipeline(combinedGallery, body.request);
      return res.json({ source: 'built-in', ...result });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Retrieval failed';
      return res.status(400).json({ error: message });
    }
  });

  // Optional query helper: an LLM rewrites short text into a clearer retrieval
  // instruction. It never touches the ranking; BGE-VL or the built-in engine
  // still ranks the images. Works with any OpenAI-compatible chat endpoint.
  const LLM_API_URL = process.env.LLM_API_URL || 'https://api.groq.com/openai/v1/chat/completions';
  const LLM_MODEL = process.env.LLM_MODEL || 'openai/gpt-oss-120b';
  // Small in-memory guard: the free LLM tier has a low daily limit, so one
  // visitor must not spend it for everyone. 10 requests a minute per IP.
  const improveHits = new Map<string, number[]>();
  function allowImprove(ip: string): boolean {
    const now = Date.now();
    const recent = (improveHits.get(ip) ?? []).filter((t) => now - t < 60_000);
    if (recent.length >= 10) {
      improveHits.set(ip, recent);
      return false;
    }
    recent.push(now);
    improveHits.set(ip, recent);
    if (improveHits.size > 5000) improveHits.clear();
    return true;
  }
  app.post('/api/improve-query', async (req, res) => {
    const body = (req.body ?? {}) as { instruction?: string; mode?: string };
    const rawInstruction = String(body.instruction ?? '').trim();
    const requestedMode = String(body.mode ?? 'text');
    const rawMode = ['composed', 'image', 'sketch', 'text'].includes(requestedMode) ? requestedMode : 'text';
    if (!rawInstruction) {
      return res.status(400).json({ error: 'Write a short query first, then press Improve text.' });
    }
    if (rawInstruction.length > 600) {
      return res.status(400).json({ error: 'The query is too long to improve. Keep it under 600 characters.' });
    }
    if (!allowImprove(req.ip ?? 'unknown')) {
      return res.status(429).json({ error: 'Too many Improve text requests. Wait a minute, then try again.' });
    }
    const apiKey = process.env.LLM_API_KEY;
    if (!apiKey) {
      return res.status(503).json({ error: 'Improve text is not set up on this server. Add LLM_API_KEY to the environment.' });
    }
    try {
      const response = await fetch(LLM_API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${apiKey}` },
        body: JSON.stringify({
          model: LLM_MODEL,
          messages: [
            {
              role: 'system',
              content:
                'You rewrite a short photo search instruction into one clear, concrete English sentence for a composed image retrieval model. Keep the user intent and fit the query mode: composed changes a reference photo, image/sketch describes what to find (a sketch may add text), text describes the wanted photo. Add visual detail about subject, lighting, colour, time of day, mood, or material only when it fits the original meaning. Never invent a new object, place, or action. Reply with the rewritten instruction only: one sentence, at most 35 words, no quotes, no list, no explanation.',
            },
            { role: 'user', content: `Mode: ${rawMode}\nQuery: ${rawInstruction}` },
          ],
          max_completion_tokens: 500,
          reasoning_effort: 'low',
        }),
        signal: AbortSignal.timeout(25000),
      });
      if (response.status === 429) {
        return res.status(429).json({ error: 'The AI helper is over its free limit right now. Wait a minute, then try again.' });
      }
      if (!response.ok) {
        return res.status(502).json({ error: `The AI helper returned an error (${response.status}). Try again in a moment.` });
      }
      const data = (await response.json()) as { choices?: Array<{ message?: { content?: string } }> };
      let improved = String(data.choices?.[0]?.message?.content ?? '')
        .replace(/```[a-z]*\n?/gi, '')
        .replace(/\s+/g, ' ')
        .trim()
        .replace(/^(improved |rewritten )?(instruction|query)\s*:\s*/i, '')
        .replace(/^["'`\u201c\u201d]+|["'`\u201c\u201d]+$/g, '')
        .trim();
      if (!improved) {
        return res.status(502).json({ error: 'The AI helper gave an empty answer. Try again in a moment.' });
      }
      if (improved.length > 400) improved = `${improved.slice(0, 399).trimEnd()}\u2026`;
      return res.json({ instruction: improved, model: LLM_MODEL });
    } catch (err) {
      const timedOut = err instanceof Error && (err.name === 'TimeoutError' || err.name === 'AbortError');
      return res.status(502).json({
        error: timedOut
          ? 'The AI helper took too long to answer. Try again in a moment.'
          : 'Could not reach the AI helper. Try again in a moment.',
      });
    }
  });

  app.post('/api/hf-retrieve', async (req, res) => {
    try {
      const body = req.body as {
        referenceIds?: string[];
        instruction?: string;
        mode?: string;
        topK?: number;
        customAssets?: GalleryAsset[];
      };
      const rawMode = String(body.mode ?? 'composed');
      const instruction = String(body.instruction ?? '').trim();
      const refIds = Array.isArray(body.referenceIds) ? body.referenceIds.slice(0, 2) : [];
      const spaceUrl = (process.env.HF_SPACE_URL || HF_SPACE_URL).replace(/\/+$/, '');

      // The Space has three modes. Sketch becomes composed (with text) or image (without).
      const hfMode: 'composed' | 'image' | 'text' =
        rawMode === 'text' ? 'text' : rawMode === 'image' ? 'image' : rawMode === 'sketch' ? (instruction ? 'composed' : 'image') : 'composed';
      if (hfMode === 'text' && !instruction) return res.status(400).json({ error: 'Text mode needs a text instruction.' });
      if (hfMode === 'composed' && !instruction) {
        return res.status(400).json({ error: 'Composed mode needs a text instruction. Use Image mode when you have no text.' });
      }
      if (hfMode !== 'text' && refIds.length === 0) {
        return res.status(400).json({ error: 'Choose a photo reference or upload an image first.' });
      }

      const combinedGallery = [...CURATED_GALLERY, ...(Array.isArray(body.customAssets) ? body.customAssets : [])];
      const byId = new Map(combinedGallery.map((asset) => [asset.id, asset]));
      const images: HfImage[] = [];
      const isSketch: boolean[] = [];
      for (const id of refIds) {
        const asset = byId.get(id);
        if (!asset) return res.status(400).json({ error: `Unknown reference asset: ${id}` });
        const image = await loadAssetImage(asset);
        if (!image) {
          return res.status(400).json({
            error: `"${asset.title}" has no photo to send to the model. Pick a photo asset or upload an image.`,
          });
        }
        images.push(image);
        isSketch.push(rawMode === 'sketch' || asset.collection === SKETCH_COLLECTION);
      }

      const topK = Math.min(50, Math.max(1, Math.round(Number(body.topK) || 20)));
      const t0 = performance.now();
      const refDataUrls = images.map((img) => `data:${img.mime};base64,${Buffer.from(img.bytes).toString('base64')}`);
      const html = await hfCallRetrieve(spaceUrl, refDataUrls, instruction, hfMode, topK, isSketch);
      const cards = parseHfCards(html);
      if (cards.length === 0) {
        const errorMatch = /<p class="paf-error">([^<]+)<\/p>/.exec(html);
        return res.status(502).json({ error: errorMatch ? decodeHtmlEntities(errorMatch[1]) : 'The Space returned no results.' });
      }
      const latencyMs = performance.now() - t0;
      const matches: RankedMatch[] = cards.map((card, index) => {
        const asset = makeSpaceAsset(card.id, card.url);
        return {
          asset,
          rank: index + 1,
          stage1Score: card.score,
          stage2Score: card.score,
          fusedScore: card.score,
          visualAffinity: card.score,
          textAlignment: card.score,
          matchedTerms: [],
        };
      });
      // app.py puts the FAISS size on the summary line: data-gallery="<count>"
      const galleryMatch = /data-gallery="(\d+)"/.exec(html);
      const galleryCount = galleryMatch ? Number(galleryMatch[1]) : cards.length;
      // For a drawing: what the model thinks it shows, as data-guesses="dog|cat"
      const guesses = (/data-guesses="([^"]*)"/.exec(html)?.[1] ?? '').split('|').filter(Boolean);
      return res.json({
        source: 'huggingface-space',
        spaceUrl,
        matches,
        latencyMs,
        fusionWeights: [],
        galleryCount: galleryCount > 0 ? galleryCount : cards.length,
        mode: rawMode,
        fusion: 'mean',
        guesses,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Hugging Face retrieval failed';
      return res.status(502).json({ error: message });
    }
  });

  app.post('/api/evaluate', (req, res) => {
    try {
      const body = req.body as {
        enableRerank?: boolean;
        fusionAlpha?: number;
        fusion?: 'mean' | 'attention';
      };
      const summary = runBenchmarkSuite(CURATED_GALLERY, BENCHMARK_QUERIES, {
        enableRerank: body.enableRerank ?? true,
        fusionAlpha: body.fusionAlpha ?? 0.35,
        fusion: body.fusion ?? 'attention',
      });
      return res.json(summary);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Evaluation failed';
      return res.status(400).json({ error: message });
    }
  });

  const isProduction = process.env.NODE_ENV === 'production' || process.argv.includes('--production');
  if (isProduction) {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (req, res) => {
      // Missing static files (e.g. /images/x.jpg) must be 404, not the HTML page.
      if (path.extname(req.path)) return res.status(404).end();
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, HOST, () => {
    console.log(`Photo Asset Finder running on http://${HOST}:${PORT}`);
  });
}

startServer();
