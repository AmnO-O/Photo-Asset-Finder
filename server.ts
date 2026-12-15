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
import type { BenchmarkQuery, GalleryAsset, RetrievalRequest } from './src/core/types';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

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

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '12mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      engine: 'typescript-cir-v1',
      galleryCount: CURATED_GALLERY.length,
      pinpointData: hasPinpointData(),
      externalBridgeConfigured: Boolean(process.env.EXTERNAL_RETRIEVAL_API_URL),
    });
  });

  app.get('/api/assets', (_req, res) => {
    res.json({ assets: CURATED_GALLERY });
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
