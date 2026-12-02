import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { BENCHMARK_QUERIES, CURATED_GALLERY, EDA_BENCHMARK_QUERIES } from './src/data/gallery';
import { runRetrievalPipeline } from './src/core/retrieval';
import { runBenchmarkSuite } from './src/core/evaluate';
import { parsePinpointAnnotationsJson, summarizeQueryDataset, type PinpointAttributionEntry } from './src/core/eda';
import type { BenchmarkQuery, GalleryAsset, RetrievalRequest } from './src/core/types';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const HOST = '0.0.0.0';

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

function makePoolerFromSig(sig: string): number[] {
  const vec = new Array<number>(64).fill(0.05);
  for (let i = 0; i < 64; i++) {
    const code = sig.charCodeAt(i % sig.length);
    vec[i] = Number((((code * (i + 7)) % 100) / 250 + 0.05).toFixed(4));
  }
  return vec;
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
      externalBridgeConfigured: Boolean(process.env.EXTERNAL_RETRIEVAL_API_URL),
    });
  });

  app.get('/api/assets', (_req, res) => {
    res.json({ assets: CURATED_GALLERY });
  });

function getAttributionMap(): Record<string, PinpointAttributionEntry> {
  const map: Record<string, PinpointAttributionEntry> = {};
  for (const [sig, info] of getPinpointEntries()) {
    map[sig] = info;
  }
  return map;
}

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

  app.get('/api/pinpoint-eda', (_req, res) => {
    try {
      const dataDir = path.resolve(__dirname, 'data', 'pinpoint-dataset');
      const entries = getPinpointEntries();
      const attributionMap = getAttributionMap();
      const candidateFiles = ['pinpoint_sample.json', 'annotations.json', 'test.json', 'queries.json', 'pinpoint_licensed.json'];
      let diskFileFound: string | null = null;
      let diskQueries: BenchmarkQuery[] = [];
      let diskAssets: GalleryAsset[] = [];

      if (fs.existsSync(dataDir)) {
        for (const filename of candidateFiles) {
          const full = path.join(dataDir, filename);
          if (fs.existsSync(full)) {
            const raw = JSON.parse(fs.readFileSync(full, 'utf-8'));
            const parsed = parsePinpointAnnotationsJson(raw, CURATED_GALLERY, attributionMap);
            diskQueries = parsed.queries;
            diskAssets = parsed.newAssets;
            diskFileFound = filename;
            break;
          }
        }

        // Also inspect pinpoint_licensed.parquet via Python/pandas when present locally (zero image downloading)
        if (!diskFileFound) {
          const parquetPath = path.join(dataDir, 'pinpoint_licensed.parquet');
          if (fs.existsSync(parquetPath)) {
            try {
              const pyScript = [
                'import json, sys, pandas as pd',
                'df = pd.read_parquet(sys.argv[1]).head(250)',
                'rows = []',
                'for _, r in df.iterrows():',
                '  rows.append({',
                '    "query_id": str(r.get("query_id", "")),',
                '    "instruction": str(r.get("instruction", "")),',
                '    "query_image_signature": None if pd.isna(r.get("query_image_signature")) else str(r.get("query_image_signature")),',
                '    "query_image_signature2": None if pd.isna(r.get("query_image_signature2")) else str(r.get("query_image_signature2")),',
                '    "positive_candidates": [str(x) for x in (r.get("positive_candidates") if r.get("positive_candidates") is not None else []) if x],',
                '    "negative_candidates": [str(x) for x in (r.get("negative_candidates") if r.get("negative_candidates") is not None else []) if x],',
                '    "query_category": str(r.get("query_category", r.get("category", "PinPoint")))',
                '  })',
                'print(json.dumps(rows))',
              ].join('\n');
              const stdout = execFileSync('python3', ['-c', pyScript, parquetPath], {
                encoding: 'utf-8',
                maxBuffer: 25 * 1024 * 1024,
              });
              const rows = JSON.parse(stdout);
              const parsed = parsePinpointAnnotationsJson(rows, CURATED_GALLERY, attributionMap);
              diskQueries = parsed.queries;
              diskAssets = parsed.newAssets;
              diskFileFound = 'pinpoint_licensed.parquet';
            } catch {
              // Fall back cleanly if python3/pandas is unavailable
            }
          }
        }
      }

      const queries = diskQueries.length > 0 ? diskQueries : EDA_BENCHMARK_QUERIES;
      const assets = diskAssets.length > 0 ? [...CURATED_GALLERY, ...diskAssets] : CURATED_GALLERY;

      res.json({
        source: diskFileFound ? 'local-disk' : 'bundled-sample',
        diskFile: diskFileFound,
        attributionCount: entries.length,
        queries,
        extraAssets: diskAssets,
        summary: summarizeQueryDataset(queries, assets),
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

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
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
