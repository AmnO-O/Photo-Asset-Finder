import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { BENCHMARK_QUERIES, CURATED_GALLERY } from './src/data/gallery';
import { runRetrievalPipeline } from './src/core/retrieval';
import { runBenchmarkSuite } from './src/core/evaluate';
import type { GalleryAsset, RetrievalRequest } from './src/core/types';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const HOST = '0.0.0.0';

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
