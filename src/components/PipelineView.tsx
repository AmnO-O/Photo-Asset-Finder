import { useState } from 'react';
import { CheckCircle2, AlertCircle } from 'lucide-react';
import type { GalleryAsset } from '../core/types';
import { projectPooler } from '../core/retrieval';

interface PipelineViewProps {
  gallery: GalleryAsset[];
  externalBackendUrl: string;
  onSaveExternalBackendUrl: (url: string) => void;
}

export function PipelineView({
  gallery,
  externalBackendUrl,
  onSaveExternalBackendUrl,
}: PipelineViewProps) {
  const [urlInput, setUrlInput] = useState(externalBackendUrl);
  const [probeStatus, setProbeStatus] = useState<'idle' | 'checking' | 'ok' | 'error'>('idle');
  const [probeMessage, setProbeMessage] = useState('');

  const samplePlate = gallery[0];
  const sampleProjected = samplePlate ? projectPooler(samplePlate.poolerOutput).slice(0, 8) : [];

  async function handleSaveAndTest(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = urlInput.trim();
    onSaveExternalBackendUrl(cleaned);
    if (!cleaned) {
      setProbeStatus('ok');
      setProbeMessage('Cleared external URL. Using built-in TypeScript retrieval engine.');
      return;
    }

    setProbeStatus('checking');
    try {
      const parsed = new URL(cleaned);
      if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        throw new Error('URL must begin with http:// or https://');
      }
      setProbeStatus('ok');
      setProbeMessage(`Configured external FastAPI bridge at ${cleaned}. Queries will forward via /api/retrieve.`);
    } catch (err) {
      setProbeStatus('error');
      setProbeMessage(err instanceof Error ? err.message : 'Invalid URL format');
    }
  }

  return (
    <div className="mx-auto max-w-[1440px] space-y-8 px-6 py-8">
      <div className="border-b border-[#E0E0E7] pb-6 dark:border-[#24242C]">
        <h1 className="font-['Outfit'] text-3xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
          Retrieve → Rerank → Score Fusion Architecture
        </h1>
        <p className="mt-1.5 max-w-2xl text-sm text-[#686875] dark:text-[#9CA3AF]">
          Inspection of the three-stage Composed Image Retrieval pipeline and optional bridge to a GPU-hosted BGE-VL FastAPI inference server.
        </p>
      </div>

      {/* Three Stages */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="space-y-3 border border-[#E0E0E7] bg-white p-6 dark:border-[#24242C] dark:bg-[#131317]">
          <span className="font-mono text-xs text-[#9A6700] dark:text-[#F2B705]">01. Stage 0</span>
          <h2 className="font-['Outfit'] text-xl font-semibold text-[#111114] dark:text-[#F4F4F6]">
            Offline Pooler Cache
          </h2>
          <p className="text-sm leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
            Encodes gallery frames once into pre-projection{' '}
            <code className="font-mono text-xs text-[#111114] dark:text-[#E4E4E7]">pooler_output</code> vectors. Fine-tuning the projection head only re-projects cached vectors on the fly.
          </p>
          <div className="border-t border-[#E0E0E7] pt-3 font-mono text-xs tabular-nums text-[#686875] dark:border-[#24242C] dark:text-[#A1A1AA]">
            Cached plates: {gallery.length} · Pooler dim: {samplePlate?.poolerOutput.length ?? 64}
          </div>
        </section>

        <section className="space-y-3 border border-[#E0E0E7] bg-white p-6 dark:border-[#24242C] dark:bg-[#131317]">
          <span className="font-mono text-xs text-[#9A6700] dark:text-[#F2B705]">02. Stage 1</span>
          <h2 className="font-['Outfit'] text-xl font-semibold text-[#111114] dark:text-[#F4F4F6]">
            Multi-Image Fusion &amp; Search
          </h2>
          <p className="text-sm leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
            Fuses 1–2 reference frames via mean pooling or text-guided scaled dot-product attention, normalizes image and text branches independently, and ranks via inner product.
          </p>
          <div className="border-t border-[#E0E0E7] pt-3 font-mono text-xs tabular-nums text-[#686875] dark:border-[#24242C] dark:text-[#A1A1AA]">
            Projection dims: 64 → 32 · Sample: [{sampleProjected.map((v) => v.toFixed(2)).join(', ')}…]
          </div>
        </section>

        <section className="space-y-3 border border-[#E0E0E7] bg-white p-6 dark:border-[#24242C] dark:bg-[#131317]">
          <span className="font-mono text-xs text-[#9A6700] dark:text-[#F2B705]">03. Stage 2</span>
          <h2 className="font-['Outfit'] text-xl font-semibold text-[#111114] dark:text-[#F4F4F6]">
            Rerank &amp; Score Fusion
          </h2>
          <p className="text-sm leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
            Evaluates fine-grained semantic attribute alignment on top candidates and blends Stage 1 cosine similarity with Stage 2 rerank scores via tunable weight α.
          </p>
          <div className="border-t border-[#E0E0E7] pt-3 font-mono text-xs tabular-nums text-[#686875] dark:border-[#24242C] dark:text-[#A1A1AA]">
            Formula: (1 − α)·S1 + α·S2
          </div>
        </section>
      </div>

      {/* External FastAPI Bridge Configuration */}
      <section className="border border-[#E0E0E7] bg-white p-6 dark:border-[#24242C] dark:bg-[#131317]">
        <div className="max-w-2xl space-y-4">
          <div>
            <h2 className="font-['Outfit'] text-lg font-semibold text-[#111114] dark:text-[#F4F4F6]">
              External Inference Server Bridge (Optional)
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
              Leave blank to use the built-in TypeScript retrieval engine. If running the Python{' '}
              <code className="font-mono text-[#111114] dark:text-[#E4E4E7]">BGE-VL-large</code> FastAPI server on GPU hardware, supply its base URL below.
            </p>
          </div>

          <form onSubmit={handleSaveAndTest} className="flex flex-col gap-3 sm:flex-row">
            <label htmlFor="external-url-input" className="sr-only">
              External FastAPI inference server URL
            </label>
            <input
              id="external-url-input"
              type="url"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              placeholder="https://your-gpu-inference-host:8000"
              className="flex-1 border border-[#D4D4DC] bg-[#F6F6F8] px-3 py-2.5 font-mono text-xs text-[#111114] placeholder:text-[#7A7A88] focus:border-[#D99B00] focus:outline-none dark:border-[#2A2A33] dark:bg-[#0A0A0C] dark:text-[#F4F4F6] dark:placeholder:text-[#71717A] dark:focus:border-[#F2B705]"
            />
            <button
              type="submit"
              className="whitespace-nowrap rounded-md bg-[#F2B705] px-4 py-2.5 text-xs font-semibold text-[#0A0A0C] transition-colors hover:bg-[#E5AC04] dark:hover:bg-[#FACC15]"
            >
              Save Endpoint
            </button>
          </form>

          {probeStatus !== 'idle' && (
            <div className="flex items-center gap-2 text-xs">
              {probeStatus === 'ok' ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-[#15803D] dark:text-[#4ADE80]" aria-hidden="true" />
              ) : (
                <AlertCircle className="h-4 w-4 shrink-0 text-[#DC2626] dark:text-[#FCA5A5]" aria-hidden="true" />
              )}
              <span
                className={
                  probeStatus === 'error'
                    ? 'text-[#DC2626] dark:text-[#FCA5A5]'
                    : 'text-[#4B4B57] dark:text-[#D4D4D8]'
                }
              >
                {probeMessage}
              </span>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
