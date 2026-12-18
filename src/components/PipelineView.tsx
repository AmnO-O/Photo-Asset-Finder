import type { GalleryAsset } from '../core/types';
import { projectPooler } from '../core/retrieval';

interface PipelineViewProps {
  gallery: GalleryAsset[];
}

export function PipelineView({ gallery }: PipelineViewProps) {
  const samplePlate = gallery[0];
  const sampleProjected = samplePlate ? projectPooler(samplePlate.poolerOutput).slice(0, 8) : [];

  return (
    <div className="mx-auto max-w-[1440px] space-y-8 px-6 py-8">
      <div className="border-b border-[#E0E0E7] pb-6 dark:border-[#24242C]">
        <h1 className="font-['Outfit'] text-3xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
          Retrieve → Rerank → Score Fusion Architecture
        </h1>
        <p className="mt-1.5 max-w-2xl text-sm text-[#686875] dark:text-[#9CA3AF]">
          Inspection of the three-stage Composed Image Retrieval pipeline powered by BGE-VL on Hugging Face Space.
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
            Encodes gallery images once into pre-projection{' '}
            <code className="font-mono text-xs text-[#111114] dark:text-[#E4E4E7]">pooler_output</code> vectors. Fine-tuning the projection head only re-projects cached vectors on the fly.
          </p>
          <div className="border-t border-[#E0E0E7] pt-3 font-mono text-xs tabular-nums text-[#686875] dark:border-[#24242C] dark:text-[#A1A1AA]">
            Cached images: {gallery.length} · Pooler dim: {samplePlate?.poolerOutput.length ?? 64}
          </div>
        </section>

        <section className="space-y-3 border border-[#E0E0E7] bg-white p-6 dark:border-[#24242C] dark:bg-[#131317]">
          <span className="font-mono text-xs text-[#9A6700] dark:text-[#F2B705]">02. Stage 1</span>
          <h2 className="font-['Outfit'] text-xl font-semibold text-[#111114] dark:text-[#F4F4F6]">
            Multi-Image Fusion &amp; Search
          </h2>
          <p className="text-sm leading-relaxed text-[#686875] dark:text-[#9CA3AF]">
            Fuses 1–2 reference images via mean pooling or text-guided scaled dot-product attention, normalizes image and text branches independently, and ranks via inner product.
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
    </div>
  );
}
