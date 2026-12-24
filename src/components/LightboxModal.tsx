import { useEffect } from 'react';
import { X } from 'lucide-react';
import type { GalleryAsset, RankedMatch } from '../core/types';
import { AssetVisual } from './AssetVisual';
import { canBeReference, type ReferenceSlot } from '../core/references';

interface LightboxModalProps {
  asset: GalleryAsset | null;
  match?: RankedMatch | null;
  referenceIds: string[];
  onClose: () => void;
  onAssignReference: (asset: GalleryAsset, slot: ReferenceSlot) => void;
}

function ScoreBar({ label, value }: { label: string; value: number }) {
  const clamped = Math.max(0, Math.min(1, (value + 0.1) / 1.1));
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-xs">
        <span className="text-[#686875] dark:text-[#9CA3AF]">{label}</span>
        <span className="font-mono tabular-nums text-[#111114] dark:text-[#F4F4F6]">{value.toFixed(3)}</span>
      </div>
      <div className="h-1 w-full bg-[#E0E0E7] dark:bg-[#24242C]">
        <div
          className="h-full origin-left bg-[#D99B00] transition-transform duration-200 dark:bg-[#F2B705]"
          style={{ width: `${Math.round(clamped * 100)}%` }}
        />
      </div>
    </div>
  );
}

export function LightboxModal({
  asset,
  match,
  referenceIds,
  onClose,
  onAssignReference,
}: LightboxModalProps) {
  useEffect(() => {
    if (!asset) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [asset, onClose]);

  if (!asset) return null;

  const isSlot1 = referenceIds[0] === asset.id;
  const isSlot2 = referenceIds[1] === asset.id;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Inspect ${asset.title}`}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs md:p-8 dark:bg-black/85"
      onClick={onClose}
    >
      <div
        className="grid max-h-[90vh] w-full max-w-5xl grid-cols-1 overflow-y-auto border border-[#D4D4DC] bg-white lg:grid-cols-12 dark:border-[#27272F] dark:bg-[#131317]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* High-Resolution Frame */}
        <div className="flex items-center justify-center bg-[#ECECF0] p-4 lg:col-span-7 lg:p-6 dark:bg-[#0A0A0C]">
          <AssetVisual asset={asset} priority className="aspect-[4/3] w-full" />
        </div>

        {/* Archival Specs & Score Fusion Breakdown */}
        <div className="flex flex-col justify-between border-t border-[#E0E0E7] p-6 lg:col-span-5 lg:border-t-0 lg:border-l dark:border-[#24242C]">
          <div className="space-y-6">
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="text-xs text-[#686875] dark:text-[#9CA3AF]">
                  {asset.collection} <span aria-hidden="true">·</span> {asset.year}
                </p>
                <h2 className="mt-1 font-['Outfit'] text-2xl font-semibold tracking-tight text-[#111114] dark:text-[#F4F4F6]">
                  {asset.title}
                </h2>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close inspector"
                className="flex h-10 w-10 shrink-0 items-center justify-center border border-[#D4D4DC] text-[#4B4B57] transition-colors hover:border-[#9A6700] hover:text-[#111114] focus-visible:outline-2 focus-visible:outline-[#F2B705] dark:border-[#2A2A33] dark:text-[#D4D4D8] dark:hover:border-[#F2B705] dark:hover:text-[#F2B705]"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            {match && (
              <div className="space-y-3 border-t border-[#E0E0E7] pt-4 dark:border-[#24242C]">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-[#111114] dark:text-[#F4F4F6]">Score Fusion Breakdown</span>
                  <span className="font-mono tabular-nums text-[#9A6700] dark:text-[#F2B705]">
                    Rank #{String(match.rank).padStart(2, '0')}
                  </span>
                </div>
                <ScoreBar label="Final Fused Score" value={match.fusedScore} />
                <ScoreBar label="Stage 1 Cosine Similarity" value={match.stage1Score} />
                <ScoreBar label="Stage 2 Rerank Score" value={match.stage2Score} />
                <div className="grid grid-cols-2 gap-4 pt-1 text-xs">
                  <div>
                    <span className="block text-[#686875] dark:text-[#9CA3AF]">Visual Affinity</span>
                    <span className="font-mono tabular-nums text-[#111114] dark:text-[#F4F4F6]">
                      {match.visualAffinity.toFixed(3)}
                    </span>
                  </div>
                  <div>
                    <span className="block text-[#686875] dark:text-[#9CA3AF]">Text Alignment</span>
                    <span className="font-mono tabular-nums text-[#111114] dark:text-[#F4F4F6]">
                      {match.textAlignment.toFixed(3)}
                    </span>
                  </div>
                </div>
              </div>
            )}

            <dl className="divide-y divide-[#E0E0E7] border-t border-[#E0E0E7] text-xs dark:divide-[#24242C] dark:border-[#24242C]">
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-[#686875] dark:text-[#9CA3AF]">Medium</dt>
                <dd className="text-right text-[#111114] dark:text-[#F4F4F6]">{asset.medium}</dd>
              </div>
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-[#686875] dark:text-[#9CA3AF]">Dimensions</dt>
                <dd className="font-mono tabular-nums text-[#111114] dark:text-[#F4F4F6]">{asset.dimensions}</dd>
              </div>
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-[#686875] dark:text-[#9CA3AF]">Lighting</dt>
                <dd className="text-right text-[#111114] dark:text-[#F4F4F6]">{asset.lighting}</dd>
              </div>
              <div className="flex justify-between gap-4 py-2.5">
                <dt className="text-[#686875] dark:text-[#9CA3AF]">Palette</dt>
                <dd className="text-right text-[#111114] dark:text-[#F4F4F6]">{asset.palette}</dd>
              </div>
              <div className="py-2.5">
                <dt className="text-[#686875] dark:text-[#9CA3AF]">Indexed Descriptors</dt>
                <dd className="mt-1 text-[#4B4B57] dark:text-[#D4D4D8]">{asset.tags.join(' · ')}</dd>
              </div>
            </dl>
          </div>

          {canBeReference(asset) ? (
            <div className="mt-6 flex flex-wrap gap-3 border-t border-[#E0E0E7] pt-4 dark:border-[#24242C]">
              <button
                type="button"
                onClick={() => {
                  onAssignReference(asset, 0);
                  onClose();
                }}
                className="flex-1 whitespace-nowrap rounded-md bg-[#F2B705] px-4 py-2.5 text-xs font-semibold text-[#0A0A0C] transition-colors hover:bg-[#E5AC04] focus-visible:outline-2 focus-visible:outline-[#F2B705] dark:hover:bg-[#FACC15]"
              >
                {isSlot1 ? 'Active in Slot 1' : 'Use as Reference 1'}
              </button>
              <button
                type="button"
                onClick={() => {
                  onAssignReference(asset, 1);
                  onClose();
                }}
                className="flex-1 whitespace-nowrap rounded-md border border-[#D4D4DC] bg-[#ECECF0] px-4 py-2.5 text-xs font-medium text-[#111114] transition-colors hover:border-[#9A6700] focus-visible:outline-2 focus-visible:outline-[#F2B705] dark:border-[#2F2F38] dark:bg-[#1B1B21] dark:text-[#F4F4F6] dark:hover:border-[#F2B705]"
              >
                {isSlot2 ? 'Active in Slot 2' : 'Use as Reference 2'}
              </button>
            </div>
          ) : (
            <p className="mt-6 border-t border-[#E0E0E7] pt-4 text-xs text-[#686875] dark:border-[#24242C] dark:text-[#9CA3AF]">
              This is a drawing, not a photo, so it cannot be used as a reference.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
