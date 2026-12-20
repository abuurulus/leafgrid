import React, { useMemo, useState } from 'react';
import {
  Camera,
  CheckCircle2,
  ChevronRight,
  CloudRain,
  Crop,
  FileText,
  FlaskConical,
  Leaf,
  Pill,
  ShieldAlert,
  ShieldCheck,
  Sprout,
  Stethoscope,
} from 'lucide-react';
import { CROPS, getCropById, getDiseaseById } from '../data/taxonomy';
import { getTreatmentPlan } from '../data/treatments';
import { getPathogenAccent, HERO_CROP_IMAGES } from '../data/plantixMedia';
import {
  CapturedLeafSample,
  confidenceToLikelihoodTier,
  isLimitedCoverageCrop,
  JOURNAL_DEFECT_LABELS,
  LIKELIHOOD_LABELS,
  MODEL_TRAINED_CLASS_COUNTS,
} from '../utils/datasetLogic';
import {
  isSprayableChemicalAction,
  parseDosageRateString,
  SprayPresetPrefill,
} from '../data/sprayCalculator';

interface PlantixDiagnosisCardProps {
  sample: CapturedLeafSample | null;
  onConfirmDiagnosis: (sampleId: string) => void;
  onReassignSample: (sampleId: string, cropId: string, diseaseId: string) => void;
  onCropFrontLeaf: (sample: CapturedLeafSample) => void;
  onOpenFolder: (cropId: string, diseaseId: string) => void;
  onTriggerCapture?: () => void;
  onCalculateSprayMix?: (prefill: SprayPresetPrefill) => void;
  isCropping?: boolean;
}

export const PlantixDiagnosisCard: React.FC<PlantixDiagnosisCardProps> = ({
  sample,
  onConfirmDiagnosis,
  onReassignSample,
  onCropFrontLeaf,
  onOpenFolder,
  onTriggerCapture,
  onCalculateSprayMix,
  isCropping = false,
}) => {
  const [showRoiBox, setShowRoiBox] = useState(true);
  const [showReassign, setShowReassign] = useState(false);

  const crop = useMemo(() => (sample ? getCropById(sample.cropId) : undefined), [sample]);
  const disease = useMemo(
    () => (sample ? getDiseaseById(sample.cropId, sample.diseaseId) : undefined),
    [sample]
  );

  const treatment = useMemo(() => {
    if (!sample) return null;
    return sample.treatmentPlan ?? getTreatmentPlan(sample.cropId, sample.diseaseId);
  }, [sample]);

  if (!sample || !treatment) {
    return (
      <div
        className="border border-[#E5E7EB] bg-white rounded-2xl overflow-hidden"
        data-testid="diagnosis-empty-state"
      >
        <div className="grid grid-cols-1 md:grid-cols-12">
          <div className="md:col-span-7 p-6 sm:p-8 flex flex-col justify-between space-y-6">
            <div className="space-y-2.5">
              <div className="text-xs font-semibold text-[#006C61]">
                Instant Crop Diagnosis
              </div>
              <h2 className="text-2xl font-bold text-[#1E1F1F] leading-tight text-balance">
                Heal your crop in three simple steps
              </h2>
              <p className="text-sm text-[#5F6368] leading-relaxed">
                Snap a close-up leaf photo or drop a Google Drive folder to get an instant diagnosis, likelihood score, and organic or chemical treatment plan.
              </p>
            </div>

            {/* Signature Plantix 3-Step Visual Flow */}
            <div className="grid grid-cols-3 gap-3 items-center py-2">
              <div className="flex flex-col items-center text-center gap-2">
                <div className="h-12 w-12 rounded-2xl bg-[#E6EEFB] text-[#0158DA] flex items-center justify-center">
                  <Camera className="h-5 w-5" aria-hidden="true" />
                </div>
                <span className="text-xs font-semibold text-[#1E1F1F]">Take a picture</span>
              </div>

              <div className="flex flex-col items-center text-center gap-2 relative">
                <ChevronRight
                  className="h-4 w-4 text-[#0158DA] absolute -left-2.5 top-4 hidden sm:block"
                  aria-hidden="true"
                />
                <div className="h-12 w-12 rounded-2xl bg-[#E6EEFB] text-[#0158DA] flex items-center justify-center">
                  <FileText className="h-5 w-5" aria-hidden="true" />
                </div>
                <span className="text-xs font-semibold text-[#1E1F1F]">See diagnosis</span>
                <ChevronRight
                  className="h-4 w-4 text-[#0158DA] absolute -right-2.5 top-4 hidden sm:block"
                  aria-hidden="true"
                />
              </div>

              <div className="flex flex-col items-center text-center gap-2">
                <div className="h-12 w-12 rounded-2xl bg-[#F3F8F7] text-[#006C61] flex items-center justify-center">
                  <Pill className="h-5 w-5" aria-hidden="true" />
                </div>
                <span className="text-xs font-semibold text-[#1E1F1F]">Get medicine</span>
              </div>
            </div>

            {onTriggerCapture && (
              <div>
                <button
                  type="button"
                  onClick={onTriggerCapture}
                  className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#0158DA] px-5 py-3 text-sm font-semibold text-white hover:bg-[#0146B0] transition-colors w-full sm:w-auto min-h-[44px]"
                >
                  <Camera className="h-4 w-4" aria-hidden="true" />
                  <span>Take a picture</span>
                </button>
              </div>
            )}
          </div>

          <div className="md:col-span-5 relative min-h-[210px] bg-[#F3F8F7]">
            <img
              src={HERO_CROP_IMAGES.healthyRice}
              alt="Healthy sunlit paddy rice crop field"
              className="h-full w-full object-cover"
            />
            <div className="absolute bottom-3 left-3 right-3 rounded-xl bg-white/95 backdrop-blur-sm p-3 border border-[#E5E7EB]">
              <div className="text-[11px] font-semibold text-[#006C61]">Ready to inspect</div>
              <div className="text-xs font-bold text-[#1E1F1F] mt-0.5">
                36 crops · 139 trained disease classes
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  const isHealthy = disease?.pathogenType === 'healthy' || sample.diseaseId === 'healthy';
  const severityPct =
    typeof sample.severityPct === 'number'
      ? sample.severityPct
      : isHealthy
        ? 0
        : Math.max(8, Math.min(82, Math.round((100 - sample.confidence) * 0.8 + 18)));

  const severityLabel =
    isHealthy || severityPct <= 4
      ? 'Healthy Foliage'
      : severityPct < 22
        ? 'Early Stage'
        : severityPct < 45
          ? 'Moderate Spread'
          : 'Severe Infection';

  const likelihoodTier =
    sample.likelihood ?? confidenceToLikelihoodTier(sample.confidence, true);
  const likelihoodText = LIKELIHOOD_LABELS[likelihoodTier];
  const pathogenMeta = getPathogenAccent(disease?.pathogenType ?? 'fungal');
  const manualCrop = getCropById(sample.cropId) ?? CROPS[0];
  const limitedCrop = isLimitedCoverageCrop(sample.cropId);
  const trainedClassCount = MODEL_TRAINED_CLASS_COUNTS[sample.cropId];
  const totalTaxonomyClasses = manualCrop.classes.length;
  const showUncertaintyWarning =
    !sample.verifiedByUser && (limitedCrop || sample.confidence < 72);

  return (
    <article
      className="border border-[#E5E7EB] bg-white rounded-2xl overflow-hidden"
      data-testid="plantix-diagnosis-card"
    >
      {/* Top 2-Column Plantix Disease Detail Layout */}
      <div className="p-5 sm:p-6 grid grid-cols-1 md:grid-cols-12 gap-6 items-start">
        {/* Left Sidebar: Photo + In a Nutshell + Actions */}
        <div className="md:col-span-5 space-y-4">
          <div className="relative h-56 w-full rounded-xl overflow-hidden bg-[#1E1F1F] flex items-center justify-center">
            <div className="relative inline-block max-h-full max-w-full">
              <img
                src={sample.dataUrl}
                alt={`${crop?.label ?? sample.cropId} — ${disease?.label ?? sample.diseaseId}`}
                referrerPolicy="no-referrer"
                className="max-h-56 w-auto max-w-full block"
              />
              {sample.subjectBox && showRoiBox && (
                <div
                  title="Isolated foreground leaf ROI"
                  className="pointer-events-none absolute border-2 border-[#00D1B2] bg-[#00D1B2]/10"
                  style={{
                    top: `${sample.subjectBox.ymin / 10}%`,
                    left: `${sample.subjectBox.xmin / 10}%`,
                    width: `${(sample.subjectBox.xmax - sample.subjectBox.xmin) / 10}%`,
                    height: `${(sample.subjectBox.ymax - sample.subjectBox.ymin) / 10}%`,
                  }}
                />
              )}
            </div>
            <div className="absolute bottom-2.5 left-2.5 rounded-md bg-white/95 px-2 py-0.5 text-[11px] font-semibold text-[#1E1F1F]">
              {crop?.label ?? sample.cropId}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            {sample.subjectBox ? (
              <button
                type="button"
                onClick={() => setShowRoiBox((v) => !v)}
                className="font-medium text-[#5F6368] hover:text-[#1E1F1F]"
              >
                {showRoiBox ? 'Hide leaf box' : 'Show leaf box'}
              </button>
            ) : (
              <span className="text-[#5F6368]">Full leaf frame</span>
            )}
            {sample.subjectBox && (
              <button
                type="button"
                disabled={isCropping}
                onClick={() => onCropFrontLeaf(sample)}
                className="inline-flex items-center gap-1 rounded-md border border-[#006C61] bg-white px-2.5 py-1 text-[11px] font-semibold text-[#006C61] hover:bg-[#F3F8F7] disabled:opacity-50"
              >
                <Crop className="h-3 w-3" aria-hidden="true" />
                <span>{isCropping ? 'Cropping…' : 'Crop Front Leaf'}</span>
              </button>
            )}
          </div>

          {/* Plantix "In a Nutshell" Card */}
          <div className="rounded-xl bg-[#F3F8F7] p-4 space-y-2">
            <h3 className="text-xs font-bold text-[#006C61]">In a Nutshell</h3>
            <ul className="space-y-1.5 text-xs text-[#1E1F1F] leading-relaxed list-disc list-inside">
              {treatment.symptoms.slice(0, 3).map((line, i) => (
                <li key={i}>{line}</li>
              ))}
            </ul>
          </div>

          {/* Verification & Folder Links */}
          <div className="space-y-2 pt-1">
            {sample.verifiedByUser ? (
              <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#006C61]">
                <ShieldCheck className="h-4 w-4" aria-hidden="true" />
                <span>Diagnosis confirmed</span>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => onConfirmDiagnosis(sample.id)}
                className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-[#0158DA] px-4 py-2.5 text-xs font-semibold text-white hover:bg-[#0146B0] transition-colors min-h-[40px]"
              >
                <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Confirm Diagnosis</span>
              </button>
            )}
            <div className="flex items-center justify-between gap-2 text-xs">
              <button
                type="button"
                onClick={() => setShowReassign((v) => !v)}
                className="font-medium text-[#5F6368] hover:text-[#1E1F1F] py-1"
              >
                {showReassign ? 'Hide selector' : 'Wrong crop or disease?'}
              </button>
              <button
                type="button"
                onClick={() => onOpenFolder(sample.cropId, sample.diseaseId)}
                className="font-semibold text-[#006C61] hover:underline py-1 whitespace-nowrap"
              >
                Open folder →
              </button>
            </div>
          </div>
        </div>

        {/* Right Main Column: Title + Likelihood + Symptoms + Signature Ice-Blue Recommendations + Cause + Prevention */}
        <div className="md:col-span-7 space-y-5 min-w-0">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2 text-xs text-[#5F6368]">
              <span className="font-semibold" style={{ color: pathogenMeta.fg }}>
                {pathogenMeta.label}
              </span>
              <span aria-hidden="true">·</span>
              <span className="italic">{crop?.scientificName}</span>
            </div>
            <h2
              className="text-2xl font-bold text-[#1E1F1F] leading-tight"
              data-testid="diagnosed-headline"
            >
              {crop?.label ?? sample.cropId} — {disease?.label ?? sample.diseaseId}
            </h2>
            {disease?.causalAgent && disease.causalAgent !== 'None' && (
              <p className="text-xs italic text-[#5F6368]">{disease.causalAgent}</p>
            )}
          </div>

          {/* Plantix 5-Level Likelihood + Severity Row */}
          <div className="grid grid-cols-2 gap-4 py-3 border-y border-[#E5E7EB]">
            <div>
              <div className="text-[11px] font-medium text-[#5F6368]">Diagnosis Likelihood</div>
              <div
                className={`text-base font-bold mt-0.5 tabular-nums ${
                  likelihoodTier === 'very_likely' || likelihoodTier === 'likely'
                    ? 'text-[#006C61]'
                    : likelihoodTier === 'possible'
                      ? 'text-[#B45309]'
                      : 'text-[#9B2C2C]'
                }`}
              >
                {likelihoodText} ({sample.confidence}%)
              </div>
              <div className="font-mono text-[11px] text-[#5F6368] tabular-nums">
                Crop {sample.speciesConfidence ?? sample.confidence}% · Disease {sample.diseaseConfidence ?? sample.confidence}%
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-medium text-[#5F6368]">Leaf Severity</span>
                <span className="font-mono font-semibold text-[#1E1F1F] tabular-nums">
                  {severityPct}%
                </span>
              </div>
              <div className="h-2 w-full rounded-full bg-[#ECEEEF] overflow-hidden">
                <div
                  className={`h-full transition-all duration-300 ${
                    isHealthy || severityPct <= 4
                      ? 'bg-[#006C61]'
                      : severityPct < 25
                        ? 'bg-amber-500'
                        : 'bg-rose-600'
                  }`}
                  style={{ width: `${Math.max(4, severityPct)}%` }}
                />
              </div>
              <div className="text-[11px] font-semibold text-[#1E1F1F]">{severityLabel}</div>
            </div>
          </div>

          {/* Honest Uncertainty / Limited Training Coverage Caution */}
          {showUncertaintyWarning && (
            <div
              className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs text-amber-950"
              data-testid="diagnosis-uncertainty-banner"
            >
              <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5 text-amber-700" aria-hidden="true" />
              <div className="space-y-0.5 leading-relaxed">
                <div className="font-semibold">
                  {limitedCrop
                    ? `Limited model coverage for ${crop?.label ?? sample.cropId} (${trainedClassCount}/${totalTaxonomyClasses} classes trained)`
                    : 'Uncertain match — confirm visually before spraying'}
                </div>
                <p className="text-amber-900">
                  {limitedCrop
                    ? 'Other diseases for this crop are not yet trained locally. Compare symptoms carefully below or reassign manually before treatment.'
                    : 'Confidence is moderate/low on this field photo. Compare top look-alike candidates below or retake closer in even light before applying chemicals.'}
                </p>
              </div>
            </div>
          )}

          {/* Journal Quality Note */}
          {sample.journalAudit?.status === 'needs_cleanup' && !sample.verifiedByUser && (
            <div className="flex items-start gap-2 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-900">
              <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>
                Dataset note: {sample.journalAudit.issues.map((c) => JOURNAL_DEFECT_LABELS[c]).join(', ')}
              </span>
            </div>
          )}

          {/* Symptoms */}
          <section className="space-y-1.5">
            <h3 className="text-sm font-bold text-[#1E1F1F] inline-flex items-center gap-1.5">
              <Stethoscope className="h-4 w-4 text-[#006C61]" aria-hidden="true" />
              <span>Symptoms</span>
            </h3>
            <p className="text-sm text-[#3C4043] leading-relaxed">{treatment.summary}</p>
            <p className="text-xs text-[#5F6368] leading-relaxed">
              <Leaf className="h-3.5 w-3.5 text-[#006C61] inline mr-1 -mt-0.5" aria-hidden="true" />
              {sample.morphologicalFeatures}
            </p>
          </section>

          {/* Signature Plantix Soft Ice-Blue Recommendations Panel (Organic + Chemical visibly stacked!) */}
          <section className="rounded-2xl bg-[#E6EEFB] p-5 space-y-4">
            <h3 className="text-base font-bold text-[#0158DA]">Recommendations</h3>

            <div className="space-y-2">
              <h4 className="text-xs font-bold text-[#1E1F1F] inline-flex items-center gap-1.5">
                <Sprout className="h-4 w-4 text-[#006C61]" aria-hidden="true" />
                <span>Organic Control</span>
              </h4>
              <ol className="space-y-1.5 text-xs sm:text-sm text-[#1E1F1F] leading-relaxed list-decimal list-inside">
                {treatment.organicControl.map((step, i) => (
                  <li key={i}>{step}</li>
                ))}
              </ol>
            </div>

            <div className="space-y-2 pt-3 border-t border-[#C9DCF7]">
              <h4 className="text-xs font-bold text-[#1E1F1F] inline-flex items-center gap-1.5">
                <FlaskConical className="h-4 w-4 text-[#0158DA]" aria-hidden="true" />
                <span>Chemical Control</span>
              </h4>
              {treatment.chemicalControl.length === 0 ? (
                <p className="text-xs sm:text-sm text-[#3C4043] leading-relaxed">
                  No chemical spray is recommended for this condition. Follow the organic and preventive field measures below.
                </p>
              ) : (
                <div className="divide-y divide-[#C9DCF7]">
                  {treatment.chemicalControl.map((chem, idx) => (
                    <div key={idx} className="py-2.5 first:pt-0 last:pb-0 space-y-1 text-xs">
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <span className="font-bold text-[#1E1F1F]">{chem.activeIngredient}</span>
                        <span className="font-mono font-semibold text-[#0158DA] tabular-nums">
                          {chem.dosagePerLiter}
                          {chem.phiDays > 0 ? ` · PHI ${chem.phiDays}d` : ''}
                        </span>
                      </div>
                      <p className="text-[#3C4043] leading-relaxed">{chem.notes}</p>
                      {onCalculateSprayMix &&
                        sample.diseaseId !== 'healthy' &&
                        isSprayableChemicalAction(chem.activeIngredient) && (
                        <button
                          type="button"
                          onClick={() => {
                            const parsed = parseDosageRateString(chem.dosagePerLiter);
                            onCalculateSprayMix({
                              productName: chem.activeIngredient,
                              dosePerLiter: parsed.dosePerLiter,
                              doseUnit: parsed.unit,
                              phiDays: chem.phiDays,
                              cropLabel: crop?.label ?? sample.cropId,
                            });
                          }}
                          className="inline-flex items-center gap-1 text-[11px] font-semibold text-[#0158DA] hover:underline pt-0.5"
                        >
                          <span>Mix spray tank &amp; PHI date →</span>
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>

          {/* What caused it? */}
          <section className="space-y-1.5">
            <h3 className="text-sm font-bold text-[#1E1F1F] inline-flex items-center gap-1.5">
              <CloudRain className="h-4 w-4 text-[#0158DA]" aria-hidden="true" />
              <span>What caused it?</span>
            </h3>
            <p className="text-xs sm:text-sm text-[#3C4043] leading-relaxed">
              {treatment.favorableWeather}
            </p>
          </section>

          {/* Preventive Measures */}
          <section className="space-y-1.5">
            <h3 className="text-sm font-bold text-[#1E1F1F] inline-flex items-center gap-1.5">
              <ShieldCheck className="h-4 w-4 text-[#006C61]" aria-hidden="true" />
              <span>Preventive Measures</span>
            </h3>
            <ul className="space-y-1.5 text-xs sm:text-sm text-[#3C4043] leading-relaxed list-disc list-inside">
              {treatment.prevention.map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </section>
        </div>
      </div>

      {/* Look-Alike Differential Matches & Manual Correction */}
      {(showReassign || sample.topCandidates.length > 1) && (
        <div className="px-5 sm:px-6 py-4 border-t border-[#E5E7EB] bg-[#FAFAFB] space-y-3">
          {sample.topCandidates.length > 1 && (
            <div className="space-y-2">
              <div className="text-xs font-semibold text-[#5F6368]">
                Compare possible look-alike matches
              </div>
              <div className="flex flex-wrap gap-2">
                {sample.topCandidates.map((cand, idx) => {
                  const isCurrent =
                    cand.cropId === sample.cropId && cand.diseaseId === sample.diseaseId;
                  const candCrop = getCropById(cand.cropId);
                  const candDisease = getDiseaseById(cand.cropId, cand.diseaseId);
                  const candTier = LIKELIHOOD_LABELS[confidenceToLikelihoodTier(cand.confidence, true)];
                  return (
                    <button
                      key={`${cand.cropId}_${cand.diseaseId}_${idx}`}
                      type="button"
                      onClick={() => onReassignSample(sample.id, cand.cropId, cand.diseaseId)}
                      className={`rounded-lg border px-3 py-2 text-xs font-medium transition-colors min-h-[38px] ${
                        isCurrent
                          ? 'border-[#006C61] bg-[#F3F8F7] text-[#006C61] font-semibold'
                          : 'border-[#E5E7EB] bg-white text-[#1E1F1F] hover:bg-[#F5F6F7]'
                      }`}
                    >
                      <span>
                        {candCrop?.label ?? cand.cropId} · {candDisease?.label ?? cand.diseaseId}
                      </span>
                      <span className="mx-1.5 text-[#9AA0A6]">·</span>
                      <span className="font-mono tabular-nums">
                        {candTier} ({Math.round(cand.confidence)}%)
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {showReassign && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
              <div>
                <label htmlFor="diag-crop-select" className="block text-[11px] font-medium text-[#5F6368] mb-1">
                  Correct Crop Species
                </label>
                <select
                  id="diag-crop-select"
                  value={sample.cropId}
                  onChange={(e) => {
                    const next = getCropById(e.target.value);
                    const nextDis = next?.classes[0]?.id ?? 'healthy';
                    onReassignSample(sample.id, e.target.value, nextDis);
                  }}
                  className="w-full h-10 rounded-lg border border-[#D1D5DB] bg-white px-3 text-xs text-[#1E1F1F]"
                >
                  {CROPS.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.label} ({c.scientificName})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="diag-disease-select" className="block text-[11px] font-medium text-[#5F6368] mb-1">
                  Correct Disease Class
                </label>
                <select
                  id="diag-disease-select"
                  value={sample.diseaseId}
                  onChange={(e) => onReassignSample(sample.id, sample.cropId, e.target.value)}
                  className="w-full h-10 rounded-lg border border-[#D1D5DB] bg-white px-3 text-xs text-[#1E1F1F]"
                >
                  {manualCrop.classes.map((cls) => (
                    <option key={cls.id} value={cls.id}>
                      {cls.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}
        </div>
      )}
    </article>
  );
};
