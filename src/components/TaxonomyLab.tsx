import React, { useEffect, useMemo, useState } from 'react';
import {
  ArrowLeft,
  Calendar,
  Camera,
  CheckCircle2,
  ChevronRight,
  CloudRain,
  Database,
  Droplets,
  ExternalLink,
  FlaskConical,
  Globe,
  Image as ImageIcon,
  Info,
  Layers,
  Loader2,
  Search,
  ShieldCheck,
  Sprout,
  Sun,
  Thermometer,
  Users,
  XCircle,
} from 'lucide-react';
import { CROPS, CropDef, DiseaseClassDef, getCropById } from '../data/taxonomy';
import { getCropProfile } from '../data/cropProfiles';
import {
  getCropEmoji,
  getCropHeroPhoto,
  getDiseaseReferencePhoto,
  getPathogenAccent,
  hasExactDiseasePhoto,
} from '../data/plantixMedia';
import { getOpenDatasetsForCrop } from '../data/openDatasets';
import { getTreatmentPlan } from '../data/treatments';
import { VERIFIED_WEB_BENCHMARK_CORPUS } from '../data/webBenchmarkCorpus';
import {
  BenchmarkCaseResult,
  BenchmarkComparisonRow,
  computeBenchmarkMetrics,
  computeComparisonSummary,
} from '../utils/datasetLogic';

type LibraryMode = 'diseases' | 'crops' | 'benchmark';

interface TaxonomyLabProps {
  initialMode?: 'diseases' | 'crops';
  initialCropId?: string | null;
  onDiagnoseCrop?: (cropId: string) => void;
}

interface FlatDiseaseItem {
  crop: CropDef;
  disease: DiseaseClassDef;
  key: string;
}

const PATHOGEN_OPTIONS: Array<{ value: string; label: string }> = [
  { value: 'all', label: 'All pathogens' },
  { value: 'fungal', label: 'Fungus' },
  { value: 'bacterial', label: 'Bacteria' },
  { value: 'viral', label: 'Virus' },
  { value: 'pest', label: 'Insect / Pest' },
  { value: 'abiotic', label: 'Deficiency' },
  { value: 'healthy', label: 'Healthy' },
];

export const TaxonomyLab: React.FC<TaxonomyLabProps> = ({
  initialMode = 'diseases',
  initialCropId = null,
  onDiagnoseCrop,
}) => {
  const [libraryMode, setLibraryMode] = useState<LibraryMode>(initialMode);
  const [searchQuery, setSearchQuery] = useState('');
  const [cropFilter, setCropFilter] = useState<string>('all');
  const [pathogenFilter, setPathogenFilter] = useState<string>('all');

  const [detailDisease, setDetailDisease] = useState<{ cropId: string; diseaseId: string } | null>(null);
  const [detailCropId, setDetailCropId] = useState<string | null>(initialCropId);

  useEffect(() => {
    setLibraryMode(initialMode);
    if (initialCropId) {
      setDetailCropId(initialCropId);
      setDetailDisease(null);
    }
  }, [initialMode, initialCropId]);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, [libraryMode, detailDisease, detailCropId]);

  // Web Verification & Wikimedia Commons lookup
  const [researchLoading, setResearchLoading] = useState(false);
  const [researchResult, setResearchResult] = useState<{
    title: string;
    summary: string;
    sources: Array<{ uri: string; title: string }>;
  } | null>(null);
  const [researchError, setResearchError] = useState<string | null>(null);

  const [webSearchLoading, setWebSearchLoading] = useState(false);
  const [webSearchResults, setWebSearchResults] = useState<{
    cropId: string;
    diseaseId: string;
    query: string;
    items: Array<{ title: string; imageUrl: string }>;
  } | null>(null);

  // Open Research Datasets & Benchmark state
  const [benchmarkCropId, setBenchmarkCropId] = useState<string>('rice');
  const [openDatasetLoading, setOpenDatasetLoading] = useState(false);
  const [openDatasetData, setOpenDatasetData] = useState<{
    cropId: string;
    sourceTitle: string;
    sourceUrl: string;
    classes: string[];
    totalRows?: number;
    message?: string;
    items: Array<{ label: string; diseaseId: string; imageUrl: string; title: string }>;
  } | null>(null);

  const [benchmarkInput, setBenchmarkInput] = useState('');
  const [benchmarkMode, setBenchmarkMode] = useState<'single' | 'compare'>('compare');
  const [benchmarkRunning, setBenchmarkRunning] = useState(false);
  const [benchmarkResults, setBenchmarkResults] = useState<BenchmarkCaseResult[]>([]);
  const [comparisonRows, setComparisonRows] = useState<BenchmarkComparisonRow[]>([]);
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null);

  const allDiseases = useMemo<FlatDiseaseItem[]>(() => {
    const items: FlatDiseaseItem[] = [];
    for (const crop of CROPS) {
      for (const disease of crop.classes) {
        items.push({ crop, disease, key: `${crop.id}::${disease.id}` });
      }
    }
    // Bubble diseases with exact reference photos first for an authentic visual grid
    return items.sort((a, b) => {
      const pa = hasExactDiseasePhoto(a.crop.id, a.disease.id) ? 1 : 0;
      const pb = hasExactDiseasePhoto(b.crop.id, b.disease.id) ? 1 : 0;
      return pb - pa;
    });
  }, []);

  const filteredDiseases = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return allDiseases.filter(({ crop, disease }) => {
      if (cropFilter !== 'all' && crop.id !== cropFilter) return false;
      if (pathogenFilter !== 'all' && disease.pathogenType !== pathogenFilter) return false;
      if (!q) return true;
      return (
        disease.label.toLowerCase().includes(q) ||
        disease.causalAgent.toLowerCase().includes(q) ||
        disease.visualMarkers.toLowerCase().includes(q) ||
        crop.label.toLowerCase().includes(q) ||
        crop.scientificName.toLowerCase().includes(q)
      );
    });
  }, [allDiseases, cropFilter, pathogenFilter, searchQuery]);

  const filteredCrops = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return CROPS.filter((c) => {
      if (!q) return true;
      return (
        c.label.toLowerCase().includes(q) ||
        c.scientificName.toLowerCase().includes(q) ||
        c.family.toLowerCase().includes(q)
      );
    });
  }, [searchQuery]);

  const openDatasets = useMemo(() => getOpenDatasetsForCrop(benchmarkCropId), [benchmarkCropId]);

  const handleResearchDisease = async (cropId: string, diseaseId: string, title: string) => {
    setResearchLoading(true);
    setResearchError(null);
    try {
      const res = await fetch('/api/research-disease', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cropId, diseaseId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Web lookup failed');
      setResearchResult({ title, summary: data.summary, sources: data.sources || [] });
    } catch (err) {
      setResearchError(err instanceof Error ? err.message : 'Lookup failed');
    } finally {
      setResearchLoading(false);
    }
  };

  const handleFetchWebSamples = async (cropId: string, diseaseId: string) => {
    setWebSearchLoading(true);
    setResearchError(null);
    try {
      const res = await fetch('/api/search-web-leaves', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cropId, diseaseId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Wikimedia search failed');
      setWebSearchResults({
        cropId,
        diseaseId,
        query: data.query,
        items: data.items || [],
      });
    } catch (err) {
      setResearchError(err instanceof Error ? err.message : 'Wikimedia search failed');
    } finally {
      setWebSearchLoading(false);
    }
  };

  const handleFetchOpenDataset = async (cropId: string, sourceId?: string) => {
    setOpenDatasetLoading(true);
    setResearchError(null);
    try {
      const res = await fetch('/api/open-datasets/fetch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cropId, sourceId, limit: 8 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Open dataset fetch failed');
      setOpenDatasetData({
        cropId: data.cropId,
        sourceTitle: data.activeSource?.title || cropId,
        sourceUrl: data.activeSource?.url || '',
        classes: data.classes || [],
        totalRows: data.totalRows,
        message: data.message,
        items: data.items || [],
      });
    } catch (err) {
      setResearchError(err instanceof Error ? err.message : 'Open dataset fetch failed');
    } finally {
      setOpenDatasetLoading(false);
    }
  };

  const handleLoadVerifiedCorpus = () => {
    const lines = VERIFIED_WEB_BENCHMARK_CORPUS.map(
      (item) => `${item.expectedCropId},${item.expectedDiseaseId},${item.imageUrl}`
    );
    setBenchmarkInput(lines.join('\n'));
  };

  const handleAppendWebCase = (cropId: string, diseaseId: string, imageUrl: string) => {
    const line = `${cropId},${diseaseId},${imageUrl}`;
    setBenchmarkInput((prev) => (prev.trim() ? `${prev.trim()}\n${line}` : line));
  };

  const handleRunBatchBenchmark = async (e: React.FormEvent) => {
    e.preventDefault();
    const lines = benchmarkInput.split('\n').map((l) => l.trim()).filter(Boolean);
    if (lines.length === 0) return;

    setBenchmarkRunning(true);
    setBenchmarkError(null);
    setBenchmarkResults([]);
    setComparisonRows([]);

    const singleResults: BenchmarkCaseResult[] = [];
    const compRows: BenchmarkComparisonRow[] = [];

    for (let i = 0; i < lines.length; i++) {
      const parts = lines[i].split(',').map((p) => p.trim());
      if (parts.length < 3) {
        setBenchmarkError(`Line ${i + 1} invalid. Use format: crop_id,disease_id,https://image-url`);
        continue;
      }
      const [expectedCropId, expectedDiseaseId, ...rest] = parts;
      const imageUrl = rest.join(',');

      try {
        if (benchmarkMode === 'compare') {
          const res = await fetch('/api/compare-url', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ imageUrl, scope: 'all_37' }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'HTTP error');
          const h = data.hierarchical;
          const b = data.baseline;
          compRows.push({
            caseId: `Case ${i + 1}`,
            expectedCropId,
            expectedDiseaseId,
            hierarchicalCropId: h.cropId,
            hierarchicalDiseaseId: h.diseaseId,
            hierarchicalConfidence: h.confidence,
            hierarchicalCropCorrect: h.cropId === expectedCropId,
            hierarchicalExactMatch: h.cropId === expectedCropId && h.diseaseId === expectedDiseaseId,
            hierarchicalLatencyMs: h.latencyMs || 0,
            baselineCropId: b.cropId,
            baselineDiseaseId: b.diseaseId,
            baselineConfidence: b.confidence,
            baselineCropCorrect: b.cropId === expectedCropId,
            baselineExactMatch: b.cropId === expectedCropId && b.diseaseId === expectedDiseaseId,
            baselineLatencyMs: b.latencyMs || 0,
          });
          setComparisonRows([...compRows]);
        } else {
          const res = await fetch('/api/benchmark-url', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ imageUrl, scope: 'all_37', mode: 'precision' }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || 'HTTP error');
          singleResults.push({
            caseId: `Case ${i + 1}`,
            expectedCropId,
            expectedDiseaseId,
            predictedCropId: data.cropId,
            predictedDiseaseId: data.diseaseId,
            cropCorrect: data.cropId === expectedCropId,
            diseaseCorrect: data.diseaseId === expectedDiseaseId,
            exactMatch: data.cropId === expectedCropId && data.diseaseId === expectedDiseaseId,
            confidence: data.confidence,
          });
          setBenchmarkResults([...singleResults]);
        }
      } catch (err) {
        setBenchmarkError(
          `Case ${i + 1} (${expectedCropId}/${expectedDiseaseId}) failed: ${
            err instanceof Error ? err.message : 'Network error'
          }`
        );
      }
    }
    setBenchmarkRunning(false);
  };

  const benchmarkMetrics = useMemo(() => computeBenchmarkMetrics(benchmarkResults), [benchmarkResults]);
  const comparisonSummary = useMemo(() => computeComparisonSummary(comparisonRows), [comparisonRows]);

  // ---------------------------------------------------------------------------
  // PLANTIX 2-COLUMN DISEASE DETAIL DRILL-DOWN
  // ---------------------------------------------------------------------------
  if (detailDisease) {
    const crop = getCropById(detailDisease.cropId) ?? CROPS[0];
    const disease =
      crop.classes.find((c) => c.id === detailDisease.diseaseId) ?? crop.classes[0];
    const plan = getTreatmentPlan(crop.id, disease.id);
    const refPhoto = getDiseaseReferencePhoto(crop.id, disease.id);
    const pathogen = getPathogenAccent(disease.pathogenType);

    return (
      <section className="mx-auto max-w-[1200px] px-4 sm:px-6 py-6 space-y-5">
        <div className="flex flex-wrap items-center gap-2 text-xs text-[#5F6368]">
          <button
            type="button"
            onClick={() => {
              setDetailDisease(null);
              setResearchResult(null);
              setWebSearchResults(null);
            }}
            className="inline-flex items-center gap-1 font-semibold text-[#006C61] hover:underline"
          >
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Back to Library</span>
          </button>
          <span aria-hidden="true">/</span>
          <span>Pests &amp; Diseases</span>
          <span aria-hidden="true">/</span>
          <span className="text-[#1E1F1F] font-medium">
            {crop.label} {disease.label}
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Sidebar */}
          <aside className="lg:col-span-4 space-y-4">
            <div className="bg-white border border-[#E5E7EB] rounded-2xl p-5 space-y-3">
              <div className="text-xs font-semibold" style={{ color: pathogen.fg }}>
                {pathogen.label}
              </div>
              <h1 className="text-2xl font-bold text-[#1E1F1F] leading-tight">
                {disease.label}
              </h1>
              <p className="text-xs italic text-[#5F6368]">{disease.causalAgent}</p>

              {/* Compact Heal your crop card */}
              <div className="mt-4 rounded-xl bg-[#F3F8F7] p-4 space-y-3">
                <div className="text-xs font-bold text-[#1E1F1F]">Heal your crop</div>
                <div className="flex items-center justify-between text-[11px] text-[#5F6368]">
                  <span>Take photo</span>
                  <ChevronRight className="h-3 w-3 text-[#0158DA]" aria-hidden="true" />
                  <span>Diagnosis</span>
                  <ChevronRight className="h-3 w-3 text-[#0158DA]" aria-hidden="true" />
                  <span>Treatment</span>
                </div>
                {onDiagnoseCrop && (
                  <button
                    type="button"
                    onClick={() => onDiagnoseCrop(crop.id)}
                    className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-[#0158DA] px-4 py-2.5 text-xs font-semibold text-white hover:bg-[#0146B0] min-h-[40px]"
                  >
                    <Camera className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Diagnose {crop.label}</span>
                  </button>
                )}
              </div>
            </div>

            <div className="bg-white border border-[#E5E7EB] rounded-2xl p-5 space-y-2.5">
              <h2 className="text-sm font-bold text-[#1E1F1F]">In a Nutshell</h2>
              <ul className="space-y-1.5 text-xs text-[#3C4043] leading-relaxed list-disc list-inside">
                {plan.symptoms.slice(0, 3).map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            </div>

            <div className="bg-white border border-[#E5E7EB] rounded-2xl p-5 space-y-2">
              <h2 className="text-sm font-bold text-[#1E1F1F]">Can be found in</h2>
              <button
                type="button"
                onClick={() => {
                  setDetailDisease(null);
                  setLibraryMode('crops');
                  setDetailCropId(crop.id);
                }}
                className="inline-flex items-center gap-2 rounded-lg bg-[#F5F6F7] px-3 py-2 text-xs font-semibold text-[#006C61] hover:bg-[#E6F4F1]"
              >
                <span aria-hidden="true">{getCropEmoji(crop.id)}</span>
                <span>{crop.label} Profile</span>
              </button>
            </div>
          </aside>

          {/* Right Main Content */}
          <div className="lg:col-span-8 space-y-5">
            <div className="relative rounded-2xl overflow-hidden border border-[#E5E7EB] bg-white">
              {refPhoto ? (
                <img
                  src={refPhoto}
                  alt={`${crop.label} ${disease.label}`}
                  className="w-full h-64 sm:h-80 object-cover"
                />
              ) : (
                <div
                  className="w-full h-56 sm:h-64 flex flex-col items-center justify-center gap-3 p-6 text-center"
                  style={{ backgroundColor: pathogen.bg }}
                >
                  <span className="text-5xl" aria-hidden="true">{getCropEmoji(crop.id)}</span>
                  <div className="text-sm font-bold" style={{ color: pathogen.fg }}>
                    {crop.label} · {disease.label}
                  </div>
                  <p className="text-xs text-[#5F6368] max-w-md">{disease.visualMarkers}</p>
                </div>
              )}
              <div className="absolute bottom-3 left-3 rounded-md bg-white/95 px-2.5 py-1 text-xs font-semibold text-[#1E1F1F]">
                {crop.label}
              </div>
            </div>

            <div className="bg-white border border-[#E5E7EB] rounded-2xl p-6 space-y-6">
              <section className="space-y-2">
                <h2 className="text-lg font-bold text-[#1E1F1F]">Symptoms</h2>
                <p className="text-sm text-[#3C4043] leading-relaxed">{disease.visualMarkers}</p>
                {(() => {
                  const norm = disease.visualMarkers.trim().toLowerCase();
                  const extras = plan.symptoms.filter(
                    (s) => s.trim().toLowerCase() !== norm
                  );
                  return extras.length > 0 ? (
                    <ul className="space-y-1.5 text-sm text-[#3C4043] list-disc list-inside pt-1">
                      {extras.map((s, i) => (
                        <li key={i}>{s}</li>
                      ))}
                    </ul>
                  ) : null;
                })()}
              </section>

              {/* Signature Plantix Soft Ice-Blue Recommendations Panel */}
              <section className="rounded-2xl bg-[#E6EEFB] p-6 space-y-5">
                <h2 className="text-lg font-bold text-[#0158DA]">Recommendations</h2>

                <div className="space-y-2">
                  <h3 className="text-sm font-bold text-[#1E1F1F] inline-flex items-center gap-1.5">
                    <Sprout className="h-4 w-4 text-[#006C61]" aria-hidden="true" />
                    <span>Organic Control</span>
                  </h3>
                  <ol className="space-y-2 text-sm text-[#1E1F1F] leading-relaxed list-decimal list-inside">
                    {plan.organicControl.map((step, i) => (
                      <li key={i}>{step}</li>
                    ))}
                  </ol>
                </div>

                <div className="space-y-2 pt-4 border-t border-[#C9DCF7]">
                  <h3 className="text-sm font-bold text-[#1E1F1F] inline-flex items-center gap-1.5">
                    <FlaskConical className="h-4 w-4 text-[#0158DA]" aria-hidden="true" />
                    <span>Chemical Control</span>
                  </h3>
                  {plan.chemicalControl.length === 0 ? (
                    <p className="text-sm text-[#3C4043]">
                      No chemical spray required — rely on biological and cultural management.
                    </p>
                  ) : (
                    <div className="divide-y divide-[#C9DCF7]">
                      {plan.chemicalControl.map((c, idx) => (
                        <div key={idx} className="py-2.5 first:pt-0 last:pb-0 space-y-0.5 text-sm">
                          <div className="flex flex-wrap items-baseline justify-between gap-2">
                            <strong className="text-[#1E1F1F]">{c.activeIngredient}</strong>
                            <span className="font-mono text-xs font-semibold text-[#0158DA] tabular-nums">
                              {c.dosagePerLiter}
                              {c.phiDays > 0 ? ` · PHI ${c.phiDays} days` : ''}
                            </span>
                          </div>
                          <p className="text-xs text-[#3C4043]">{c.notes}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </section>

              <section className="space-y-2">
                <h2 className="text-lg font-bold text-[#1E1F1F]">What caused it?</h2>
                <p className="text-sm text-[#3C4043] leading-relaxed">{plan.favorableWeather}</p>
              </section>

              <section className="space-y-2">
                <h2 className="text-lg font-bold text-[#1E1F1F]">Preventive Measures</h2>
                <ul className="space-y-1.5 text-sm text-[#3C4043] list-disc list-inside">
                  {plan.prevention.map((p, i) => (
                    <li key={i}>{p}</li>
                  ))}
                </ul>
              </section>

              {/* Web Verification & Wikimedia Reference Photos */}
              <div className="pt-4 border-t border-[#E5E7EB] flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={webSearchLoading}
                  onClick={() => handleFetchWebSamples(crop.id, disease.id)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#D1D5DB] bg-white px-3.5 py-2 text-xs font-semibold text-[#1E1F1F] hover:bg-[#F5F6F7] min-h-[38px]"
                >
                  {webSearchLoading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-[#0158DA]" aria-hidden="true" />
                  ) : (
                    <ImageIcon className="h-3.5 w-3.5 text-[#006C61]" aria-hidden="true" />
                  )}
                  <span>Load Wikimedia Photos</span>
                </button>
                <button
                  type="button"
                  disabled={researchLoading}
                  onClick={() =>
                    handleResearchDisease(crop.id, disease.id, `${crop.label} — ${disease.label}`)
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#D1D5DB] bg-white px-3.5 py-2 text-xs font-semibold text-[#1E1F1F] hover:bg-[#F5F6F7] min-h-[38px]"
                >
                  {researchLoading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-[#0158DA]" aria-hidden="true" />
                  ) : (
                    <Globe className="h-3.5 w-3.5 text-[#0158DA]" aria-hidden="true" />
                  )}
                  <span>Web Pathology Check</span>
                </button>
              </div>

              {researchError && (
                <div className="rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-800">{researchError}</div>
              )}

              {webSearchResults && webSearchResults.diseaseId === disease.id && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2">
                  {webSearchResults.items.map((item) => (
                    <img
                      key={item.imageUrl}
                      src={item.imageUrl}
                      alt={item.title}
                      referrerPolicy="no-referrer"
                      className="h-24 w-full rounded-lg object-cover border border-[#E5E7EB]"
                    />
                  ))}
                </div>
              )}

              {researchResult && (
                <div className="rounded-xl bg-[#F3F8F7] p-4 space-y-2 text-xs text-[#1E1F1F]">
                  <div className="font-bold text-[#006C61]">{researchResult.title}</div>
                  <p className="whitespace-pre-wrap leading-relaxed">{researchResult.summary}</p>
                </div>
              )}
            </div>
          </div>
        </div>
      </section>
    );
  }

  // ---------------------------------------------------------------------------
  // PLANTIX 2-COLUMN CROP PROFILE DRILL-DOWN (with Blue SVG Spacing Diagram!)
  // ---------------------------------------------------------------------------
  if (libraryMode === 'crops' && detailCropId) {
    const crop = getCropById(detailCropId) ?? CROPS[0];
    const profile = getCropProfile(crop.id);
    const heroPhoto = getCropHeroPhoto(crop.id);

    const groupedByPathogen = crop.classes.reduce<Record<string, DiseaseClassDef[]>>((acc, cls) => {
      if (!acc[cls.pathogenType]) acc[cls.pathogenType] = [];
      acc[cls.pathogenType].push(cls);
      return acc;
    }, {});

    return (
      <section className="mx-auto max-w-[1200px] px-4 sm:px-6 py-6 space-y-5">
        <div className="flex flex-wrap items-center gap-2 text-xs text-[#5F6368]">
          <button
            type="button"
            onClick={() => setDetailCropId(null)}
            className="inline-flex items-center gap-1 font-semibold text-[#006C61] hover:underline"
          >
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
            <span>All Crops</span>
          </button>
          <span aria-hidden="true">/</span>
          <span>Crops</span>
          <span aria-hidden="true">/</span>
          <span className="text-[#1E1F1F] font-medium">{crop.label}</span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Sticky Crop Card */}
          <aside className="lg:col-span-4 lg:sticky lg:top-20 bg-white border border-[#E5E7EB] rounded-2xl p-5 space-y-4">
            <div className="flex items-center gap-3">
              <div className="h-12 w-12 rounded-full bg-[#F3F8F7] border border-[#CCE9E3] flex items-center justify-center text-2xl shrink-0">
                {getCropEmoji(crop.id)}
              </div>
              <div className="min-w-0">
                <h1 className="text-xl font-bold text-[#006C61] truncate">{crop.label}</h1>
                <p className="text-xs italic text-[#5F6368] truncate">{crop.scientificName}</p>
              </div>
            </div>

            {heroPhoto ? (
              <img
                src={heroPhoto}
                alt={crop.label}
                className="w-full h-44 rounded-xl object-cover border border-[#E5E7EB]"
              />
            ) : (
              <div className="w-full h-36 rounded-xl bg-[#F3F8F7] flex flex-col items-center justify-center text-center p-4">
                <span className="text-4xl" aria-hidden="true">{getCropEmoji(crop.id)}</span>
                <span className="text-xs text-[#5F6368] mt-1">{crop.family}</span>
              </div>
            )}

            <p className="text-xs text-[#3C4043] leading-relaxed">{crop.leafMorphology}</p>

            {onDiagnoseCrop && (
              <button
                type="button"
                onClick={() => onDiagnoseCrop(crop.id)}
                className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-[#0158DA] px-4 py-3 text-sm font-semibold text-white hover:bg-[#0146B0] min-h-[44px]"
              >
                <Camera className="h-4 w-4" aria-hidden="true" />
                <span>Diagnose {crop.label}</span>
              </button>
            )}
          </aside>

          {/* Right Main Profile Details */}
          <div className="lg:col-span-8 space-y-5">
            {/* Growing Conditions */}
            <div className="bg-white border border-[#E5E7EB] rounded-2xl p-6 space-y-4">
              <h2 className="text-lg font-bold text-[#1E1F1F]">Growing conditions</h2>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-4">
                {[
                  { Icon: Thermometer, label: 'Temperature', val: profile.tempRange },
                  { Icon: Sun, label: 'Sunlight', val: profile.sunlight },
                  { Icon: CloudRain, label: 'Rainfall', val: profile.rainfall },
                  { Icon: Droplets, label: 'Relative humidity', val: profile.humidity },
                  { Icon: Droplets, label: 'Watering', val: profile.watering },
                ].map(({ Icon, label, val }) => (
                  <div key={label} className="flex items-start gap-2.5">
                    <div className="h-9 w-9 rounded-full bg-[#E6EEFB] text-[#0158DA] flex items-center justify-center shrink-0">
                      <Icon className="h-4 w-4" aria-hidden="true" />
                    </div>
                    <div className="min-w-0">
                      <div className="text-[11px] text-[#5F6368]">{label}</div>
                      <div className="text-xs font-bold text-[#1E1F1F]">{val}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Cultivation */}
            <div className="bg-white border border-[#E5E7EB] rounded-2xl p-6 space-y-4">
              <h2 className="text-lg font-bold text-[#1E1F1F]">Cultivation</h2>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                {[
                  { Icon: Calendar, label: 'Harvesting', val: profile.harvestDays },
                  { Icon: Layers, label: 'Life cycle', val: profile.lifeCycle },
                  { Icon: Users, label: 'Labour', val: profile.labour },
                  { Icon: Sprout, label: 'Planting method', val: profile.plantingMethod },
                ].map(({ Icon, label, val }) => (
                  <div key={label} className="space-y-1">
                    <div className="inline-flex items-center gap-1.5 text-[11px] text-[#5F6368]">
                      <Icon className="h-3.5 w-3.5 text-[#006C61]" aria-hidden="true" />
                      <span>{label}</span>
                    </div>
                    <div className="text-xs font-bold text-[#1E1F1F]">{val}</div>
                  </div>
                ))}
              </div>
            </div>

            {/* Soil Parameters + Signature Plantix Blue SVG Spacing Diagram */}
            <div className="bg-white border border-[#E5E7EB] rounded-2xl p-6 space-y-5">
              <h2 className="text-lg font-bold text-[#1E1F1F]">Soil parameters</h2>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-4 pb-4 border-b border-[#E5E7EB]">
                <div>
                  <div className="text-[11px] text-[#5F6368]">Soil</div>
                  <div className="text-xs font-bold text-[#1E1F1F]">{profile.soilType}</div>
                </div>
                <div>
                  <div className="text-[11px] text-[#5F6368]">pH Value</div>
                  <div className="font-mono text-xs font-bold text-[#1E1F1F] tabular-nums">
                    {profile.phRange}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#5F6368]">Nitrogen (N)</div>
                  <div className="font-mono text-xs font-bold text-[#006C61] tabular-nums">
                    {profile.nKgHa} kg/ha
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#5F6368]">Phosphorus (P)</div>
                  <div className="font-mono text-xs font-bold text-[#006C61] tabular-nums">
                    {profile.pKgHa} kg/ha
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-[#5F6368]">Potassium (K)</div>
                  <div className="font-mono text-xs font-bold text-[#006C61] tabular-nums">
                    {profile.kKgHa} kg/ha
                  </div>
                </div>
              </div>

              {/* Plantix Blue SVG Field Spacing Diagram */}
              <div className="flex flex-col sm:flex-row items-center gap-6">
                <svg
                  viewBox="0 0 260 150"
                  className="w-full max-w-[260px] shrink-0"
                  role="img"
                  aria-label={`Recommended spacing: ${profile.rowToRowCm} cm row to row and ${profile.plantToPlantCm} cm plant to plant`}
                >
                  <rect x="0" y="0" width="260" height="150" rx="12" fill="#F3F8F7" />
                  {/* Horizontal Row Lines */}
                  <line x1="24" y1="44" x2="236" y2="44" stroke="#B7D0F5" strokeWidth="1.5" strokeDasharray="4 4" />
                  <line x1="24" y1="106" x2="236" y2="106" stroke="#B7D0F5" strokeWidth="1.5" strokeDasharray="4 4" />
                  {/* Row-to-row dimension arrow */}
                  <line x1="36" y1="46" x2="36" y2="104" stroke="#0158DA" strokeWidth="2" />
                  <polygon points="36,44 32,51 40,51" fill="#0158DA" />
                  <polygon points="36,106 32,99 40,99" fill="#0158DA" />
                  <text x="46" y="79" fill="#0158DA" fontSize="11" fontWeight="700">
                    Row: {profile.rowToRowCm} cm
                  </text>
                  {/* Plant-to-plant arrow */}
                  <line x1="128" y1="128" x2="188" y2="128" stroke="#0158DA" strokeWidth="2" />
                  <polygon points="126,128 133,124 133,132" fill="#0158DA" />
                  <polygon points="190,128 183,124 183,132" fill="#0158DA" />
                  <text x="158" y="143" textAnchor="middle" fill="#0158DA" fontSize="11" fontWeight="700">
                    Plant: {profile.plantToPlantCm} cm
                  </text>
                  {/* Plant dots */}
                  {[126, 190].map((cx) =>
                    [44, 106].map((cy) => (
                      <g key={`${cx}-${cy}`}>
                        <circle cx={cx} cy={cy} r="10" fill="#CCE9E3" />
                        <circle cx={cx} cy={cy} r="5" fill="#006C61" />
                      </g>
                    ))
                  )}
                </svg>

                <div className="flex-1 rounded-xl bg-[#E6EEFB] p-4 space-y-1 text-xs text-[#1E1F1F]">
                  <div className="font-bold text-[#0158DA]">Agronomy Advisory Note</div>
                  <p className="leading-relaxed">{profile.spacingNote}</p>
                </div>
              </div>
            </div>

            {/* Companion Crops & Crop Rotation */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              <div className="bg-white border border-[#E5E7EB] rounded-2xl p-5 space-y-3">
                <h2 className="text-base font-bold text-[#1E1F1F]">Companion Crops</h2>
                <div className="space-y-2 text-xs">
                  <div>
                    <div className="font-semibold text-[#006C61] mb-1">Good neighbors</div>
                    <div className="text-[#1E1F1F]">{profile.goodCompanions.join(' · ')}</div>
                  </div>
                  <div className="pt-2 border-t border-[#E5E7EB]">
                    <div className="font-semibold text-[#9B2C2C] mb-1">Avoid planting near</div>
                    <div className="text-[#5F6368]">{profile.badCompanions.join(' · ')}</div>
                  </div>
                </div>
              </div>

              <div className="bg-white border border-[#E5E7EB] rounded-2xl p-5 space-y-3">
                <h2 className="text-base font-bold text-[#1E1F1F]">Crop Rotation</h2>
                <div className="space-y-2 text-xs">
                  <div>
                    <div className="font-semibold text-[#006C61] mb-1">Recommended next</div>
                    <div className="text-[#1E1F1F]">{profile.goodRotation.join(' · ')}</div>
                  </div>
                  <div className="pt-2 border-t border-[#E5E7EB]">
                    <div className="font-semibold text-[#9B2C2C] mb-1">Avoid following with</div>
                    <div className="text-[#5F6368]">{profile.badRotation.join(' · ')}</div>
                  </div>
                </div>
              </div>
            </div>

            {/* All Problems On This Crop Grouped By Pathogen */}
            <div className="bg-white border border-[#E5E7EB] rounded-2xl p-6 space-y-5">
              <h2 className="text-lg font-bold text-[#1E1F1F]">
                All problems on {crop.label} ({crop.classes.length})
              </h2>
              {Object.entries(groupedByPathogen).map(([type, items]) => {
                const meta = getPathogenAccent(type);
                return (
                  <div key={type} className="space-y-2.5">
                    <h3 className="text-xs font-bold uppercase tracking-wide" style={{ color: meta.fg }}>
                      {meta.label}
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      {items.map((cls) => {
                        const photo = getDiseaseReferencePhoto(crop.id, cls.id);
                        return (
                          <button
                            key={cls.id}
                            type="button"
                            onClick={() => setDetailDisease({ cropId: crop.id, diseaseId: cls.id })}
                            className="flex items-center gap-3 rounded-xl border border-[#E5E7EB] p-2.5 text-left hover:border-[#006C61] hover:bg-[#F3F8F7]/50 transition-colors"
                          >
                            {photo ? (
                              <img
                                src={photo}
                                alt={cls.label}
                                className="h-14 w-14 rounded-lg object-cover shrink-0"
                              />
                            ) : (
                              <div
                                className="h-14 w-14 rounded-lg flex items-center justify-center text-xl shrink-0"
                                style={{ backgroundColor: meta.bg }}
                              >
                                {getCropEmoji(crop.id)}
                              </div>
                            )}
                            <div className="min-w-0 flex-1">
                              <div className="text-xs font-bold text-[#006C61] truncate">
                                {cls.label}
                              </div>
                              <div className="text-[11px] italic text-[#5F6368] truncate">
                                {cls.causalAgent}
                              </div>
                            </div>
                            <Info className="h-4 w-4 text-[#9AA0A6] shrink-0" aria-hidden="true" />
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </section>
    );
  }

  // ---------------------------------------------------------------------------
  // MAIN PLANTIX LIBRARY VIEW (Pests & Diseases | Crops | Datasets & Benchmark)
  // ---------------------------------------------------------------------------
  return (
    <section className="mx-auto max-w-[1280px] px-4 sm:px-6 py-6 space-y-6">
      {/* Breadcrumb & Mode Switcher */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="space-y-1">
          <div className="text-xs text-[#5F6368]">
            Library <span className="mx-1">/</span>
            <span className="text-[#1E1F1F] font-medium">
              {libraryMode === 'diseases'
                ? 'Pests & Diseases'
                : libraryMode === 'crops'
                  ? 'Crops'
                  : 'Datasets & Benchmark'}
            </span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-bold text-[#1E1F1F]">
            {libraryMode === 'diseases'
              ? 'Pests & Diseases'
              : libraryMode === 'crops'
                ? 'Crop Advisory Library'
                : 'Open Datasets & Model Benchmark'}
          </h1>
        </div>

        <div className="inline-flex items-center gap-1 rounded-xl bg-white border border-[#E5E7EB] p-1 self-start sm:self-auto">
          <button
            type="button"
            onClick={() => {
              setLibraryMode('diseases');
              setDetailCropId(null);
            }}
            className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap min-h-[36px] ${
              libraryMode === 'diseases'
                ? 'bg-[#0158DA] text-white'
                : 'text-[#5F6368] hover:text-[#1E1F1F]'
            }`}
          >
            Pests &amp; Diseases
          </button>
          <button
            type="button"
            onClick={() => {
              setLibraryMode('crops');
              setDetailCropId(null);
            }}
            className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap min-h-[36px] ${
              libraryMode === 'crops'
                ? 'bg-[#0158DA] text-white'
                : 'text-[#5F6368] hover:text-[#1E1F1F]'
            }`}
          >
            Crops ({CROPS.length})
          </button>
          <button
            type="button"
            onClick={() => setLibraryMode('benchmark')}
            className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors whitespace-nowrap min-h-[36px] ${
              libraryMode === 'benchmark'
                ? 'bg-[#0158DA] text-white'
                : 'text-[#5F6368] hover:text-[#1E1F1F]'
            }`}
          >
            Benchmark
          </button>
        </div>
      </div>

      {/* SUB-VIEW A: PESTS & DISEASES (Authentic Plantix 3-Col Filter Bar + 3-Col Photo Card Grid) */}
      {libraryMode === 'diseases' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 bg-white border border-[#E5E7EB] rounded-2xl p-3">
            <div className="relative">
              <Search className="h-4 w-4 text-[#9AA0A6] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search pest or disease…"
                aria-label="Search pests and diseases"
                className="w-full h-11 rounded-lg border border-[#E5E7EB] bg-[#FAFAFB] pl-9 pr-3 text-sm text-[#1E1F1F] focus:outline-none focus:ring-2 focus:ring-[#0158DA]"
              />
            </div>

            <select
              value={cropFilter}
              onChange={(e) => setCropFilter(e.target.value)}
              aria-label="Filter by crop"
              className="w-full h-11 rounded-lg border border-[#E5E7EB] bg-[#FAFAFB] px-3 text-sm text-[#1E1F1F] focus:outline-none focus:ring-2 focus:ring-[#0158DA]"
            >
              <option value="all">Filter by crop (All {CROPS.length})</option>
              {CROPS.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label}
                </option>
              ))}
            </select>

            <select
              value={pathogenFilter}
              onChange={(e) => setPathogenFilter(e.target.value)}
              aria-label="Filter by pathogen"
              className="w-full h-11 rounded-lg border border-[#E5E7EB] bg-[#FAFAFB] px-3 text-sm text-[#1E1F1F] focus:outline-none focus:ring-2 focus:ring-[#0158DA]"
            >
              {PATHOGEN_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <div className="text-center text-sm font-semibold text-[#006C61] tabular-nums">
            {filteredDiseases.length} results found
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {filteredDiseases.slice(0, 60).map(({ crop, disease, key }) => {
              const photo = getDiseaseReferencePhoto(crop.id, disease.id);
              const meta = getPathogenAccent(disease.pathogenType);
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setDetailDisease({ cropId: crop.id, diseaseId: disease.id })}
                  className="group bg-white border border-[#E5E7EB] rounded-2xl overflow-hidden text-left hover:border-[#006C61] hover:shadow-sm transition-all flex flex-col"
                >
                  <div className="relative h-44 w-full overflow-hidden">
                    {photo ? (
                      <img
                        src={photo}
                        alt={`${crop.label} ${disease.label}`}
                        loading="lazy"
                        className="h-full w-full object-cover group-hover:scale-[1.02] transition-transform duration-300"
                      />
                    ) : (
                      <div
                        className="h-full w-full flex flex-col items-center justify-center gap-2 p-4"
                        style={{ backgroundColor: meta.bg }}
                      >
                        <span className="text-4xl" aria-hidden="true">{getCropEmoji(crop.id)}</span>
                        <span className="text-[11px] font-semibold" style={{ color: meta.fg }}>
                          {crop.label}
                        </span>
                      </div>
                    )}
                    <div className="absolute bottom-2.5 left-2.5 rounded-md bg-white/95 px-2 py-0.5 text-[11px] font-semibold text-[#1E1F1F]">
                      {crop.label}
                    </div>
                    {photo && !hasExactDiseasePhoto(crop.id, disease.id) && (
                      <div className="absolute top-2.5 right-2.5 rounded-md bg-[#1E1F1F]/70 px-2 py-0.5 text-[10px] font-medium text-white">
                        Crop leaf
                      </div>
                    )}
                  </div>
                  <div className="p-4 flex items-center justify-between gap-3">
                    <div className="min-w-0 space-y-0.5">
                      <div className="text-sm font-bold text-[#006C61] truncate">
                        {disease.label}
                      </div>
                      <div className="text-xs font-medium text-[#5F6368] truncate">
                        {meta.label} · {crop.label}
                      </div>
                    </div>
                    <Info className="h-4 w-4 text-[#006C61] shrink-0" aria-hidden="true" />
                  </div>
                </button>
              );
            })}
          </div>
          {filteredDiseases.length > 60 && (
            <p className="text-center text-xs text-[#5F6368]">
              Showing 60 of {filteredDiseases.length} entries. Use the search or crop filter above to narrow results.
            </p>
          )}
        </div>
      )}

      {/* SUB-VIEW B: CROPS GRID */}
      {libraryMode === 'crops' && (
        <div className="space-y-5">
          <div className="max-w-md relative">
            <Search className="h-4 w-4 text-[#9AA0A6] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Find a crop…"
              aria-label="Search crops"
              className="w-full h-11 rounded-xl border border-[#E5E7EB] bg-white pl-9 pr-3 text-sm text-[#1E1F1F]"
            />
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-4">
            {filteredCrops.map((crop) => {
              const photo = getCropHeroPhoto(crop.id);
              return (
                <button
                  key={crop.id}
                  type="button"
                  onClick={() => setDetailCropId(crop.id)}
                  className="bg-white border border-[#E5E7EB] rounded-2xl p-4 text-center hover:border-[#006C61] hover:shadow-sm transition-all flex flex-col items-center gap-2.5"
                >
                  {photo ? (
                    <img
                      src={photo}
                      alt={crop.label}
                      className="h-16 w-16 rounded-full object-cover border-2 border-[#CCE9E3]"
                    />
                  ) : (
                    <div className="h-16 w-16 rounded-full bg-[#F3F8F7] border border-[#CCE9E3] flex items-center justify-center text-2xl">
                      {getCropEmoji(crop.id)}
                    </div>
                  )}
                  <div className="space-y-0.5 min-w-0 w-full">
                    <div className="text-sm font-bold text-[#006C61] truncate">{crop.label}</div>
                    <div className="text-[11px] text-[#5F6368] tabular-nums">
                      {crop.classes.length} conditions
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* SUB-VIEW C: OPEN DATASETS & HEAD-TO-HEAD MODEL BENCHMARK */}
      {libraryMode === 'benchmark' && (
        <div className="space-y-5">
          <div className="bg-white border border-[#E5E7EB] rounded-2xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-0.5">
                <h2 className="text-base font-bold text-[#1E1F1F]">Open Research Datasets</h2>
                <p className="text-xs text-[#5F6368]">
                  Pull sample field images from linked Hugging Face AgML and PlantDoc repositories into the benchmark runner.
                </p>
              </div>
              <select
                value={benchmarkCropId}
                onChange={(e) => setBenchmarkCropId(e.target.value)}
                aria-label="Select crop for open dataset"
                className="h-10 rounded-lg border border-[#D1D5DB] bg-white px-3 text-xs font-medium text-[#1E1F1F]"
              >
                {CROPS.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.label}
                  </option>
                ))}
              </select>
            </div>

            {openDatasets.length === 0 ? (
              <p className="text-xs text-[#5F6368]">No linked open dataset for this crop yet.</p>
            ) : (
              <div className="flex flex-wrap gap-2">
                {openDatasets.map((src) => (
                  <button
                    key={src.id}
                    type="button"
                    disabled={openDatasetLoading}
                    onClick={() => handleFetchOpenDataset(benchmarkCropId, src.id)}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#E6EEFB] px-3.5 py-2 text-xs font-semibold text-[#0158DA] hover:bg-[#D4E3FA]"
                  >
                    {openDatasetLoading ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                      <Database className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    <span>Fetch {src.shortLabel || src.title}</span>
                  </button>
                ))}
              </div>
            )}

            {openDatasetData && (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-2">
                {openDatasetData.items.map((item) => {
                  const alreadyAdded = benchmarkInput.includes(item.imageUrl);
                  return (
                    <div
                      key={item.imageUrl}
                      className="border border-[#E5E7EB] rounded-xl p-2.5 flex items-center gap-2.5"
                    >
                      <img
                        src={item.imageUrl}
                        alt={item.title}
                        referrerPolicy="no-referrer"
                        className="h-12 w-12 rounded-lg object-cover shrink-0"
                      />
                      <div className="min-w-0 flex-1 space-y-0.5">
                        <div className="text-xs font-semibold text-[#1E1F1F] truncate">{item.label}</div>
                        <button
                          type="button"
                          disabled={alreadyAdded}
                          onClick={() =>
                            handleAppendWebCase(openDatasetData.cropId, item.diseaseId, item.imageUrl)
                          }
                          className={`text-[11px] font-semibold ${
                            alreadyAdded ? 'text-[#5F6368]' : 'text-[#0158DA] hover:underline'
                          }`}
                        >
                          {alreadyAdded ? 'Added' : '+ Add to benchmark'}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <div className="bg-white border border-[#E5E7EB] rounded-2xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-bold text-[#1E1F1F]">
                  Head-to-Head Model Benchmark
                </h2>
                <p className="text-xs text-[#5F6368]">
                  Compare our 2-Pass Hierarchical Engine against the Single-Pass Baseline on real field URLs.
                </p>
              </div>
              <button
                type="button"
                onClick={handleLoadVerifiedCorpus}
                className="rounded-lg bg-[#F3F8F7] border border-[#CCE9E3] px-3 py-2 text-xs font-semibold text-[#006C61] hover:bg-[#E6F4F1]"
              >
                Load Verified 15-Crop Corpus
              </button>
            </div>

            <div className="inline-flex items-center gap-1 p-1 bg-[#F5F6F7] rounded-lg">
              <button
                type="button"
                onClick={() => setBenchmarkMode('compare')}
                className={`px-3 py-1.5 text-xs font-semibold rounded-md ${
                  benchmarkMode === 'compare' ? 'bg-white text-[#1E1F1F] shadow-xs' : 'text-[#5F6368]'
                }`}
              >
                Compare 2-Pass vs. Baseline
              </button>
              <button
                type="button"
                onClick={() => setBenchmarkMode('single')}
                className={`px-3 py-1.5 text-xs font-semibold rounded-md ${
                  benchmarkMode === 'single' ? 'bg-white text-[#1E1F1F] shadow-xs' : 'text-[#5F6368]'
                }`}
              >
                2-Pass Only
              </button>
            </div>

            <form onSubmit={handleRunBatchBenchmark} className="space-y-3">
              <textarea
                rows={4}
                value={benchmarkInput}
                onChange={(e) => setBenchmarkInput(e.target.value)}
                placeholder={'rice,bacterial_leaf_blight,https://...\ntomato,late_blight,https://...'}
                aria-label="Validation test cases"
                className="w-full rounded-xl border border-[#D1D5DB] bg-white p-3 font-mono text-xs text-[#1E1F1F]"
              />
              <button
                type="submit"
                disabled={benchmarkRunning || !benchmarkInput.trim()}
                className="inline-flex items-center gap-2 rounded-lg bg-[#0158DA] px-4 py-2.5 text-xs font-semibold text-white hover:bg-[#0146B0] disabled:opacity-50 min-h-[40px]"
              >
                {benchmarkRunning ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    <span>Evaluating…</span>
                  </>
                ) : (
                  <span>
                    {benchmarkMode === 'compare' ? 'Run Comparison' : 'Run Benchmark'}
                  </span>
                )}
              </button>
            </form>

            {benchmarkError && <div className="text-xs text-rose-700">{benchmarkError}</div>}

            {comparisonRows.length > 0 && (
              <div className="space-y-3 pt-2 border-t border-[#E5E7EB]">
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs bg-[#E6EEFB] rounded-xl p-3">
                  <div>
                    <div className="text-[#5F6368]">2-Pass Crop Acc</div>
                    <div className="font-mono text-base font-bold text-[#0158DA] tabular-nums">
                      {comparisonSummary.hierarchicalCropPct}%
                    </div>
                  </div>
                  <div>
                    <div className="text-[#5F6368]">2-Pass Exact Match</div>
                    <div className="font-mono text-base font-bold text-[#006C61] tabular-nums">
                      {comparisonSummary.hierarchicalExactPct}%
                    </div>
                  </div>
                  <div>
                    <div className="text-[#5F6368]">Baseline Crop Acc</div>
                    <div className="font-mono text-base font-bold text-[#1E1F1F] tabular-nums">
                      {comparisonSummary.baselineCropPct}%
                    </div>
                  </div>
                  <div>
                    <div className="text-[#5F6368]">Baseline Exact Match</div>
                    <div className="font-mono text-base font-bold text-[#1E1F1F] tabular-nums">
                      {comparisonSummary.baselineExactPct}%
                    </div>
                  </div>
                </div>
                <div className="divide-y divide-[#E5E7EB] border border-[#E5E7EB] rounded-xl overflow-x-auto">
                  {comparisonRows.map((r) => (
                    <div key={r.caseId} className="grid grid-cols-1 md:grid-cols-3 gap-2 px-3 py-2 text-xs">
                      <span className="font-mono font-semibold text-[#1E1F1F] truncate">
                        {r.expectedCropId}/{r.expectedDiseaseId}
                      </span>
                      <span className="inline-flex items-center gap-1 font-mono">
                        {r.hierarchicalExactMatch ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-[#006C61]" aria-hidden="true" />
                        ) : (
                          <XCircle className="h-3.5 w-3.5 text-rose-700" aria-hidden="true" />
                        )}
                        {r.hierarchicalCropId}/{r.hierarchicalDiseaseId} ({r.hierarchicalConfidence}%)
                      </span>
                      <span className="inline-flex items-center gap-1 font-mono text-[#5F6368]">
                        {r.baselineExactMatch ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-[#006C61]" aria-hidden="true" />
                        ) : (
                          <XCircle className="h-3.5 w-3.5 text-amber-700" aria-hidden="true" />
                        )}
                        {r.baselineCropId}/{r.baselineDiseaseId} ({r.baselineConfidence}%)
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {benchmarkResults.length > 0 && (
              <div className="space-y-2 pt-2 border-t border-[#E5E7EB] text-xs">
                <div className="flex flex-wrap gap-5">
                  <span>Cases: <strong className="font-mono">{benchmarkMetrics.total}</strong></span>
                  <span>Crop Acc: <strong className="font-mono text-[#006C61]">{benchmarkMetrics.cropAccuracyPct}%</strong></span>
                  <span>Exact Match: <strong className="font-mono text-[#0158DA]">{benchmarkMetrics.exactAccuracyPct}%</strong></span>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
};
