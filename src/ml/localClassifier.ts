import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { pipeline, RawImage, env } from '@huggingface/transformers';
import { getCropsForScope, getCropById, getDiseaseById } from '../data/taxonomy';
import {
  confidenceToLikelihoodTier,
  evaluateClassificationGate,
  JournalAuditResult,
  LikelihoodTier,
  mergeJournalAudit,
  QualityIssueCode,
  SubjectBoundingBox,
  validateTaxonomyIds,
} from '../utils/datasetLogic';
import { analyzeImageQuality, getCleanCropRect, QualityGateMetrics } from './qualityGate';

sharp.cache({ memory: 24, files: 0, items: 16 });
sharp.concurrency(2);

export interface PackedLinearLayer {
  inDim: number;
  outDim: number;
  weightB64: string;
  biasB64: string;
}

export interface PackedLayerNorm {
  dim: number;
  gammaB64: string;
  betaB64: string;
}

export interface ResidualHeadArtifacts {
  inDim: number;
  hiddenDim: number;
  outDim: number;
  fc1: PackedLinearLayer;
  ln1: PackedLayerNorm;
  fc2: PackedLinearLayer;
  skip: PackedLinearLayer;
  temperature: number;
  centroidsB64?: string;
  centroidBlend?: number;
  protoTemp?: number;
}

export interface CropExpertArtifact {
  inDim: number;
  outDim: number;
  classKeys: string[];
  weightB64: string;
  biasB64: string;
  temperature: number;
}

export interface LeafGridModelArtifact {
  version: string;
  backbone: string;
  inputDim: number;
  trainedAt: string;
  crops: string[];
  classes: string[];
  gateThreshold: number;
  gateHead: ResidualHeadArtifacts;
  cropHead: ResidualHeadArtifacts;
  diseaseHead: ResidualHeadArtifacts;
  diseaseHead2?: ResidualHeadArtifacts;
  cropExperts?: Record<string, CropExpertArtifact>;
  expertBlend?: number;
  metricsSummary: Record<string, unknown>;
}

interface DecodedHead {
  inDim: number;
  hiddenDim: number;
  outDim: number;
  W1: Float32Array;
  b1: Float32Array;
  gamma: Float32Array;
  beta: Float32Array;
  W2: Float32Array;
  b2: Float32Array;
  Wskip: Float32Array;
  bskip: Float32Array;
  temperature: number;
  centroids?: Float32Array;
  centroidBlend: number;
  protoTemp: number;
}

interface DecodedExpert {
  inDim: number;
  outDim: number;
  W: Float32Array;
  b: Float32Array;
  temperature: number;
}

interface LoadedRuntime {
  artifact: LeafGridModelArtifact;
  gateHead: DecodedHead;
  cropHead: DecodedHead;
  diseaseHead: DecodedHead;
  diseaseHead2?: DecodedHead;
  cropExperts: Map<string, DecodedExpert>;
  expertBlend: number;
  cropToIdx: Map<string, number>;
  classIndicesByCrop: Map<string, number[]>;
  parsedClasses: Array<{ cropId: string; diseaseId: string; key: string }>;
}

export interface LocalClassificationOutput {
  isPlantLeaf: boolean;
  canIdentify: boolean;
  qualityIssueCode: QualityIssueCode;
  rejectionReason: string;
  retakeTip: string;
  cropId: string;
  diseaseId: string;
  confidence: number;
  likelihood: LikelihoodTier;
  speciesConfidence: number;
  diseaseConfidence: number;
  needsReview: boolean;
  pipelineUsed: 'hierarchical_2pass' | 'rapid_single';
  latencyMs: number;
  morphologicalFeatures: string;
  pathologyMarkers: string;
  lookAlikeNotes: string;
  careAction: string;
  subjectBox?: SubjectBoundingBox;
  severityPct: number;
  backgroundIgnored: string;
  journalAudit: JournalAuditResult;
  topCandidates: Array<{ cropId: string; diseaseId: string; confidence: number; rationale: string }>;
}

export interface LocalWholePlantOutput {
  isCropPlant: boolean;
  canIdentify: boolean;
  cropId: string;
  cropLabel: string;
  scientificName: string;
  alternativeCropId: string;
  confidence: number;
  plantTraits: string;
  rejectionReason: string;
  latencyMs: number;
}

let runtimeCache: LoadedRuntime | null = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let extractorPromise: Promise<any> | null = null;
let extractorReady = false;

function unpackF32(b64: string): Float32Array {
  const buf = Buffer.from(b64, 'base64');
  return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
}

function decodeHead(h: ResidualHeadArtifacts): DecodedHead {
  return {
    inDim: h.inDim,
    hiddenDim: h.hiddenDim,
    outDim: h.outDim,
    W1: unpackF32(h.fc1.weightB64),
    b1: unpackF32(h.fc1.biasB64),
    gamma: unpackF32(h.ln1.gammaB64),
    beta: unpackF32(h.ln1.betaB64),
    W2: unpackF32(h.fc2.weightB64),
    b2: unpackF32(h.fc2.biasB64),
    Wskip: unpackF32(h.skip.weightB64),
    bskip: unpackF32(h.skip.biasB64),
    temperature: h.temperature || 1.0,
    centroids: h.centroidsB64 ? unpackF32(h.centroidsB64) : undefined,
    centroidBlend: h.centroidBlend || 0,
    protoTemp: h.protoTemp || 22,
  };
}

function gelu(x: number): number {
  const c = 0.7978845608028654;
  const t = Math.tanh(c * (x + 0.044715 * x * x * x));
  return 0.5 * x * (1 + t);
}

function forwardHead(head: DecodedHead, x: Float32Array): Float32Array {
  const H = head.hiddenDim;
  const I = head.inDim;
  const O = head.outDim;
  const z1 = new Float32Array(H);

  for (let h = 0; h < H; h++) {
    let sum = head.b1[h];
    const off = h * I;
    for (let i = 0; i < I; i++) sum += head.W1[off + i] * x[i];
    z1[h] = sum;
  }

  let mean = 0;
  for (let h = 0; h < H; h++) mean += z1[h];
  mean /= H;
  let variance = 0;
  for (let h = 0; h < H; h++) {
    const d = z1[h] - mean;
    variance += d * d;
  }
  const invStd = 1 / Math.sqrt(variance / H + 1e-5);

  const act = new Float32Array(H);
  for (let h = 0; h < H; h++) {
    const ln = head.gamma[h] * ((z1[h] - mean) * invStd) + head.beta[h];
    act[h] = gelu(ln);
  }

  const logits = new Float32Array(O);
  for (let o = 0; o < O; o++) {
    let sum = head.b2[o] + head.bskip[o];
    const off2 = o * H;
    for (let h = 0; h < H; h++) sum += head.W2[off2 + h] * act[h];
    const offS = o * I;
    for (let i = 0; i < I; i++) sum += head.Wskip[offS + i] * x[i];
    logits[o] = sum;
  }

  return logits;
}

function maskedSoftmax(logits: Float32Array, temp: number, allowedIndices?: number[]): Float32Array {
  const probs = new Float32Array(logits.length);
  const indices = allowedIndices || Array.from({ length: logits.length }, (_, i) => i);
  if (indices.length === 0) return probs;

  let max = -Infinity;
  for (const idx of indices) {
    const v = logits[idx] / temp;
    if (v > max) max = v;
  }
  let sum = 0;
  for (const idx of indices) {
    const e = Math.exp(logits[idx] / temp - max);
    probs[idx] = e;
    sum += e;
  }
  if (sum > 0) {
    for (const idx of indices) probs[idx] /= sum;
  }
  return probs;
}

function l2NormalizeVec(vec: Float32Array): Float32Array {
  const out = new Float32Array(vec.length);
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const n = Math.sqrt(sumSq) || 1;
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / n;
  return out;
}

function poolDinoFeaturesRich(tensorData: Float32Array, numTokens: number, dim: number): Float32Array {
  const cls = new Float32Array(dim);
  const meanPatch = new Float32Array(dim);
  const centerPatch = new Float32Array(dim);

  for (let d = 0; d < dim; d++) cls[d] = tensorData[d];

  const patchCount = Math.max(1, numTokens - 1);
  const grid = Math.round(Math.sqrt(patchCount));
  let centerCount = 0;

  for (let t = 1; t < numTokens; t++) {
    const pIdx = t - 1;
    const py = Math.floor(pIdx / grid);
    const px = pIdx % grid;
    const inCenter = grid >= 8 && px >= 4 && px < grid - 4 && py >= 4 && py < grid - 4;
    const base = t * dim;
    for (let d = 0; d < dim; d++) {
      const v = tensorData[base + d];
      meanPatch[d] += v;
      if (inCenter) centerPatch[d] += v;
    }
    if (inCenter) centerCount++;
  }

  for (let d = 0; d < dim; d++) {
    meanPatch[d] /= patchCount;
    if (centerCount > 0) centerPatch[d] /= centerCount;
  }

  const nCls = l2NormalizeVec(cls);
  const nMean = l2NormalizeVec(meanPatch);
  const nCenter = centerCount > 0 ? l2NormalizeVec(centerPatch) : nMean;

  const combined = new Float32Array(dim * 3);
  for (let d = 0; d < dim; d++) {
    combined[d] = nCls[d];
    combined[dim + d] = nMean[d];
    combined[dim * 2 + d] = nCenter[d];
  }
  return l2NormalizeVec(combined);
}

function rgbToHsvFast(r: number, g: number, b: number): [number, number, number] {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  let h = 0;
  if (d > 1e-5) {
    if (max === rn) h = ((gn - bn) / d + (gn < bn ? 6 : 0)) / 6;
    else if (max === gn) h = ((bn - rn) / d + 2) / 6;
    else h = ((rn - gn) / d + 4) / 6;
  }
  const s = max === 0 ? 0 : d / max;
  return [h * 360, s, max];
}

function extractColorHist32(rgb: Buffer | Uint8Array, width: number, height: number): Float32Array {
  const hBins = new Float32Array(16);
  const sBins = new Float32Array(8);
  const vBins = new Float32Array(8);
  const n = width * height;
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    const [h, s, v] = rgbToHsvFast(rgb[o], rgb[o + 1], rgb[o + 2]);
    hBins[Math.min(15, Math.floor((h / 360) * 16))]++;
    sBins[Math.min(7, Math.floor(s * 8))]++;
    vBins[Math.min(7, Math.floor(v * 8))]++;
  }
  const raw = new Float32Array(32);
  raw.set(hBins, 0);
  raw.set(sBins, 16);
  raw.set(vBins, 24);
  return l2NormalizeVec(raw);
}

async function resolveCacheDir(): Promise<string> {
  const localCache = path.resolve(process.cwd(), '.onnx_cache');
  try {
    await fs.access(localCache);
    return localCache;
  } catch {
    const tmpCache = path.join(os.tmpdir(), 'leafgrid_onnx_cache');
    await fs.mkdir(tmpCache, { recursive: true });
    return tmpCache;
  }
}

export async function loadLocalModelRuntime(): Promise<LoadedRuntime> {
  if (runtimeCache) return runtimeCache;
  const modelPath = path.resolve(process.cwd(), 'models', 'leafgrid_model.json');
  const raw = await fs.readFile(modelPath, 'utf8');
  const artifact = JSON.parse(raw) as LeafGridModelArtifact;

  const cropToIdx = new Map(artifact.crops.map((c, i) => [c, i]));
  const classIndicesByCrop = new Map<string, number[]>();
  const parsedClasses = artifact.classes.map((key, idx) => {
    const [cropId, diseaseId] = key.split('::');
    const arr = classIndicesByCrop.get(cropId) || [];
    arr.push(idx);
    classIndicesByCrop.set(cropId, arr);
    return { cropId, diseaseId, key };
  });

  const cropExperts = new Map<string, DecodedExpert>();
  if (artifact.cropExperts) {
    for (const [cropId, exp] of Object.entries(artifact.cropExperts)) {
      cropExperts.set(cropId, {
        inDim: exp.inDim,
        outDim: exp.outDim,
        W: unpackF32(exp.weightB64),
        b: unpackF32(exp.biasB64),
        temperature: exp.temperature || 1.0,
      });
    }
  }

  runtimeCache = {
    artifact,
    gateHead: decodeHead(artifact.gateHead),
    cropHead: decodeHead(artifact.cropHead),
    diseaseHead: decodeHead(artifact.diseaseHead),
    diseaseHead2: artifact.diseaseHead2 ? decodeHead(artifact.diseaseHead2) : undefined,
    cropExperts,
    expertBlend: artifact.expertBlend || 0,
    cropToIdx,
    classIndicesByCrop,
    parsedClasses,
  };
  return runtimeCache;
}

export async function getExtractor() {
  if (!extractorPromise) {
    env.cacheDir = await resolveCacheDir();
    extractorPromise = pipeline('image-feature-extraction', 'Xenova/dinov2-small', {
      dtype: 'q8',
    })
      .then((ext) => {
        extractorReady = true;
        return ext;
      })
      .catch((err) => {
        extractorPromise = null;
        extractorReady = false;
        throw err;
      });
  }
  return extractorPromise;
}

export function getLocalModelStatus() {
  return {
    loaded: Boolean(runtimeCache),
    backboneReady: extractorReady,
    cropsSupported: runtimeCache?.artifact.crops.length || 0,
    classesSupported: runtimeCache?.artifact.classes.length || 0,
    crops: runtimeCache?.artifact.crops || [],
    backbone: runtimeCache?.artifact.backbone || 'Xenova/dinov2-small (q8) Multi-View ROI + HSV32',
    version: runtimeCache?.artifact.version || '2.1.0',
    metrics: runtimeCache?.artifact.metricsSummary || null,
  };
}

export async function warmLocalModelBackground(): Promise<void> {
  try {
    await loadLocalModelRuntime();
    await getExtractor();
  } catch (err) {
    console.warn('[LeafGrid Local Model] Warmup deferred:', err instanceof Error ? err.message : err);
  }
}

async function runSingleEmbeddingPass(
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  extractor: any,
  data: Uint8Array | Buffer,
  width: number,
  height: number
): Promise<Float32Array> {
  const rawImg = new RawImage(new Uint8ClampedArray(data), width, height, 3);
  const out = (await extractor(rawImg)) as { data: Float32Array; dims: number[] };
  const numTokens = out.dims[1] || 257;
  const dim = out.dims[2] || 384;

  const dinoVec = poolDinoFeaturesRich(out.data, numTokens, dim);
  const colorHist = extractColorHist32(data, width, height);
  const full = new Float32Array(dinoVec.length + colorHist.length);
  full.set(dinoVec, 0);
  full.set(colorHist, dinoVec.length);
  return full;
}

function clampExtractRect(
  rect: { left: number; top: number; width: number; height: number } | null,
  maxW: number,
  maxH: number
): { left: number; top: number; width: number; height: number } | null {
  if (!rect || maxW < 16 || maxH < 16) return null;
  const left = Math.max(0, Math.min(maxW - 16, Math.floor(rect.left)));
  const top = Math.max(0, Math.min(maxH - 16, Math.floor(rect.top)));
  const width = Math.max(16, Math.min(maxW - left, Math.floor(rect.width)));
  const height = Math.max(16, Math.min(maxH - top, Math.floor(rect.height)));
  if (width < 16 || height < 16) return null;
  return { left, top, width, height };
}

export async function extractEmbeddingFromBuffer(
  imageBuffer: Buffer,
  opts: {
    mildSharpen?: boolean;
    boostLowLight?: boolean;
    ttaFlip?: boolean;
    qualityMetrics?: QualityGateMetrics;
  } = {}
): Promise<Float32Array> {
  const extractor = await getExtractor();

  // Decode & normalize EXIF orientation once so actualW/actualH always match the pixel buffer
  // even when client-side prep downscaled the upload while sending originalWidth/Height hints.
  const { data: rotData, info: rotInfo } = await sharp(imageBuffer)
    .rotate()
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const actualW = rotInfo.width;
  const actualH = rotInfo.height;
  const rawSpec = { raw: { width: actualW, height: actualH, channels: rotInfo.channels } };

  const buildPipe = async (rect: { left: number; top: number; width: number; height: number } | null) => {
    let pipe = sharp(rotData, rawSpec);
    if (rect) pipe = pipe.extract(rect);
    if (opts.boostLowLight) {
      pipe = pipe.normalize().modulate({ brightness: 1.15 });
    }
    if (opts.mildSharpen) {
      pipe = pipe.sharpen({ sigma: 1.05 });
    }
    return pipe
      .resize(224, 224, { fit: 'cover', position: 'centre' })
      .raw()
      .toBuffer({ resolveWithObject: true });
  };

  const cleanFullRect = opts.qualityMetrics
    ? clampExtractRect(getCleanCropRect(opts.qualityMetrics, actualW, actualH, 'clean_full'), actualW, actualH)
    : null;
  const roiRect =
    opts.ttaFlip && opts.qualityMetrics
      ? clampExtractRect(getCleanCropRect(opts.qualityMetrics, actualW, actualH, 'roi'), actualW, actualH)
      : null;

  const { data: fullData, info } = await buildPipe(cleanFullRect);
  const vecFull = await runSingleEmbeddingPass(extractor, fullData, info.width, info.height);
  if (!opts.ttaFlip) return vecFull;

  const flipped = await sharp(fullData, { raw: { width: info.width, height: info.height, channels: 3 } })
    .flop()
    .raw()
    .toBuffer();
  const vecFlip = await runSingleEmbeddingPass(extractor, flipped, info.width, info.height);

  // Plantix Multi-View ROI Fusion: fuse aspect-safe full frame + flip + foreground ROI crop when leaf occupies a subset of frame
  const hasDistinctRoi =
    roiRect !== null &&
    (!cleanFullRect || roiRect.width !== cleanFullRect.width || roiRect.height !== cleanFullRect.height);

  if (hasDistinctRoi && roiRect) {
    const { data: roiData, info: roiInfo } = await buildPipe(roiRect);
    const vecRoi = await runSingleEmbeddingPass(extractor, roiData, roiInfo.width, roiInfo.height);
    const avg = new Float32Array(vecFull.length);
    for (let i = 0; i < vecFull.length; i++) {
      avg[i] = 0.38 * vecFull[i] + 0.24 * vecFlip[i] + 0.38 * vecRoi[i];
    }
    return l2NormalizeVec(avg);
  }

  const avg = new Float32Array(vecFull.length);
  for (let i = 0; i < vecFull.length; i++) {
    avg[i] = 0.5 * (vecFull[i] + vecFlip[i]);
  }
  return l2NormalizeVec(avg);
}

function buildCareActionText(cropLabel: string, diseaseLabel: string, pathogenType: string): string {
  if (pathogenType === 'healthy') {
    return `Specimen appears healthy for ${cropLabel}. Maintain balanced irrigation, field sanitation, and routine scouting.`;
  }
  if (pathogenType === 'bacterial') {
    return `Remove infected ${cropLabel} foliage, avoid overhead watering during dew, disinfect pruning tools, and consult copper-based bactericide schedules for ${diseaseLabel}.`;
  }
  if (pathogenType === 'viral') {
    return `Rouge symptomatic ${cropLabel} plants early to limit spread, control insect vectors (whiteflies/aphids/hoppers), and source virus-free planting stock (${diseaseLabel}).`;
  }
  if (pathogenType === 'pest') {
    return `Inspect leaf undersides for pests causing ${diseaseLabel}; remove heavily damaged leaves and apply targeted IPM soap/neem or biological control.`;
  }
  return `Prune heavily affected ${cropLabel} lower leaves to improve airflow, avoid wet foliage overnight, and follow approved targeted fungicide guidance for ${diseaseLabel}.`;
}

export function classifyFeatureVector(
  runtime: LoadedRuntime,
  features: Float32Array,
  scope = 'all_37',
  mode: 'precision' | 'fast' = 'precision',
  plantColorRatio?: number
): {
  isLeaf: boolean;
  leafProb: number;
  cropId: string;
  diseaseId: string;
  speciesConfidence: number;
  diseaseConfidence: number;
  overallConfidence: number;
  topCandidates: Array<{ cropId: string; diseaseId: string; confidence: number; rationale: string }>;
  secondaryCropId?: string;
} {
  const { gateHead, cropHead, diseaseHead, cropToIdx, classIndicesByCrop, parsedClasses, artifact } = runtime;

  // 1) Leaf vs Non-Leaf Gate (with Trellis Vine Foliage Safeguard for outdoor field photos)
  const gateLogits = forwardHead(gateHead, features);
  const gateProbs = maskedSoftmax(gateLogits, gateHead.temperature);
  const leafProb = gateProbs[1];
  const trellisVineRescue =
    plantColorRatio !== undefined && plantColorRatio >= 0.34 && leafProb >= 0.24;
  if (leafProb < artifact.gateThreshold && !trellisVineRescue) {
    return {
      isLeaf: false,
      leafProb,
      cropId: 'unknown',
      diseaseId: 'unknown',
      speciesConfidence: 0,
      diseaseConfidence: 0,
      overallConfidence: 0,
      topCandidates: [],
    };
  }

  // Scope resolution
  const scopedCrops = getCropsForScope(scope);
  const lockedCrop = scope.startsWith('crop:') ? scopedCrops[0] : scope === 'rice_9' ? scopedCrops[0] : null;
  const scopedCropIndices = scopedCrops
    .map((c) => cropToIdx.get(c.id))
    .filter((idx): idx is number => typeof idx === 'number');

  // Always compute full crop probs to detect out-of-scope crop mismatch when crop-locked
  const cropLogits = forwardHead(cropHead, features);
  const globalCropProbs = maskedSoftmax(cropLogits, cropHead.temperature);
  let bestGlobalCropIdx = 0;
  for (let i = 1; i < globalCropProbs.length; i++) {
    if (globalCropProbs[i] > globalCropProbs[bestGlobalCropIdx]) bestGlobalCropIdx = i;
  }
  const bestGlobalCropId = artifact.crops[bestGlobalCropIdx];

  const candidateCropIndices =
    scopedCropIndices.length > 0 ? scopedCropIndices : artifact.crops.map((_, i) => i);
  const scopedCropProbs = maskedSoftmax(cropLogits, cropHead.temperature, candidateCropIndices);

  const rankedCrops = [...candidateCropIndices].sort((a, b) => scopedCropProbs[b] - scopedCropProbs[a]);
  const topCropIdx = rankedCrops[0];
  const secCropIdx = rankedCrops[1];
  const secondaryCropId = typeof secCropIdx === 'number' ? artifact.crops[secCropIdx] : undefined;

  let speciesConfidence = Math.round(scopedCropProbs[topCropIdx] * 100);
  if (lockedCrop) {
    // When user locked to a single crop, still check whether the model strongly thinks it belongs to a different crop!
    if (bestGlobalCropId !== lockedCrop.id && globalCropProbs[bestGlobalCropIdx] > 0.72) {
      speciesConfidence = Math.min(40, Math.round(globalCropProbs[cropToIdx.get(lockedCrop.id) ?? 0] * 100));
    } else {
      speciesConfidence = Math.max(82, Math.round(globalCropProbs[topCropIdx] * 100));
    }
  }

  const disLogits = forwardHead(diseaseHead, features);
  const disLogits2 = runtime.diseaseHead2 ? forwardHead(runtime.diseaseHead2, features) : null;

  // Precompute normalized cosine similarities if centroid blending is active
  let protoLogits: Float32Array | null = null;
  if (diseaseHead.centroids && diseaseHead.centroidBlend > 0) {
    protoLogits = new Float32Array(diseaseHead.outDim);
    let sq = 0;
    for (let i = 0; i < diseaseHead.inDim; i++) sq += features[i] * features[i];
    const invN = 1 / (Math.sqrt(sq) || 1);
    for (let c = 0; c < diseaseHead.outDim; c++) {
      const off = c * diseaseHead.inDim;
      let dot = 0;
      for (let i = 0; i < diseaseHead.inDim; i++) dot += features[i] * diseaseHead.centroids[off + i];
      protoLogits[c] = dot * invN;
    }
  }

  // Use the head's calibrated temperature directly (avoid artificial sharpening to 0.58 that inflates OOD certainty).
  const effDisTemp = Math.max(diseaseHead.temperature, 0.72);

  if (mode === 'fast' && !lockedCrop) {
    // Rapid Single-Pass: condition directly on top species candidate without Pass-2 ensemble overhead
    const topCropId = artifact.crops[topCropIdx];
    const topCropClasses = classIndicesByCrop.get(topCropId) || [];
    const disProbs1 = maskedSoftmax(disLogits, effDisTemp, topCropClasses);
    const protoProbs = protoLogits ? maskedSoftmax(protoLogits, 1 / diseaseHead.protoTemp, topCropClasses) : null;
    const blendW = protoProbs ? diseaseHead.centroidBlend : 0;
    const disProbs = new Float32Array(disProbs1.length);
    for (const idx of topCropClasses) {
      disProbs[idx] = protoProbs ? (1 - blendW) * disProbs1[idx] + blendW * protoProbs[idx] : disProbs1[idx];
    }

    const rankedCls = [...topCropClasses].sort((a, b) => disProbs[b] - disProbs[a]);
    const topClsIdx = rankedCls[0];
    const topInfo = parsedClasses[topClsIdx];
    const rawDConf = Math.round(disProbs[topClsIdx] * 100);
    // Single-trained-class crops cannot rule out untrained diseases — never report 100% certainty.
    const dConf = topCropClasses.length <= 1 ? Math.min(62, rawDConf) : rawDConf;
    const sConf = Math.round(scopedCropProbs[topCropIdx] * 100);
    return {
      isLeaf: true,
      leafProb,
      cropId: topInfo.cropId,
      diseaseId: topInfo.diseaseId,
      speciesConfidence: sConf,
      diseaseConfidence: dConf,
      overallConfidence: Math.round(Math.min(sConf, dConf) * 0.55 + dConf * 0.45),
      secondaryCropId,
      topCandidates: rankedCls.slice(0, 3).map((idx) => {
        const info = parsedClasses[idx];
        const rawC = Math.round(disProbs[idx] * 100);
        return {
          cropId: info.cropId,
          diseaseId: info.diseaseId,
          confidence: topCropClasses.length <= 1 ? Math.min(62, rawC) : rawC,
          rationale: `Single-pass joint pathology match for ${info.cropId} (${info.diseaseId}).`,
        };
      }),
    };
  }

  // Hierarchical 2-Pass (Precision):
  // Pass 1 evaluates top crop candidate (or top-2 when look-alike species margin < 0.76);
  // Pass 2 evaluates calibrated within-crop pathology likelihoods + ensemble & prototype blend!
  const candidateCropsForPass2 =
    !lockedCrop &&
    typeof secCropIdx === 'number' &&
    scopedCropProbs[topCropIdx] < 0.76
      ? [topCropIdx, secCropIdx]
      : [topCropIdx];

  interface ScoredCandidate {
    idx: number;
    cropId: string;
    diseaseId: string;
    jointProb: number;
    speciesConf: number;
    diseaseConf: number;
  }

  const scored: ScoredCandidate[] = [];
  for (const cIdx of candidateCropsForPass2) {
    const cId = artifact.crops[cIdx];
    const cProb = Math.max(0.01, scopedCropProbs[cIdx]);
    const allowedClassIndices = classIndicesByCrop.get(cId) || [];
    const withinCropProbs1 = maskedSoftmax(disLogits, effDisTemp, allowedClassIndices);
    const withinCropProbs2 =
      disLogits2 && runtime.diseaseHead2
        ? maskedSoftmax(disLogits2, Math.max(runtime.diseaseHead2.temperature, 0.72), allowedClassIndices)
        : null;
    const withinProtoProbs = protoLogits ? maskedSoftmax(protoLogits, 1 / diseaseHead.protoTemp, allowedClassIndices) : null;
    const blendW = withinProtoProbs ? diseaseHead.centroidBlend : 0;

    let expertProbs: Float32Array | null = null;
    const exp = runtime.cropExperts.get(cId);
    if (exp && runtime.expertBlend > 0 && exp.outDim === allowedClassIndices.length && exp.outDim > 1) {
      const expLogits = new Float32Array(exp.outDim);
      for (let o = 0; o < exp.outDim; o++) {
        let sum = exp.b[o];
        const off = o * exp.inDim;
        for (let i = 0; i < exp.inDim; i++) sum += exp.W[off + i] * features[i];
        expLogits[o] = sum;
      }
      expertProbs = maskedSoftmax(expLogits, Math.max(exp.temperature, 0.72));
    }

    for (let k = 0; k < allowedClassIndices.length; k++) {
      const idx = allowedClassIndices[k];
      const info = parsedClasses[idx];
      const mlpProb = withinCropProbs2 ? 0.5 * (withinCropProbs1[idx] + withinCropProbs2[idx]) : withinCropProbs1[idx];
      let dProb = withinProtoProbs ? (1 - blendW) * mlpProb + blendW * withinProtoProbs[idx] : mlpProb;
      if (expertProbs && runtime.expertBlend > 0) {
        dProb = (1 - runtime.expertBlend) * dProb + runtime.expertBlend * expertProbs[k];
      }
      const jointProb = Math.pow(cProb, 0.75) * dProb;
      const rawDisConf = Math.round(dProb * 100);
      const honestDisConf = allowedClassIndices.length <= 1 ? Math.min(62, rawDisConf) : rawDisConf;
      scored.push({
        idx,
        cropId: info.cropId,
        diseaseId: info.diseaseId,
        jointProb,
        speciesConf: lockedCrop ? speciesConfidence : Math.round(scopedCropProbs[cIdx] * 100),
        diseaseConf: honestDisConf,
      });
    }
  }

  scored.sort((a, b) => b.jointProb - a.jointProb);
  const best = scored[0];
  const combinedConfidence = Math.round(
    Math.min(best.speciesConf, best.diseaseConf) * 0.55 + best.diseaseConf * 0.45
  );

  const topCandidates = scored.slice(0, 3).map((item) => {
    const disDef = getDiseaseById(item.cropId, item.diseaseId);
    return {
      cropId: item.cropId,
      diseaseId: item.diseaseId,
      confidence: item.diseaseConf,
      rationale: disDef?.visualMarkers || `Stage-2 pathology score within ${item.cropId} taxonomy.`,
    };
  });

  return {
    isLeaf: true,
    leafProb,
    cropId: best.cropId,
    diseaseId: best.diseaseId,
    speciesConfidence: best.speciesConf,
    diseaseConfidence: best.diseaseConf,
    overallConfidence: Math.min(100, Math.max(0, combinedConfidence)),
    secondaryCropId,
    topCandidates,
  };
}

export async function classifyLeafLocal(
  base64Data: string,
  _mimeType: string,
  scope = 'all_37',
  mode: 'precision' | 'fast' = 'precision',
  meta: { originalWidth?: number; originalHeight?: number; filename?: string } = {}
): Promise<LocalClassificationOutput> {
  const start = Date.now();
  const runtime = await loadLocalModelRuntime();
  const imageBuffer = Buffer.from(base64Data, 'base64');

  // 1) Strict Foreground Quality + Journal Screening Gate
  const q = await analyzeImageQuality(imageBuffer, meta);
  const journalAudit = mergeJournalAudit({
    aiIssues: q.journalDefects,
    aiSummary: q.journalSummary,
    originalWidth: q.metrics.width,
    originalHeight: q.metrics.height,
    filename: meta.filename,
  });

  if (!q.passed) {
    return {
      isPlantLeaf: q.issueCode !== 'not_a_leaf',
      canIdentify: false,
      qualityIssueCode: q.issueCode,
      rejectionReason: q.rejectionReason,
      retakeTip: q.retakeTip,
      cropId: 'unknown',
      diseaseId: 'unknown',
      confidence: 0,
      likelihood: 'very_unlikely',
      speciesConfidence: 0,
      diseaseConfidence: 0,
      needsReview: false,
      pipelineUsed: mode === 'fast' ? 'rapid_single' : 'hierarchical_2pass',
      latencyMs: Date.now() - start,
      morphologicalFeatures: '',
      pathologyMarkers: '',
      lookAlikeNotes: '',
      careAction: '',
      subjectBox: q.metrics.subjectBox,
      severityPct: 0,
      backgroundIgnored: '',
      journalAudit,
      topCandidates: [],
    };
  }

  // 2) Feature Extraction (Multi-View ROI + Watermark Trim + Soft-Focus/Low-Light recovery) + Neural Inference
  const embedding = await extractEmbeddingFromBuffer(imageBuffer, {
    mildSharpen: q.metrics.centerSharpness < 12.0,
    boostLowLight: q.metrics.meanLuma < 85,
    ttaFlip: mode === 'precision',
    qualityMetrics: q.metrics,
  });
  const pred = classifyFeatureVector(runtime, embedding, scope, mode, q.metrics.plantColorRatio);

  if (!pred.isLeaf) {
    const gate = evaluateClassificationGate({
      isPlantLeaf: false,
      canIdentify: false,
      qualityIssueCode: 'not_a_leaf',
      rejectionReason: `Frame detected as non-leaf subject (${Math.round((1 - pred.leafProb) * 100)}% non-leaf confidence).`,
      retakeTip: 'Point the camera directly at a close-up plant leaf blade rather than fruits, stems, hands, or background.',
      speciesConfidence: 0,
      diseaseConfidence: 0,
      matched: false,
    });
    return {
      isPlantLeaf: false,
      canIdentify: false,
      qualityIssueCode: gate.issueCode,
      rejectionReason: gate.reason,
      retakeTip: gate.retakeTip,
      cropId: 'unknown',
      diseaseId: 'unknown',
      confidence: 0,
      likelihood: 'very_unlikely',
      speciesConfidence: 0,
      diseaseConfidence: 0,
      needsReview: false,
      pipelineUsed: mode === 'fast' ? 'rapid_single' : 'hierarchical_2pass',
      latencyMs: Date.now() - start,
      morphologicalFeatures: 'Non-leaf scene or fruit/background object detected.',
      pathologyMarkers: '',
      lookAlikeNotes: '',
      careAction: '',
      subjectBox: q.metrics.subjectBox,
      severityPct: 0,
      backgroundIgnored: '',
      journalAudit,
      topCandidates: [],
    };
  }

  const validated = validateTaxonomyIds(pred.cropId, pred.diseaseId);
  const cropDef = getCropById(validated.cropId);
  const disDef = getDiseaseById(validated.cropId, validated.diseaseId);
  const scopedCrops = getCropsForScope(scope);
  const isLocked = scope.startsWith('crop:') || scope === 'rice_9';

  const mismatchDetected =
    isLocked && scopedCrops[0] && pred.speciesConfidence < 50;

  const gate = evaluateClassificationGate({
    isPlantLeaf: true,
    canIdentify: !mismatchDetected,
    qualityIssueCode: mismatchDetected ? 'crop_mismatch' : 'none',
    rejectionReason: mismatchDetected
      ? `Leaf does not match active locked crop (${scopedCrops[0].label}).`
      : '',
    retakeTip: mismatchDetected
      ? `Switch dataset scope to Match Crop or upload a clear ${scopedCrops[0].label} leaf.`
      : '',
    speciesConfidence: pred.speciesConfidence,
    diseaseConfidence: pred.diseaseConfidence,
    matched: validated.matched,
  });

  const secCrop = pred.secondaryCropId ? getCropById(pred.secondaryCropId) : undefined;
  const cropLabel = cropDef?.label || validated.cropId;
  const diseaseLabel = disDef?.label || validated.diseaseId;
  const severityPct =
    validated.diseaseId === 'healthy'
      ? Math.min(5, q.metrics.severityPct)
      : Math.max(4, q.metrics.severityPct);

  return {
    isPlantLeaf: true,
    canIdentify: gate.accepted,
    qualityIssueCode: gate.issueCode,
    rejectionReason: gate.reason,
    retakeTip: gate.retakeTip,
    cropId: validated.cropId,
    diseaseId: validated.diseaseId,
    confidence: pred.overallConfidence,
    likelihood: confidenceToLikelihoodTier(pred.overallConfidence, gate.accepted),
    speciesConfidence: pred.speciesConfidence,
    diseaseConfidence: pred.diseaseConfidence,
    needsReview: !gate.accepted || pred.overallConfidence < 80,
    pipelineUsed: mode === 'fast' ? 'rapid_single' : 'hierarchical_2pass',
    latencyMs: Date.now() - start,
    morphologicalFeatures:
      cropDef?.leafMorphology || `${cropLabel} foliar blade inspected cleanly inside ROI.`,
    pathologyMarkers:
      disDef?.visualMarkers || `${diseaseLabel} visual symptom profile matched.`,
    lookAlikeNotes: secCrop
      ? `Checked against look-alike species ${secCrop.label} (${cropDef?.distinguishingTraits || ''})`
      : cropDef?.distinguishingTraits || 'Botanical species & pathology verified by hierarchical local head.',
    careAction: buildCareActionText(cropLabel, diseaseLabel, disDef?.pathogenType || 'fungal'),
    subjectBox: q.metrics.subjectBox,
    severityPct,
    backgroundIgnored:
      q.metrics.watermarkCornerScore > 0.055
        ? 'Camera watermark trimmed & background textures suppressed outside foreground ROI.'
        : q.metrics.backgroundClutterRatio > 0.2
          ? 'Peripheral foliage/background textures suppressed outside foreground ROI.'
          : 'Clean foreground focus.',
    journalAudit,
    topCandidates: pred.topCandidates,
  };
}

export async function identifyWholeCropPlantLocal(
  base64Data: string,
  _mimeType: string,
  scope = 'all_37'
): Promise<LocalWholePlantOutput> {
  const start = Date.now();
  const runtime = await loadLocalModelRuntime();
  const buf = Buffer.from(base64Data, 'base64');
  const q = await analyzeImageQuality(buf);
  if (!q.passed && q.issueCode !== 'too_far_low_detail') {
    return {
      isCropPlant: false,
      canIdentify: false,
      cropId: 'unknown',
      cropLabel: '',
      scientificName: '',
      alternativeCropId: 'none',
      confidence: 0,
      plantTraits: '',
      rejectionReason: q.rejectionReason,
      latencyMs: Date.now() - start,
    };
  }

  const effectiveScope = scope === 'rice_9' || scope.startsWith('crop:') ? 'all_37' : scope;
  const emb = await extractEmbeddingFromBuffer(buf);
  const pred = classifyFeatureVector(runtime, emb, effectiveScope, 'precision');

  if (!pred.isLeaf || pred.speciesConfidence < 62) {
    return {
      isCropPlant: pred.isLeaf,
      canIdentify: false,
      cropId: 'unknown',
      cropLabel: '',
      scientificName: '',
      alternativeCropId: pred.secondaryCropId || 'none',
      confidence: pred.speciesConfidence,
      plantTraits: '',
      rejectionReason: 'Unable to confirm whole-plant species reliably from this canopy angle.',
      latencyMs: Date.now() - start,
    };
  }

  const cropDef = getCropById(pred.cropId);
  return {
    isCropPlant: true,
    canIdentify: true,
    cropId: pred.cropId,
    cropLabel: cropDef?.label || pred.cropId,
    scientificName: cropDef?.scientificName || '',
    alternativeCropId: pred.secondaryCropId || 'none',
    confidence: pred.speciesConfidence,
    plantTraits: cropDef ? `${cropDef.label} (${cropDef.scientificName}) — ${cropDef.leafMorphology}` : pred.cropId,
    rejectionReason: '',
    latencyMs: Date.now() - start,
  };
}
