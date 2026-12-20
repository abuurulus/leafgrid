import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import sharp from 'sharp';
import { pipeline, RawImage, env } from '@huggingface/transformers';

import fsSync from 'node:fs';
const tmpOnnxCache = '/tmp/leafgrid_onnx_cache';
env.cacheDir = fsSync.existsSync(tmpOnnxCache)
  ? tmpOnnxCache
  : path.resolve(process.cwd(), '.onnx_cache');

const DATA_ROOT = path.resolve(process.cwd(), '.training_data');
const OUT_FILE = path.join(DATA_ROOT, 'features.jsonl');

interface FeatureRecord {
  relPath: string;
  cropId: string;
  diseaseId: string;
  split: 'train' | 'val' | 'test';
  flipped: boolean;
  aug?: 'orig' | 'flip' | 'mobile' | 'roi';
  embedding: number[]; // 1184 dims: [CLS(384), MeanPatch(384), CenterPatch(384)] + HSV32
}

function deterministicSplit(relPath: string): 'train' | 'val' | 'test' {
  const hash = crypto.createHash('sha256').update(relPath).digest();
  const bucket = ((hash[0] << 8) | hash[1]) % 100;
  // 70% train, 15% val, 15% zero-leakage held-out test
  if (bucket < 70) return 'train';
  if (bucket < 85) return 'val';
  return 'test';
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

function l2NormalizeArr(vec: Float32Array): Float32Array {
  const out = new Float32Array(vec.length);
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const n = Math.sqrt(sumSq) || 1;
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / n;
  return out;
}

function extractColorHist32(rgb: Buffer, width: number, height: number): number[] {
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
  const normed = l2NormalizeArr(raw);
  return Array.from(normed, (x) => Math.round(x * 10000) / 10000);
}

export function poolDinoFeaturesRich(tensorData: Float32Array, numTokens: number, dim: number): number[] {
  // Exact mirror of src/ml/localClassifier.ts poolDinoFeaturesRich (1152 dims)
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

  const nCls = l2NormalizeVecSimple(cls);
  const nMean = l2NormalizeVecSimple(meanPatch);
  const nCenter = centerCount > 0 ? l2NormalizeVecSimple(centerPatch) : nMean;

  const combined = new Float32Array(dim * 3);
  for (let d = 0; d < dim; d++) {
    combined[d] = nCls[d];
    combined[dim + d] = nMean[d];
    combined[dim * 2 + d] = nCenter[d];
  }
  const normed = l2NormalizeArr(combined);
  return Array.from(normed, (v) => Math.round(v * 100000) / 100000);
}

function l2NormalizeVecSimple(vec: Float32Array): Float32Array {
  return l2NormalizeArr(vec);
}

async function computeRoiCrop(absPath: string): Promise<{ left: number; top: number; width: number; height: number } | null> {
  const img = sharp(absPath).rotate();
  const meta = await img.metadata();
  const origW = meta.width || 0;
  const origH = meta.height || 0;
  if (origW < 80 || origH < 80) return null;

  const sz = 96;
  const { data } = await img.resize(sz, sz, { fit: 'fill' }).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const colE = new Float32Array(sz);
  const rowE = new Float32Array(sz);
  for (let y = 1; y < sz - 1; y++) {
    for (let x = 1; x < sz - 1; x++) {
      const o = (y * sz + x) * 3;
      const r = data[o], g = data[o + 1], b = data[o + 2];
      const inCenter = x >= sz * 0.18 && x <= sz * 0.82 && y >= sz * 0.18 && y <= sz * 0.82;
      const [h, s, v] = rgbToHsvFast(r, g, b);
      const isGreen = g > r * 0.98 && g > b * 1.04 && h >= 44 && h <= 168 && s >= 0.14 && v >= 0.12;
      const isWarm = h >= 14 && h <= 56 && s >= 0.25 && v >= 0.18 && r > b * 1.24;
      const w = isGreen ? (inCenter ? 1.5 : 0.7) : isWarm && inCenter ? 0.9 : 0;
      if (w > 0) {
        colE[x] += w;
        rowE[y] += w;
      }
    }
  }
  let pCol = 0, pRow = 0;
  for (let i = 0; i < sz; i++) {
    if (colE[i] > pCol) pCol = colE[i];
    if (rowE[i] > pRow) pRow = rowE[i];
  }
  let minX = sz, maxX = 0, minY = sz, maxY = 0;
  for (let i = 1; i < sz - 1; i++) {
    if (colE[i] >= Math.max(4, pCol * 0.18)) { if (i < minX) minX = i; if (i > maxX) maxX = i; }
    if (rowE[i] >= Math.max(4, pRow * 0.18)) { if (i < minY) minY = i; if (i > maxY) maxY = i; }
  }
  // Fallback center 76% zoom crop if leaf already fills whole frame or sparse green
  if (maxX <= minX + 14 || maxY <= minY + 14 || ((maxX - minX) * (maxY - minY)) / (sz * sz) > 0.78) {
    const left = Math.round(origW * 0.12);
    const top = Math.round(origH * 0.12);
    return { left, top, width: Math.max(48, origW - left * 2), height: Math.max(48, origH - top * 2) };
  }
  const left = Math.max(0, Math.round((minX / sz) * origW - origW * 0.05));
  const top = Math.max(0, Math.round((minY / sz) * origH - origH * 0.05));
  const right = Math.min(origW, Math.round((maxX / sz) * origW + origW * 0.05));
  const bottom = Math.min(origH, Math.round((maxY / sz) * origH + origH * 0.05));
  if (right - left < 48 || bottom - top < 48) return null;
  return { left, top, width: right - left, height: bottom - top };
}

async function listAllSamples(): Promise<Array<{ absPath: string; relPath: string; cropId: string; diseaseId: string }>> {
  const list: Array<{ absPath: string; relPath: string; cropId: string; diseaseId: string }> = [];
  const crops = (await fs.readdir(DATA_ROOT)).sort();
  for (const cropId of crops) {
    const cropPath = path.join(DATA_ROOT, cropId);
    const st = await fs.stat(cropPath);
    if (!st.isDirectory()) continue;
    const diseases = (await fs.readdir(cropPath)).sort();
    for (const diseaseId of diseases) {
      const dPath = path.join(cropPath, diseaseId);
      if (!(await fs.stat(dPath)).isDirectory()) continue;
      const files = (await fs.readdir(dPath)).filter((f) => /\.(jpe?g|png)$/i.test(f)).sort();
      for (const f of files) {
        const absPath = path.join(dPath, f);
        const relPath = `${cropId}/${diseaseId}/${f}`;
        list.push({ absPath, relPath, cropId, diseaseId });
      }
    }
  }
  return list;
}

async function main() {
  const args = process.argv.slice(2);
  const limitArg = args.find((a) => a.startsWith('--limit='));
  const limit = limitArg ? Number(limitArg.split('=')[1]) : 25000;
  const withFlip = !args.includes('--no-flip');
  const withMobileAug = !args.includes('--no-mobile-aug');
  const withRoi = !args.includes('--no-roi');

  console.log('=== LeafGrid DINOv2-1184 Feature Extractor (v2.0 Aspect-Safe + ROI) ===');
  const existingKeys = new Set<string>();
  try {
    const raw = await fs.readFile(OUT_FILE, 'utf8');
    for (const line of raw.split('\n')) {
      if (!line.trim()) continue;
      try {
        const parsed = JSON.parse(line) as { relPath: string; flipped?: boolean; aug?: string; embedding?: number[] };
        if (!parsed.embedding || parsed.embedding.length !== 1184) continue;
        const augTag = parsed.aug || (parsed.flipped ? 'flip' : 'orig');
        existingKeys.add(`${parsed.relPath}::${augTag}`);
      } catch {
        // skip partial line
      }
    }
  } catch {
    // No cache yet
  }

  const allSamples = await listAllSamples();
  const pending: Array<{
    absPath: string;
    relPath: string;
    cropId: string;
    diseaseId: string;
    split: 'train' | 'val' | 'test';
    aug: 'orig' | 'flip' | 'mobile' | 'roi';
  }> = [];

  for (const item of allSamples) {
    const split = deterministicSplit(item.relPath);
    if (!existingKeys.has(`${item.relPath}::orig`)) {
      pending.push({ ...item, split, aug: 'orig' });
    }
    if (withFlip && split === 'train' && !existingKeys.has(`${item.relPath}::flip`)) {
      pending.push({ ...item, split, aug: 'flip' });
    }
    if (withMobileAug && split === 'train' && !existingKeys.has(`${item.relPath}::mobile`)) {
      pending.push({ ...item, split, aug: 'mobile' });
    }
    if (withRoi && split === 'train' && item.cropId !== '_non_leaf' && !existingKeys.has(`${item.relPath}::roi`)) {
      pending.push({ ...item, split, aug: 'roi' });
    }
  }

  console.log(
    `Total images: ${allSamples.length} | Already cached 1184-d views: ${existingKeys.size} | Pending views: ${pending.length}`
  );
  if (pending.length === 0) {
    console.log('All feature views already cached!');
    return;
  }

  const slice = pending.slice(0, limit);
  console.log(`Loading Xenova/dinov2-small (q8) and processing ${slice.length} views...`);
  const extractor = await pipeline('image-feature-extraction', 'Xenova/dinov2-small', {
    dtype: 'q8',
  });

  const start = Date.now();
  const chunkLines: string[] = [];
  let done = 0;

  for (const job of slice) {
    try {
      let pipelineImg = sharp(job.absPath).rotate();
      if (job.aug === 'flip') {
        pipelineImg = pipelineImg.flop();
      } else if (job.aug === 'mobile') {
        const simBuf = await pipelineImg
          .blur(1.35)
          .modulate({ brightness: 0.86 })
          .jpeg({ quality: 58 })
          .toBuffer();
        pipelineImg = sharp(simBuf);
        if (done % 2 === 0) {
          pipelineImg = pipelineImg.sharpen({ sigma: 1.05 });
        }
      } else if (job.aug === 'roi') {
        const roiRect = await computeRoiCrop(job.absPath);
        if (roiRect) {
          pipelineImg = pipelineImg.extract(roiRect);
        }
      }
      const { data, info } = await pipelineImg
        .resize(224, 224, { fit: 'cover', position: 'centre' })
        .removeAlpha()
        .raw()
        .toBuffer({ resolveWithObject: true });

      const rawImg = new RawImage(new Uint8ClampedArray(data), info.width, info.height, 3);
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const out = (await (extractor as any)(rawImg)) as { data: Float32Array; dims: number[] };
      const numTokens = out.dims[1] || 257;
      const dim = out.dims[2] || 384;
      const dinoVec = poolDinoFeaturesRich(out.data, numTokens, dim);
      const colorHist = extractColorHist32(data, info.width, info.height);
      const embedding = [...dinoVec, ...colorHist]; // 1152 + 32 = 1184 dims!

      const rec: FeatureRecord = {
        relPath: job.relPath,
        cropId: job.cropId,
        diseaseId: job.diseaseId,
        split: job.split,
        flipped: job.aug !== 'orig',
        aug: job.aug,
        embedding,
      };
      chunkLines.push(JSON.stringify(rec));
      done++;

      if (chunkLines.length >= 100) {
        await fs.appendFile(OUT_FILE, chunkLines.join('\n') + '\n', 'utf8');
        chunkLines.length = 0;
        const rate = done / ((Date.now() - start) / 1000);
        console.log(`  Processed ${done}/${slice.length} (${rate.toFixed(1)} views/s)...`);
      }
    } catch (err) {
      console.warn(`  Skip ${job.relPath}:`, err instanceof Error ? err.message : err);
    }
  }

  if (chunkLines.length > 0) {
    await fs.appendFile(OUT_FILE, chunkLines.join('\n') + '\n', 'utf8');
  }

  const elapsed = ((Date.now() - start) / 1000).toFixed(1);
  console.log(`Chunk complete: +${done} views in ${elapsed}s. Remaining views: ${pending.length - slice.length}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
