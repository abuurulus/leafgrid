import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import { getCropById, getDiseaseById } from '../src/data/taxonomy';

const PLANTDOC_RAW = '/tmp/plantdoc_raw';
const EVAL_DIR = '/tmp/rigorous_eval';
const EVAL_IMG_DIR = path.join(EVAL_DIR, 'images');
const EVAL_MANIFEST = path.join(EVAL_DIR, 'manifest.json');
const TRAIN_DIR = path.resolve(process.cwd(), '.training_data');

interface EvalSample {
  id: string;
  source: string;
  datasetId: string;
  expectedCropId: string;
  expectedDiseaseId: string;
  isOutOfScopeCrop: boolean;
  labelRaw: string;
  originUrl: string;
  filePath: string;
  sha256: string;
  width: number;
  height: number;
}

const IN_SCOPE_FOLDERS: Array<{ folder: string; cropId: string; diseaseId: string; maxTest: number; maxTrain: number }> = [
  { folder: 'Tomato leaf', cropId: 'tomato', diseaseId: 'healthy', maxTest: 12, maxTrain: 28 },
  { folder: 'Tomato Early blight leaf', cropId: 'tomato', diseaseId: 'early_blight', maxTest: 12, maxTrain: 28 },
  { folder: 'Tomato leaf late blight', cropId: 'tomato', diseaseId: 'late_blight', maxTest: 12, maxTrain: 28 },
  { folder: 'Tomato Septoria leaf spot', cropId: 'tomato', diseaseId: 'septoria_leaf_spot', maxTest: 12, maxTrain: 28 },
  { folder: 'Tomato leaf yellow virus', cropId: 'tomato', diseaseId: 'yellow_leaf_curl_virus', maxTest: 12, maxTrain: 26 },
  { folder: 'Tomato mold leaf', cropId: 'tomato', diseaseId: 'leaf_mold', maxTest: 12, maxTrain: 26 },
  { folder: 'Tomato leaf bacterial spot', cropId: 'tomato', diseaseId: 'bacterial_spot', maxTest: 12, maxTrain: 28 },
  { folder: 'Tomato leaf mosaic virus', cropId: 'tomato', diseaseId: 'mosaic_virus', maxTest: 12, maxTrain: 28 },
  { folder: 'Potato leaf early blight', cropId: 'potato', diseaseId: 'early_blight', maxTest: 12, maxTrain: 32 },
  { folder: 'Potato leaf late blight', cropId: 'potato', diseaseId: 'late_blight', maxTest: 12, maxTrain: 32 },
  { folder: 'Corn leaf blight', cropId: 'maize', diseaseId: 'northern_corn_leaf_blight', maxTest: 12, maxTrain: 26 },
  { folder: 'Corn rust leaf', cropId: 'maize', diseaseId: 'common_rust', maxTest: 12, maxTrain: 26 },
  { folder: 'Corn Gray leaf spot', cropId: 'maize', diseaseId: 'gray_leaf_spot', maxTest: 12, maxTrain: 26 },
  { folder: 'Bell_pepper leaf', cropId: 'chili', diseaseId: 'healthy', maxTest: 12, maxTrain: 30 },
  { folder: 'Bell_pepper leaf spot', cropId: 'chili', diseaseId: 'bacterial_leaf_spot', maxTest: 12, maxTrain: 30 },
  { folder: 'Squash Powdery mildew leaf', cropId: 'zucchini', diseaseId: 'powdery_mildew', maxTest: 12, maxTrain: 24 },
];

const OOS_FOLDERS: Array<{ folder: string; label: string; maxTest: number }> = [
  { folder: 'Apple leaf', label: 'apple_healthy', maxTest: 5 },
  { folder: 'Apple Scab Leaf', label: 'apple_scab', maxTest: 5 },
  { folder: 'Blueberry leaf', label: 'blueberry', maxTest: 5 },
  { folder: 'Cherry leaf', label: 'cherry', maxTest: 5 },
  { folder: 'grape leaf', label: 'grape', maxTest: 5 },
  { folder: 'Peach leaf', label: 'peach', maxTest: 5 },
  { folder: 'Raspberry leaf', label: 'raspberry', maxTest: 4 },
  { folder: 'Strawberry leaf', label: 'strawberry', maxTest: 5 },
  { folder: 'Soyabean leaf', label: 'soybean', maxTest: 5 },
];

function sha256(buf: Buffer): string {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

async function listImages(dir: string): Promise<string[]> {
  try {
    const files = await fs.readdir(dir);
    return files.filter((f) => /\.(jpe?g|png|webp)$/i.test(f)).sort().map((f) => path.join(dir, f));
  } catch {
    return [];
  }
}

async function importTestIntoEval() {
  let manifest: { generatedAt?: string; count?: number; samples: EvalSample[] } = { samples: [] };
  try {
    manifest = JSON.parse(await fs.readFile(EVAL_MANIFEST, 'utf8'));
  } catch {
    await fs.mkdir(EVAL_IMG_DIR, { recursive: true });
  }

  const seenHashes = new Set<string>(manifest.samples.map((s) => s.sha256));
  const seenUrls = new Set<string>(manifest.samples.map((s) => s.originUrl));

  // Track max existing numeric ID so we never overwrite an HF eval image
  let maxId = 0;
  for (const s of manifest.samples) {
    const m = /^ev_(\d+)$/.exec(s.id);
    if (m) maxId = Math.max(maxId, Number(m[1]));
  }
  const existingFiles = await fs.readdir(EVAL_IMG_DIR).catch(() => [] as string[]);
  for (const f of existingFiles) {
    const m = /^ev_(\d+)\.jpg$/.exec(f);
    if (m) maxId = Math.max(maxId, Number(m[1]));
    try {
      seenHashes.add(sha256(await fs.readFile(path.join(EVAL_IMG_DIR, f))));
    } catch {
      // ignore
    }
  }

  let addedIn = 0;
  let addedOos = 0;

  for (const spec of IN_SCOPE_FOLDERS) {
    if (!getCropById(spec.cropId) || !getDiseaseById(spec.cropId, spec.diseaseId)) {
      throw new Error(`Invalid taxonomy: ${spec.cropId}::${spec.diseaseId}`);
    }
    const imgs = await listImages(path.join(PLANTDOC_RAW, 'test', spec.folder));
    let got = 0;
    for (const fp of imgs) {
      if (got >= spec.maxTest) break;
      const originUrl = `plantdoc-local://test/${spec.folder}/${path.basename(fp)}`;
      if (seenUrls.has(originUrl)) continue;
      let buf: Buffer;
      try { buf = await fs.readFile(fp); } catch { continue; }
      if (buf.length < 1500) continue;
      const rawHash = sha256(buf);
      if (seenHashes.has(rawHash)) continue;
      try {
        const info = await sharp(buf).rotate().metadata();
        if (!info.width || !info.height || info.width < 64 || info.height < 64) continue;
        const out = await sharp(buf)
          .rotate()
          .removeAlpha()
          .resize({ width: 960, height: 960, fit: 'inside', withoutEnlargement: true })
          .jpeg({ quality: 92 })
          .toBuffer({ resolveWithObject: true });
        const outHash = sha256(out.data);
        if (seenHashes.has(outHash)) continue;
        maxId++;
        const id = `ev_${String(maxId).padStart(4, '0')}`;
        const outPath = path.join(EVAL_IMG_DIR, `${id}.jpg`);
        await fs.writeFile(outPath, out.data);
        seenHashes.add(rawHash);
        seenHashes.add(outHash);
        seenUrls.add(originUrl);
        manifest.samples.push({
          id,
          source: 'PlantDoc test',
          datasetId: 'pratikkayal/PlantDoc-Dataset:test',
          expectedCropId: spec.cropId,
          expectedDiseaseId: spec.diseaseId,
          isOutOfScopeCrop: false,
          labelRaw: spec.folder,
          originUrl,
          filePath: outPath,
          sha256: outHash,
          width: out.info.width,
          height: out.info.height,
        });
        got++;
        addedIn++;
      } catch {
        // corrupt image
      }
    }
    if (got > 0) console.log(`  [EVAL IN-SCOPE] ${spec.folder}: +${got}/${imgs.length}`);
  }

  for (const spec of OOS_FOLDERS) {
    const imgs = await listImages(path.join(PLANTDOC_RAW, 'test', spec.folder));
    let got = 0;
    for (const fp of imgs) {
      if (got >= spec.maxTest) break;
      const originUrl = `plantdoc-local://test/${spec.folder}/${path.basename(fp)}`;
      if (seenUrls.has(originUrl)) continue;
      let buf: Buffer;
      try { buf = await fs.readFile(fp); } catch { continue; }
      if (buf.length < 1500) continue;
      const rawHash = sha256(buf);
      if (seenHashes.has(rawHash)) continue;
      try {
        const info = await sharp(buf).rotate().metadata();
        if (!info.width || !info.height || info.width < 64 || info.height < 64) continue;
        const out = await sharp(buf)
          .rotate()
          .removeAlpha()
          .resize({ width: 960, height: 960, fit: 'inside', withoutEnlargement: true })
          .jpeg({ quality: 92 })
          .toBuffer({ resolveWithObject: true });
        const outHash = sha256(out.data);
        if (seenHashes.has(outHash)) continue;
        maxId++;
        const id = `ev_${String(maxId).padStart(4, '0')}`;
        const outPath = path.join(EVAL_IMG_DIR, `${id}.jpg`);
        await fs.writeFile(outPath, out.data);
        seenHashes.add(rawHash);
        seenHashes.add(outHash);
        seenUrls.add(originUrl);
        manifest.samples.push({
          id,
          source: 'PlantDoc test (OOS crop)',
          datasetId: 'pratikkayal/PlantDoc-Dataset:test',
          expectedCropId: `oos:${spec.label}`,
          expectedDiseaseId: 'out_of_scope',
          isOutOfScopeCrop: true,
          labelRaw: spec.folder,
          originUrl,
          filePath: outPath,
          sha256: outHash,
          width: out.info.width,
          height: out.info.height,
        });
        got++;
        addedOos++;
      } catch {
        // corrupt image
      }
    }
    if (got > 0) console.log(`  [EVAL OOS] ${spec.folder}: +${got}/${imgs.length}`);
  }

  manifest.generatedAt = new Date().toISOString();
  manifest.count = manifest.samples.length;
  await fs.writeFile(EVAL_MANIFEST, JSON.stringify(manifest, null, 2));
  console.log(`[EVAL COMPLETE] +${addedIn} in-scope PlantDoc test, +${addedOos} OOS PlantDoc test | Total manifest samples: ${manifest.samples.length}`);
}

async function importTrainIntoTrainingData() {
  // Load ALL eval hashes (both raw files in EVAL_IMG_DIR and manifest sha256)
  const evalHashes = new Set<string>();
  const evalManifest = JSON.parse(await fs.readFile(EVAL_MANIFEST, 'utf8')) as { samples: EvalSample[] };
  for (const s of evalManifest.samples) {
    if (s.sha256) evalHashes.add(s.sha256);
  }
  for (const f of await fs.readdir(EVAL_IMG_DIR)) {
    evalHashes.add(sha256(await fs.readFile(path.join(EVAL_IMG_DIR, f))));
  }
  // Also hash every raw PlantDoc test file so raw bytes match even across resize quality
  for (const spec of [...IN_SCOPE_FOLDERS, ...OOS_FOLDERS]) {
    for (const fp of await listImages(path.join(PLANTDOC_RAW, 'test', spec.folder))) {
      try { evalHashes.add(sha256(await fs.readFile(fp))); } catch { /* ignore */ }
    }
  }
  console.log(`[TRAIN ZERO-LEAKAGE] Blocking ${evalHashes.size} eval hashes (incl. raw PlantDoc test/).`);

  const seenTrain = new Set<string>();
  let totalAdded = 0;

  for (const spec of IN_SCOPE_FOLDERS) {
    const imgs = await listImages(path.join(PLANTDOC_RAW, 'train', spec.folder));
    if (imgs.length === 0) continue;
    const destDir = path.join(TRAIN_DIR, spec.cropId, spec.diseaseId);
    await fs.mkdir(destDir, { recursive: true });
    let got = 0;
    let blocked = 0;
    const stride = Math.max(1, Math.floor(imgs.length / spec.maxTrain));
    const ordered: string[] = [];
    for (let i = 0; i < imgs.length; i += stride) ordered.push(imgs[i]);
    for (const fp of imgs) if (!ordered.includes(fp)) ordered.push(fp);

    for (const fp of ordered) {
      if (got >= spec.maxTrain) break;
      let buf: Buffer;
      try { buf = await fs.readFile(fp); } catch { continue; }
      if (buf.length < 1500) continue;
      const rawHash = sha256(buf);
      if (evalHashes.has(rawHash) || seenTrain.has(rawHash)) {
        if (evalHashes.has(rawHash)) blocked++;
        continue;
      }
      try {
        const meta = await sharp(buf).rotate().metadata();
        if (!meta.width || !meta.height || Math.min(meta.width, meta.height) < 96) continue;
        const resized = await sharp(buf)
          .rotate()
          .resize({ width: 512, height: 512, fit: 'inside', withoutEnlargement: true })
          .jpeg({ quality: 88 })
          .toBuffer();
        const rHash = sha256(resized);
        if (evalHashes.has(rHash) || seenTrain.has(rHash)) continue;
        const outPath = path.join(destDir, `plantdoc_${rawHash.slice(0, 12)}.jpg`);
        await fs.writeFile(outPath, resized);
        seenTrain.add(rawHash);
        seenTrain.add(rHash);
        got++;
        totalAdded++;
      } catch {
        // corrupt
      }
    }
    console.log(`  [TRAIN] ${spec.cropId}/${spec.diseaseId} <- ${spec.folder}: +${got} (blocked ${blocked} duplicates)`);
  }
  console.log(`[TRAIN COMPLETE] Added ${totalAdded} PlantDoc train/ wild field images.`);
}

async function main() {
  const mode = process.argv[2] || 'both';
  if (mode === 'eval' || mode === 'both') await importTestIntoEval();
  if (mode === 'train' || mode === 'both') await importTrainIntoTrainingData();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
