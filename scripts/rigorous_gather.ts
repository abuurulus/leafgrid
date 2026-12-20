import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import { VERIFIED_WEB_BENCHMARK_CORPUS } from '../src/data/webBenchmarkCorpus';
import { getCropById, getDiseaseById } from '../src/data/taxonomy';

const OUT_DIR = '/tmp/rigorous_eval';
const IMG_DIR = path.join(OUT_DIR, 'images');
const MANIFEST_PATH = path.join(OUT_DIR, 'manifest.json');
const UA = 'LeafGrid-RigorousEval/1.0 (https://leafgrid.app; plant-pathology-audit)';

export interface EvalSample {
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

const seenHashes = new Set<string>();
const seenUrls = new Set<string>();
const samples: EvalSample[] = [];

const EXCLUDED_WIKI_TOKENS = VERIFIED_WEB_BENCHMARK_CORPUS.map((e) => {
  try {
    return decodeURIComponent(path.basename(new URL(e.imageUrl).pathname)).toLowerCase();
  } catch {
    return '';
  }
}).filter(Boolean);

function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}

async function fetchBuffer(url: string, timeoutMs = 15000): Promise<Buffer | null> {
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const res = await fetch(url, {
        headers: { 'User-Agent': UA, Accept: 'image/*,*/*;q=0.8' },
        signal: AbortSignal.timeout(timeoutMs),
        redirect: 'follow',
      });
      if (res.status === 429) {
        await sleep(1500 * (attempt + 1));
        continue;
      }
      if (!res.ok) return null;
      const buf = Buffer.from(await res.arrayBuffer());
      if (buf.length < 1500) return null;
      return buf;
    } catch {
      await sleep(600);
    }
  }
  return null;
}

async function fetchJson<T>(url: string, timeoutMs = 15000): Promise<T | null> {
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const res = await fetch(url, {
        headers: { 'User-Agent': UA, Accept: 'application/json' },
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (res.status === 429) {
        await sleep(1500 * (attempt + 1));
        continue;
      }
      if (!res.ok) return null;
      return (await res.json()) as T;
    } catch {
      await sleep(500);
    }
  }
  return null;
}

function assertTaxonomyValid(cropId: string, diseaseId: string, isOutOfScopeCrop: boolean) {
  if (isOutOfScopeCrop) return;
  const crop = getCropById(cropId);
  if (!crop) throw new Error(`Invalid taxonomy cropId: ${cropId}`);
  const dis = getDiseaseById(cropId, diseaseId);
  if (!dis) throw new Error(`Invalid taxonomy diseaseId: ${cropId}::${diseaseId}`);
}

async function saveImageSample(meta: {
  source: string;
  datasetId: string;
  expectedCropId: string;
  expectedDiseaseId: string;
  isOutOfScopeCrop?: boolean;
  labelRaw: string;
  originUrl: string;
  buf: Buffer;
}): Promise<boolean> {
  const isOos = Boolean(meta.isOutOfScopeCrop);
  assertTaxonomyValid(meta.expectedCropId, meta.expectedDiseaseId, isOos);

  if (seenUrls.has(meta.originUrl)) return false;

  const sha256 = crypto.createHash('sha256').update(meta.buf).digest('hex');
  if (seenHashes.has(sha256)) return false;

  // Decode and normalize to crisp JPEG (max 960px side) so inference is fast & deterministic
  let jpegBuf: Buffer;
  let width = 0;
  let height = 0;
  try {
    const info = await sharp(meta.buf).rotate().metadata();
    if (!info.width || !info.height || info.width < 64 || info.height < 64) return false;
    const out = await sharp(meta.buf)
      .rotate()
      .removeAlpha()
      .resize({ width: 960, height: 960, fit: 'inside', withoutEnlargement: true })
      .jpeg({ quality: 92 })
      .toBuffer({ resolveWithObject: true });
    jpegBuf = out.data;
    width = out.info.width;
    height = out.info.height;
  } catch {
    return false;
  }

  seenHashes.add(sha256);
  seenUrls.add(meta.originUrl);
  const id = `ev_${String(samples.length + 1).padStart(4, '0')}`;
  const filePath = path.join(IMG_DIR, `${id}.jpg`);
  await fs.writeFile(filePath, jpegBuf);
  samples.push({
    id,
    source: meta.source,
    datasetId: meta.datasetId,
    expectedCropId: meta.expectedCropId,
    expectedDiseaseId: meta.expectedDiseaseId,
    isOutOfScopeCrop: isOos,
    labelRaw: meta.labelRaw,
    originUrl: meta.originUrl,
    filePath,
    sha256,
    width,
    height,
  });
  return true;
}

// ---------------------------------------------------------------------------
// Source A: pratikkayal/PlantDoc-Dataset OFFICIAL test/ split (train/ was used in training)
// ---------------------------------------------------------------------------
async function gatherPlantDocTest() {
  console.log('\n[Source A] Gathering pratikkayal/PlantDoc-Dataset test/ split...');
  const inScopeFolders: Array<{ folder: string; cropId: string; diseaseId: string; max: number }> = [
    { folder: 'Tomato leaf', cropId: 'tomato', diseaseId: 'healthy', max: 10 },
    { folder: 'Tomato Early blight leaf', cropId: 'tomato', diseaseId: 'early_blight', max: 10 },
    { folder: 'Tomato leaf late blight', cropId: 'tomato', diseaseId: 'late_blight', max: 10 },
    { folder: 'Tomato Septoria leaf spot', cropId: 'tomato', diseaseId: 'septoria_leaf_spot', max: 10 },
    { folder: 'Tomato leaf yellow virus', cropId: 'tomato', diseaseId: 'yellow_leaf_curl_virus', max: 10 },
    { folder: 'Tomato mold leaf', cropId: 'tomato', diseaseId: 'leaf_mold', max: 10 },
    { folder: 'Tomato leaf bacterial spot', cropId: 'tomato', diseaseId: 'bacterial_spot', max: 10 },
    { folder: 'Tomato leaf mosaic virus', cropId: 'tomato', diseaseId: 'mosaic_virus', max: 10 },
    { folder: 'Potato leaf early blight', cropId: 'potato', diseaseId: 'early_blight', max: 10 },
    { folder: 'Potato leaf late blight', cropId: 'potato', diseaseId: 'late_blight', max: 10 },
    { folder: 'Corn leaf blight', cropId: 'maize', diseaseId: 'northern_corn_leaf_blight', max: 10 },
    { folder: 'Corn rust leaf', cropId: 'maize', diseaseId: 'common_rust', max: 10 },
    { folder: 'Corn Gray leaf spot', cropId: 'maize', diseaseId: 'gray_leaf_spot', max: 10 },
    { folder: 'Bell_pepper leaf', cropId: 'chili', diseaseId: 'healthy', max: 10 },
    { folder: 'Bell_pepper leaf spot', cropId: 'chili', diseaseId: 'bacterial_leaf_spot', max: 10 },
    { folder: 'Squash Powdery mildew leaf', cropId: 'zucchini', diseaseId: 'powdery_mildew', max: 10 },
  ];

  const oosFolders: Array<{ folder: string; label: string; max: number }> = [
    { folder: 'Apple leaf', label: 'apple_healthy', max: 4 },
    { folder: 'Apple Scab Leaf', label: 'apple_scab', max: 4 },
    { folder: 'Blueberry leaf', label: 'blueberry', max: 4 },
    { folder: 'Cherry leaf', label: 'cherry', max: 4 },
    { folder: 'grape leaf', label: 'grape', max: 4 },
    { folder: 'Peach leaf', label: 'peach', max: 4 },
    { folder: 'Strawberry leaf', label: 'strawberry', max: 4 },
    { folder: 'Soyabean leaf', label: 'soybean', max: 4 },
  ];

  let added = 0;
  for (const spec of [...inScopeFolders, ...oosFolders.map((o) => ({ ...o, cropId: `oos:${o.label}`, diseaseId: 'out_of_scope', isOos: true }))]) {
    const apiUrl = `https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/contents/test/${encodeURIComponent(spec.folder)}?ref=master`;
    const items = await fetchJson<Array<{ name: string; type: string; download_url?: string }>>(apiUrl);
    if (!Array.isArray(items)) {
      console.log(`  skip ${spec.folder}: GitHub API unavailable`);
      continue;
    }
    const imgs = items.filter((it) => it.type === 'file' && it.download_url && /\.(jpe?g|png|webp)$/i.test(it.name));
    let got = 0;
    for (const it of imgs) {
      if (got >= spec.max) break;
      const buf = await fetchBuffer(it.download_url!, 12000);
      if (!buf) continue;
      const isOos = 'isOos' in spec && Boolean(spec.isOos);
      const ok = await saveImageSample({
        source: isOos ? 'PlantDoc test (OOS crop)' : 'PlantDoc test',
        datasetId: 'pratikkayal/PlantDoc-Dataset:test',
        expectedCropId: spec.cropId,
        expectedDiseaseId: spec.diseaseId,
        isOutOfScopeCrop: isOos,
        labelRaw: spec.folder,
        originUrl: it.download_url!,
        buf,
      });
      if (ok) {
        got++;
        added++;
      }
    }
    console.log(`  ${spec.folder}: +${got}/${imgs.length}`);
  }
  console.log(`[Source A] Total added: ${added}`);
}

// ---------------------------------------------------------------------------
// Generic HF Datasets Server strided collector
// ---------------------------------------------------------------------------
interface HfDatasetSpec {
  sourceLabel: string;
  repo: string;
  split: string;
  totalRows: number;
  labelNames: string[];
  labelMap: Record<string, { cropId: string; diseaseId: string; max: number }>;
  sampleOffsets: number[];
  pageSize: number;
}

async function gatherHfDataset(spec: HfDatasetSpec) {
  console.log(`\n[HF] Gathering ${spec.sourceLabel} (${spec.repo})...`);
  const counts = new Map<string, number>();
  let added = 0;

  for (const offset of spec.sampleOffsets) {
    const allDone = Object.entries(spec.labelMap).every(([raw, m]) => (counts.get(raw) || 0) >= m.max);
    if (allDone) break;

    const length = Math.min(spec.pageSize, Math.max(0, spec.totalRows - offset));
    if (length <= 0) continue;

    const url = `https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent(spec.repo)}&config=default&split=${encodeURIComponent(spec.split)}&offset=${offset}&length=${length}`;
    const data = await fetchJson<{
      rows?: Array<{
        row_idx: number;
        row: {
          image?: { src?: string };
          img?: { src?: string };
          label?: number | string;
          labels?: number | string;
          class?: number | string;
        };
      }>;
    }>(url, 15000);

    if (!data?.rows?.length) continue;

    const tasks: Array<{ row_idx: number; labelName: string; target: { cropId: string; diseaseId: string; max: number }; src: string }> = [];
    for (const entry of data.rows) {
      const r = entry.row;
      const rawVal = r.label ?? r.labels ?? r.class;
      const labelName =
        typeof rawVal === 'number'
          ? spec.labelNames[rawVal] || String(rawVal)
          : String(rawVal ?? '');
      const target = spec.labelMap[labelName];
      if (!target) continue;
      if ((counts.get(labelName) || 0) >= target.max) continue;
      const src = r.image?.src || r.img?.src;
      if (!src || !src.startsWith('https://')) continue;
      tasks.push({ row_idx: entry.row_idx, labelName, target, src });
    }

    await Promise.all(
      tasks.slice(0, 60).map(async (t) => {
        if ((counts.get(t.labelName) || 0) >= t.target.max) return;
        const buf = await fetchBuffer(t.src, 10000);
        if (!buf) return;
        if ((counts.get(t.labelName) || 0) >= t.target.max) return;
        const ok = await saveImageSample({
          source: spec.sourceLabel,
          datasetId: spec.repo,
          expectedCropId: t.target.cropId,
          expectedDiseaseId: t.target.diseaseId,
          labelRaw: t.labelName,
          originUrl: `${spec.repo}#row=${t.row_idx}`,
          buf,
        });
        if (ok) {
          counts.set(t.labelName, (counts.get(t.labelName) || 0) + 1);
          added++;
        }
      })
    );
    await sleep(300);
  }

  await fs.writeFile(MANIFEST_PATH, JSON.stringify({ generatedAt: new Date().toISOString(), count: samples.length, samples }, null, 2));
  console.log(`[HF] ${spec.sourceLabel}: +${added} |`, Object.fromEntries(counts.entries()));
}

function makeEvenOffsets(total: number, numPages: number, pageSize: number): number[] {
  if (total <= pageSize) return [0];
  const maxStart = Math.max(0, total - pageSize);
  const out: number[] = [];
  for (let i = 0; i < numPages; i++) {
    const off = Math.floor((i * maxStart) / Math.max(1, numPages - 1));
    if (!out.includes(off)) out.push(off);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Source I: Fresh Wikimedia Commons field images across diverse crops
// ---------------------------------------------------------------------------
async function gatherFreshWikimedia() {
  console.log('\n[Wikimedia] Gathering fresh unseen web field images...');
  const queries: Array<{ cropId: string; diseaseId: string; q: string; max: number }> = [
    { cropId: 'mango', diseaseId: 'anthracnose', q: 'mango anthracnose leaf', max: 2 },
    { cropId: 'mango', diseaseId: 'healthy', q: 'Mangifera indica leaves', max: 2 },
    { cropId: 'mango', diseaseId: 'powdery_mildew', q: 'mango powdery mildew leaf', max: 2 },
    { cropId: 'guava', diseaseId: 'healthy', q: 'Psidium guajava leaf', max: 2 },
    { cropId: 'papaya', diseaseId: 'healthy', q: 'Carica papaya leaf', max: 2 },
    { cropId: 'banana', diseaseId: 'healthy', q: 'Musa acuminata leaf green', max: 2 },
    { cropId: 'cucumber', diseaseId: 'downy_mildew', q: 'Pseudoperonospora cubensis cucumber leaf', max: 2 },
    { cropId: 'cucumber', diseaseId: 'powdery_mildew', q: 'cucumber powdery mildew leaf', max: 2 },
    { cropId: 'cucumber', diseaseId: 'healthy', q: 'Cucumis sativus leaf', max: 2 },
    { cropId: 'pumpkin', diseaseId: 'downy_mildew', q: 'pumpkin downy mildew leaf', max: 2 },
    { cropId: 'pumpkin', diseaseId: 'healthy', q: 'Cucurbita moschata leaf', max: 2 },
    { cropId: 'cabbage', diseaseId: 'black_rot', q: 'Xanthomonas campestris cabbage leaf', max: 2 },
    { cropId: 'cabbage', diseaseId: 'healthy', q: 'Brassica oleracea capitata leaf', max: 2 },
    { cropId: 'cauliflower', diseaseId: 'healthy', q: 'cauliflower leaf plant', max: 2 },
    { cropId: 'okra', diseaseId: 'yellow_vein_mosaic_virus', q: 'okra yellow vein mosaic leaf', max: 2 },
    { cropId: 'okra', diseaseId: 'healthy', q: 'Abelmoschus esculentus leaf', max: 2 },
    { cropId: 'lemon', diseaseId: 'citrus_canker', q: 'citrus canker lemon leaf', max: 2 },
    { cropId: 'lemon', diseaseId: 'healthy', q: 'Citrus limon leaf', max: 2 },
    { cropId: 'sugarcane', diseaseId: 'healthy', q: 'Saccharum officinarum leaf', max: 2 },
    { cropId: 'groundnut', diseaseId: 'early_leaf_spot', q: 'Arachis hypogaea leaf spot', max: 2 },
    { cropId: 'groundnut', diseaseId: 'healthy', q: 'Arachis hypogaea leaves', max: 2 },
    { cropId: 'jackfruit', diseaseId: 'healthy', q: 'Artocarpus heterophyllus leaf', max: 2 },
    { cropId: 'rice', diseaseId: 'blast', q: 'Magnaporthe oryzae rice leaf blast', max: 2 },
    { cropId: 'rice', diseaseId: 'brown_spot', q: 'Bipolaris oryzae rice brown spot leaf', max: 2 },
    { cropId: 'rice', diseaseId: 'sheath_blight', q: 'Rhizoctonia solani rice sheath blight', max: 2 },
    { cropId: 'potato', diseaseId: 'early_blight', q: 'Alternaria solani potato leaf', max: 2 },
    { cropId: 'potato', diseaseId: 'healthy', q: 'Solanum tuberosum leaf', max: 2 },
    { cropId: 'tomato', diseaseId: 'late_blight', q: 'Phytophthora infestans tomato leaf', max: 2 },
    { cropId: 'tomato', diseaseId: 'septoria_leaf_spot', q: 'Septoria lycopersici tomato leaf', max: 2 },
    { cropId: 'wheat', diseaseId: 'healthy', q: 'Triticum aestivum green leaf', max: 2 },
    { cropId: 'maize', diseaseId: 'healthy', q: 'Zea mays leaf green', max: 2 },
    { cropId: 'cotton', diseaseId: 'healthy', q: 'Gossypium hirsutum leaf', max: 2 },
    { cropId: 'bean', diseaseId: 'angular_leaf_spot', q: 'Pseudocercospora griseola bean leaf', max: 2 },
  ];

  let added = 0;
  for (const qSpec of queries) {
    const api =
      `https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch=${encodeURIComponent(
        `${qSpec.q} filetype:bitmap`
      )}&gsrlimit=8&prop=imageinfo&iiprop=url|mime|size&iiurlwidth=960&format=json`;
    const data = await fetchJson<{
      query?: {
        pages?: Record<
          string,
          {
            title?: string;
            imageinfo?: Array<{ url?: string; thumburl?: string; mime?: string; width?: number; height?: number }>;
          }
        >;
      };
    }>(api, 12000);
    await sleep(450);

    const pages = Object.values(data?.query?.pages || {});
    let got = 0;
    for (const pg of pages) {
      if (got >= qSpec.max) break;
      const title = (pg.title || '').toLowerCase();
      if (/diagram|drawing|illustration|map|chart|logo|icon|fruit|seed|flower|root|stem|tuber|whole plant|harvest|market|food|recipe|cookbook/.test(title)) {
        continue;
      }
      if (!/leaf|leaves|foliage|blight|rust|mildew|spot|canker|mosaic|sigatoka|blast|smut|scab|lesion/.test(title)) {
        continue;
      }
      const info = pg.imageinfo?.[0];
      if (!info || !info.mime || !/^image\/(jpeg|png|webp)$/i.test(info.mime)) continue;
      if ((info.width || 0) < 320 || (info.height || 0) < 240) continue;
      const imgUrl = info.thumburl || info.url;
      if (!imgUrl) continue;
      const baseLower = decodeURIComponent(path.basename(new URL(imgUrl).pathname)).toLowerCase();
      if (EXCLUDED_WIKI_TOKENS.some((ex) => ex && baseLower.includes(ex.slice(0, 22)))) continue;

      const buf = await fetchBuffer(imgUrl, 12000);
      await sleep(450);
      if (!buf) continue;

      const ok = await saveImageSample({
        source: 'Wikimedia Commons (fresh)',
        datasetId: 'wikimedia-commons-fresh',
        expectedCropId: qSpec.cropId,
        expectedDiseaseId: qSpec.diseaseId,
        labelRaw: pg.title || qSpec.q,
        originUrl: imgUrl,
        buf,
      });
      if (ok) {
        got++;
        added++;
      }
    }
    if (got > 0) console.log(`  ${qSpec.cropId}::${qSpec.diseaseId} -> +${got}`);
  }
  console.log(`[Wikimedia] Total added: ${added}`);
}

async function main() {
  await fs.rm(OUT_DIR, { recursive: true, force: true });
  await fs.mkdir(IMG_DIR, { recursive: true });

  await gatherPlantDocTest();

  // Source B: Rice India (5,932 rows, 4 classes)
  await gatherHfDataset({
    sourceLabel: 'AgML Rice India',
    repo: 'Project-AgML/rice_leaf_disease_classification_india',
    split: 'train',
    totalRows: 5932,
    labelNames: ['Bacterialblight', 'Blast', 'Brownspot', 'Tungro'],
    labelMap: {
      Bacterialblight: { cropId: 'rice', diseaseId: 'bacterial_leaf_blight', max: 14 },
      Blast: { cropId: 'rice', diseaseId: 'blast', max: 14 },
      Brownspot: { cropId: 'rice', diseaseId: 'brown_spot', max: 14 },
      Tungro: { cropId: 'rice', diseaseId: 'tungro', max: 14 },
    },
    sampleOffsets: makeEvenOffsets(5932, 6, 80),
    pageSize: 80,
  });

  // Source C: Rice 2 (1,914 rows, 3 classes)
  await gatherHfDataset({
    sourceLabel: 'AgML Rice 2',
    repo: 'Project-AgML/rice_leaf_disease_classification_2',
    split: 'train',
    totalRows: 1914,
    labelNames: ['Bacterial leaf blight', 'Brown spot', 'Leaf Blast'],
    labelMap: {
      'Bacterial leaf blight': { cropId: 'rice', diseaseId: 'bacterial_leaf_blight', max: 12 },
      'Brown spot': { cropId: 'rice', diseaseId: 'brown_spot', max: 12 },
      'Leaf Blast': { cropId: 'rice', diseaseId: 'blast', max: 12 },
    },
    sampleOffsets: makeEvenOffsets(1914, 5, 80),
    pageSize: 80,
  });

  // Source D: Ethiopia real-field wheat stripe rust (407 rows, 3 classes!)
  await gatherHfDataset({
    sourceLabel: 'Inria Ethiopia Wheat',
    repo: 'InriaXagriscienceFM/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification',
    split: 'train',
    totalRows: 407,
    labelNames: ['Healthy', 'septoria', 'stripe_rust'],
    labelMap: {
      Healthy: { cropId: 'wheat', diseaseId: 'healthy', max: 15 },
      septoria: { cropId: 'wheat', diseaseId: 'septoria_tritici_blotch', max: 14 },
      stripe_rust: { cropId: 'wheat', diseaseId: 'yellow_stripe_rust', max: 14 },
    },
    sampleOffsets: makeEvenOffsets(407, 5, 90),
    pageSize: 90,
  });

  // Source E: AgML plant_leaf_disease_classification (Eggplant & Tomato)
  await gatherHfDataset({
    sourceLabel: 'AgML Plant Leaf (Eggplant/Tomato)',
    repo: 'Project-AgML/plant_leaf_disease_classification',
    split: 'train',
    totalRows: 12786,
    labelNames: [
      'Anthracnose', 'Anthracnose lesions', 'Black Rot', 'Downey mildew', 'Downy mildew',
      'Eggplant Cercopora leaf spot', 'Eggplant begomovirus', 'Eggplant fresh leaf',
      'Eggplant verticillium wilt', 'Fresh leaf', 'Fusarium wilt', 'Mosaic virus',
      'Tomato Bacterial spot', 'Tomato Fresh leaf', 'Tomato leaf curl virus', 'Tomato spotted wilt',
    ],
    labelMap: {
      'Eggplant Cercopora leaf spot': { cropId: 'eggplant', diseaseId: 'cercospora_leaf_spot', max: 12 },
      'Eggplant fresh leaf': { cropId: 'eggplant', diseaseId: 'healthy', max: 12 },
      'Eggplant verticillium wilt': { cropId: 'eggplant', diseaseId: 'verticillium_wilt', max: 12 },
      'Tomato Bacterial spot': { cropId: 'tomato', diseaseId: 'bacterial_spot', max: 10 },
      'Tomato Fresh leaf': { cropId: 'tomato', diseaseId: 'healthy', max: 10 },
      'Tomato leaf curl virus': { cropId: 'tomato', diseaseId: 'yellow_leaf_curl_virus', max: 10 },
    },
    sampleOffsets: makeEvenOffsets(12786, 8, 90),
    pageSize: 90,
  });

  // Source G: tomatica/tomato-leaf-disease (1,849 rows, 6 classes)
  await gatherHfDataset({
    sourceLabel: 'Tomatica Tomato',
    repo: 'tomatica/tomato-leaf-disease',
    split: 'train',
    totalRows: 1849,
    labelNames: ['bacterial_spot', 'early_blight', 'healthy', 'late_blight', 'mosaic_virus', 'septoria_leaf_spot'],
    labelMap: {
      bacterial_spot: { cropId: 'tomato', diseaseId: 'bacterial_spot', max: 8 },
      early_blight: { cropId: 'tomato', diseaseId: 'early_blight', max: 8 },
      healthy: { cropId: 'tomato', diseaseId: 'healthy', max: 8 },
      late_blight: { cropId: 'tomato', diseaseId: 'late_blight', max: 8 },
      mosaic_virus: { cropId: 'tomato', diseaseId: 'mosaic_virus', max: 8 },
      septoria_leaf_spot: { cropId: 'tomato', diseaseId: 'septoria_leaf_spot', max: 8 },
    },
    sampleOffsets: makeEvenOffsets(1849, 6, 80),
    pageSize: 80,
  });

  // Source H: yashalnawaid/cosev-cotton-leaf-clean (485 rows, real cotton)
  await gatherHfDataset({
    sourceLabel: 'COSEV Cotton',
    repo: 'yashalnawaid/cosev-cotton-leaf-clean',
    split: 'data',
    totalRows: 485,
    labelNames: ['curl_stage1', 'curl_stage1+curl_stage2+sooty', 'curl_stage1+sooty', 'curl_stage2', 'curl_stage2+sooty', 'healthy', 'leaf_enation'],
    labelMap: {
      healthy: { cropId: 'cotton', diseaseId: 'healthy', max: 14 },
    },
    sampleOffsets: makeEvenOffsets(485, 5, 90),
    pageSize: 90,
  });

  await gatherFreshWikimedia();

  await fs.writeFile(MANIFEST_PATH, JSON.stringify({ generatedAt: new Date().toISOString(), count: samples.length, samples }, null, 2));

  // Print clean summary
  const bySource: Record<string, number> = {};
  const byCrop: Record<string, number> = {};
  for (const s of samples) {
    bySource[s.source] = (bySource[s.source] || 0) + 1;
    if (!s.isOutOfScopeCrop) byCrop[s.expectedCropId] = (byCrop[s.expectedCropId] || 0) + 1;
  }
  console.log('\n=== GATHER COMPLETE ===');
  console.log('Total unique validated images:', samples.length);
  console.log('By source:', bySource);
  console.log('In-scope crops:', Object.keys(byCrop).length, byCrop);
  console.log('Manifest saved:', MANIFEST_PATH);
}

main().catch((err) => {
  console.error('GATHER FAILED:', err);
  process.exit(1);
});
