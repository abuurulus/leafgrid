import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import { getCropById, getDiseaseById } from '../src/data/taxonomy';
import type { EvalSample } from './rigorous_gather';

const OUT_DIR = '/tmp/rigorous_eval';
const IMG_DIR = path.join(OUT_DIR, 'images');
const MANIFEST_PATH = path.join(OUT_DIR, 'manifest.json');
const UA = 'LeafGrid-RigorousEval/1.0 (https://leafgrid.app; plant-pathology-audit)';

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function fetchJson<T>(url: string, timeoutMs = 15000): Promise<T | null> {
  for (let i = 0; i < 3; i++) {
    try {
      const r = await fetch(url, { headers: { 'User-Agent': UA }, signal: AbortSignal.timeout(timeoutMs) });
      if (r.status === 429) {
        await sleep(3000 * (i + 1));
        continue;
      }
      if (!r.ok) return null;
      return (await r.json()) as T;
    } catch {
      await sleep(800);
    }
  }
  return null;
}

async function fetchBuf(url: string, timeoutMs = 15000): Promise<Buffer | null> {
  try {
    const r = await fetch(url, { headers: { 'User-Agent': UA }, signal: AbortSignal.timeout(timeoutMs) });
    if (!r.ok) return null;
    const b = Buffer.from(await r.arrayBuffer());
    return b.length >= 1500 ? b : null;
  } catch {
    return null;
  }
}

function assertValid(cropId: string, diseaseId: string) {
  if (!getCropById(cropId)) throw new Error(`Invalid cropId: ${cropId}`);
  if (!getDiseaseById(cropId, diseaseId)) throw new Error(`Invalid diseaseId: ${cropId}::${diseaseId}`);
}

async function gatherRows(
  spec: {
    sourceLabel: string;
    repo: string;
    split: string;
    labelNames: string[];
    labelMap: Record<string, { cropId: string; diseaseId: string; max: number }>;
    offsets: number[];
    length: number;
  },
  samples: EvalSample[],
  seenHashes: Set<string>,
  seenUrls: Set<string>
) {
  for (const v of Object.values(spec.labelMap)) assertValid(v.cropId, v.diseaseId);
  const counts = new Map<string, number>();
  let added = 0;

  console.log(`\n[GENTLE HF] ${spec.sourceLabel} (${spec.offsets.length} offsets)...`);
  for (const offset of spec.offsets) {
    if (Object.entries(spec.labelMap).every(([k, v]) => (counts.get(k) || 0) >= v.max)) break;
    const u = `https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent(spec.repo)}&config=default&split=${spec.split}&offset=${offset}&length=${spec.length}`;
    const data = await fetchJson<{
      rows?: Array<{ row_idx: number; row: { image?: { src?: string }; label?: number | string } }>;
    }>(u);
    await sleep(500);
    if (!data?.rows?.length) continue;

    for (const entry of data.rows) {
      const raw = entry.row.label;
      const lName = typeof raw === 'number' ? spec.labelNames[raw] || String(raw) : String(raw ?? '');
      const target = spec.labelMap[lName];
      if (!target || (counts.get(lName) || 0) >= target.max) continue;
      const src = entry.row.image?.src;
      if (!src || !src.startsWith('https://')) continue;
      const originUrl = `${spec.repo}#row=${entry.row_idx}`;
      if (seenUrls.has(originUrl)) continue;
      const buf = await fetchBuf(src);
      if (!buf) continue;
      const sha256 = crypto.createHash('sha256').update(buf).digest('hex');
      if (seenHashes.has(sha256)) continue;

      try {
        const meta = await sharp(buf).rotate().metadata();
        if (!meta.width || !meta.height || meta.width < 64 || meta.height < 64) continue;
        const out = await sharp(buf)
          .rotate()
          .removeAlpha()
          .resize({ width: 960, height: 960, fit: 'inside', withoutEnlargement: true })
          .jpeg({ quality: 92 })
          .toBuffer({ resolveWithObject: true });
        seenHashes.add(sha256);
        seenUrls.add(originUrl);
        const id = `ev_${String(samples.length + 1).padStart(4, '0')}`;
        const filePath = path.join(IMG_DIR, `${id}.jpg`);
        await fs.writeFile(filePath, out.data);
        samples.push({
          id,
          source: spec.sourceLabel,
          datasetId: spec.repo,
          expectedCropId: target.cropId,
          expectedDiseaseId: target.diseaseId,
          isOutOfScopeCrop: false,
          labelRaw: lName,
          originUrl,
          filePath,
          sha256,
          width: out.info.width,
          height: out.info.height,
        });
        counts.set(lName, (counts.get(lName) || 0) + 1);
        added++;
      } catch {
        continue;
      }
    }
  }
  console.log(`[GENTLE HF] ${spec.sourceLabel}: +${added} |`, Object.fromEntries(counts.entries()));
}

async function main() {
  const existing = JSON.parse(await fs.readFile(MANIFEST_PATH, 'utf8')) as { samples: EvalSample[] };
  const samples = [...existing.samples];
  const seenHashes = new Set(samples.map((s) => s.sha256));
  const seenUrls = new Set(samples.map((s) => s.originUrl));
  console.log(`Starting append from ${samples.length} images.`);

  // 1) Inria Ethiopia Wheat — target septoria (rows ~145..260) and stripe_rust (rows ~270..395)
  await gatherRows(
    {
      sourceLabel: 'Inria Ethiopia Wheat',
      repo: 'InriaXagriscienceFM/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification',
      split: 'train',
      labelNames: ['Healthy', 'septoria', 'stripe_rust'],
      labelMap: {
        septoria: { cropId: 'wheat', diseaseId: 'septoria_tritici_blotch', max: 14 },
        stripe_rust: { cropId: 'wheat', diseaseId: 'yellow_stripe_rust', max: 14 },
      },
      offsets: [150, 210, 280, 340, 385],
      length: 20,
    },
    samples,
    seenHashes,
    seenUrls
  );

  // 2) Spitblaze Maize (4,188 rows, sorted into 4 contiguous class blocks)
  await gatherRows(
    {
      sourceLabel: 'Spitblaze Maize',
      repo: 'Spitblaze/Corn_or_Maize_Leaf_Disease_Dataset',
      split: 'train',
      labelNames: ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy'],
      labelMap: {
        Blight: { cropId: 'maize', diseaseId: 'northern_corn_leaf_blight', max: 10 },
        Common_Rust: { cropId: 'maize', diseaseId: 'common_rust', max: 10 },
        Gray_Leaf_Spot: { cropId: 'maize', diseaseId: 'gray_leaf_spot', max: 10 },
        Healthy: { cropId: 'maize', diseaseId: 'healthy', max: 10 },
      },
      offsets: [100, 1250, 2500, 3400, 3900],
      length: 20,
    },
    samples,
    seenHashes,
    seenUrls
  );

  // 3) AgML Plant Leaf (12,786 rows) — Eggplant & Tomato!
  await gatherRows(
    {
      sourceLabel: 'AgML Plant Leaf (Eggplant/Tomato)',
      repo: 'Project-AgML/plant_leaf_disease_classification',
      split: 'train',
      labelNames: [
        'Anthracnose', 'Anthracnose lesions', 'Black Rot', 'Downey mildew', 'Downy mildew',
        'Eggplant Cercopora leaf spot', 'Eggplant begomovirus', 'Eggplant fresh leaf',
        'Eggplant verticillium wilt', 'Fresh leaf', 'Fusarium wilt', 'Mosaic virus',
        'Tomato Bacterial spot', 'Tomato Fresh leaf', 'Tomato leaf curl virus', 'Tomato spotted wilt',
      ],
      labelMap: {
        'Eggplant Cercopora leaf spot': { cropId: 'eggplant', diseaseId: 'cercospora_leaf_spot', max: 10 },
        'Eggplant fresh leaf': { cropId: 'eggplant', diseaseId: 'healthy', max: 10 },
        'Eggplant verticillium wilt': { cropId: 'eggplant', diseaseId: 'verticillium_wilt', max: 10 },
        'Tomato Bacterial spot': { cropId: 'tomato', diseaseId: 'bacterial_spot', max: 8 },
        'Tomato Fresh leaf': { cropId: 'tomato', diseaseId: 'healthy', max: 8 },
        'Tomato leaf curl virus': { cropId: 'tomato', diseaseId: 'yellow_leaf_curl_virus', max: 8 },
      },
      offsets: [3200, 4200, 5200, 6200, 7200, 9600, 10800, 11800],
      length: 20,
    },
    samples,
    seenHashes,
    seenUrls
  );

  // 4) Also check extra non-overlapping Wikimedia entries (wheat stripe rust, pumpkin PM, banana sigatoka, papaya ringspot, bean rust, eggplant, radish, bitter gourd)
  const extraWiki = [
    { cropId: 'wheat', diseaseId: 'yellow_stripe_rust', title: 'Stripe rust on wheat', url: 'https://upload.wikimedia.org/wikipedia/commons/d/dd/Stripe_rust_on_wheat.jpg' },
    { cropId: 'pumpkin', diseaseId: 'powdery_mildew', title: 'Powdery mildew on pumpkin leaves', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/5/5d/Powdery_mildew_on_pumpkin_leaves_1.jpg/960px-Powdery_mildew_on_pumpkin_leaves_1.jpg' },
    { cropId: 'banana', diseaseId: 'black_sigatoka', title: 'Banana black sigatoka', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/5/5d/Banana-_Black_leaf_streak_%28Black_sigatoka%29.jpg/960px-Banana-_Black_leaf_streak_%28Black_sigatoka%29.jpg' },
    { cropId: 'papaya', diseaseId: 'ringspot_virus', title: 'Papaya ringspot', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/c/c7/Papaya_ringspot-_Leaf_symptoms.jpg/960px-Papaya_ringspot-_Leaf_symptoms.jpg' },
    { cropId: 'bitter_gourd', diseaseId: 'healthy', title: 'Bitter gourd leaf', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/2/27/Starr_020620-0070_Momordica_charantia.jpg/960px-Starr_020620-0070_Momordica_charantia.jpg' },
    { cropId: 'eggplant', diseaseId: 'healthy', title: 'Eggplant leaf', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/1/17/Spine_along_the_venation_on_an_eggplant_leaf_%28Solanum_melongena_Linn.%29.JPG/960px-Spine_along_the_venation_on_an_eggplant_leaf_%28Solanum_melongena_Linn.%29.JPG' },
    { cropId: 'radish', diseaseId: 'healthy', title: 'Radish leaf', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/9/99/Raphanus_sativus_leaf.JPG/960px-Raphanus_sativus_leaf.JPG' },
    { cropId: 'bean', diseaseId: 'bean_rust', title: 'Bean rust', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/2/2d/Uromyces_appendiculatus_var._appendiculatus_telia_at_Phaseolus_coccineus_%284%29_cropped.jpg/960px-Uromyces_appendiculatus_var._appendiculatus_telia_at_Phaseolus_coccineus_%284%29_cropped.jpg' },
    { cropId: 'rice', diseaseId: 'bacterial_leaf_blight', title: 'Rice BLB', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/b/b1/Bacterial_blight_of_rice.jpeg/960px-Bacterial_blight_of_rice.jpeg' },
    { cropId: 'rice', diseaseId: 'healthy', title: 'Rice healthy', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/a/ae/Oryza_sativa_in_Kadavoor.jpg/960px-Oryza_sativa_in_Kadavoor.jpg' },
    { cropId: 'tomato', diseaseId: 'early_blight', title: 'Tomato early blight', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/0/04/Alternaria_solani_-_leaf_lesions.jpg/960px-Alternaria_solani_-_leaf_lesions.jpg' },
    { cropId: 'potato', diseaseId: 'late_blight', title: 'Potato late blight', url: 'https://thumb.wikimedia.org/wikipedia/commons/thumb/1/14/Phytophthora_infestans_on_potato_leaf.jpg/960px-Phytophthora_infestans_on_potato_leaf.jpg' },
    { cropId: 'maize', diseaseId: 'common_rust', title: 'Maize common rust', url: 'https://upload.wikimedia.org/wikipedia/commons/5/5a/Puccinia_sorghi_Schwein._1538032.jpg' },
  ];
  let wikiAdded = 0;
  for (const w of extraWiki) {
    if (seenUrls.has(w.url)) continue;
    const buf = await fetchBuf(w.url);
    await sleep(450);
    if (!buf) continue;
    const sha256 = crypto.createHash('sha256').update(buf).digest('hex');
    if (seenHashes.has(sha256)) continue;
    try {
      const out = await sharp(buf).rotate().removeAlpha().resize({ width: 960, height: 960, fit: 'inside', withoutEnlargement: true }).jpeg({ quality: 92 }).toBuffer({ resolveWithObject: true });
      seenHashes.add(sha256);
      seenUrls.add(w.url);
      const id = `ev_${String(samples.length + 1).padStart(4, '0')}`;
      const filePath = path.join(IMG_DIR, `${id}.jpg`);
      await fs.writeFile(filePath, out.data);
      samples.push({
        id,
        source: 'Wikimedia Commons (curated)',
        datasetId: 'wikimedia-commons-curated',
        expectedCropId: w.cropId,
        expectedDiseaseId: w.diseaseId,
        isOutOfScopeCrop: false,
        labelRaw: w.title,
        originUrl: w.url,
        filePath,
        sha256,
        width: out.info.width,
        height: out.info.height,
      });
      wikiAdded++;
    } catch { continue; }
  }
  console.log(`[WIKI CURATED] +${wikiAdded}`);

  await fs.writeFile(MANIFEST_PATH, JSON.stringify({ generatedAt: new Date().toISOString(), count: samples.length, samples }, null, 2));
  const bySource: Record<string, number> = {};
  const byCrop: Record<string, number> = {};
  for (const s of samples) {
    bySource[s.source] = (bySource[s.source] || 0) + 1;
    if (!s.isOutOfScopeCrop) byCrop[s.expectedCropId] = (byCrop[s.expectedCropId] || 0) + 1;
  }
  console.log('\n=== GENTLE APPEND COMPLETE ===');
  console.log('Total unique images:', samples.length);
  console.log('By source:', bySource);
  console.log('In-scope crops (' + Object.keys(byCrop).length + '):', byCrop);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
