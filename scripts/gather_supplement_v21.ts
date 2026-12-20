import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import sharp from 'sharp';

const ROOT_DIR = path.resolve(process.cwd(), '.training_data');
const EVAL_IMAGES_DIR = '/tmp/rigorous_eval/images';
const MAX_PER_CLASS = 60;

const evalSha = new Set<string>();
const seenSha = new Set<string>();
const counts = new Map<string, number>();

async function loadExisting() {
  for (const f of await fs.readdir(EVAL_IMAGES_DIR)) {
    const buf = await fs.readFile(path.join(EVAL_IMAGES_DIR, f));
    evalSha.add(crypto.createHash('sha256').update(buf).digest('hex'));
  }
  const crops = await fs.readdir(ROOT_DIR).catch(() => [] as string[]);
  for (const crop of crops) {
    const cp = path.join(ROOT_DIR, crop);
    if (!(await fs.stat(cp)).isDirectory()) continue;
    for (const dis of await fs.readdir(cp)) {
      const dp = path.join(cp, dis);
      if (!(await fs.stat(dp)).isDirectory()) continue;
      const files = (await fs.readdir(dp)).filter((f) => f.endsWith('.jpg'));
      counts.set(`${crop}::${dis}`, files.length);
    }
  }
}

async function save(cropId: string, diseaseId: string, tag: string, buf: Buffer): Promise<boolean> {
  const k = `${cropId}::${diseaseId}`;
  if ((counts.get(k) || 0) >= MAX_PER_CLASS) return false;
  if (buf.length < 1500) return false;
  const sha = crypto.createHash('sha256').update(buf).digest('hex');
  if (evalSha.has(sha) || seenSha.has(sha)) return false;
  try {
    const img = sharp(buf).rotate();
    const meta = await img.metadata();
    if (!meta.width || !meta.height || Math.min(meta.width, meta.height) < 96) return false;
    const out = await img
      .resize({ width: 512, height: 512, fit: 'inside', withoutEnlargement: true })
      .jpeg({ quality: 88 })
      .toBuffer();
    const outSha = crypto.createHash('sha256').update(out).digest('hex');
    if (evalSha.has(outSha)) return false;
    const dir = path.join(ROOT_DIR, cropId, diseaseId);
    await fs.mkdir(dir, { recursive: true });
    const fp = path.join(dir, `${tag}_${sha.slice(0, 12)}.jpg`);
    await fs.writeFile(fp, out);
    seenSha.add(sha);
    counts.set(k, (counts.get(k) || 0) + 1);
    return true;
  } catch {
    return false;
  }
}

async function fetchTomatoAgml() {
  const repo = 'Project-AgML/tomato_leaf_disease';
  const map: Array<[RegExp, string]> = [
    [/^Bacterial Spot$/i, 'bacterial_spot'],
    [/^Early Blight$/i, 'early_blight'],
    [/^Healthy$/i, 'healthy'],
    [/^Late Blight$/i, 'late_blight'],
    [/^Leaf Mold$/i, 'leaf_mold'],
    [/^Septoria Leaf Spot$/i, 'septoria_leaf_spot'],
    [/Spider Mites/i, 'spider_mites'],
    [/^Target Spot$/i, 'target_spot'],
    [/Mosaic Virus/i, 'mosaic_virus'],
    [/Yellow Leaf Curl/i, 'yellow_leaf_curl_virus'],
  ];
  let cfg = 'default';
  let spl = 'train';
  try {
    const sr = await fetch(`https://datasets-server.huggingface.co/splits?dataset=${encodeURIComponent(repo)}`);
    if (sr.ok) {
      const sj = (await sr.json()) as { splits?: Array<{ config?: string; split?: string }> };
      const p = sj.splits?.find((s) => s.split === 'train') || sj.splits?.[0];
      if (p?.config && p?.split) { cfg = p.config; spl = p.split; }
    }
  } catch { /* default */ }

  let added = 0;
  // Tomato classes are sorted across 11,000 rows; stride 12 evenly spaced windows
  for (let i = 0; i < 12; i++) {
    const offset = Math.floor((i * 10800) / 11);
    const u = `https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent(repo)}&config=${encodeURIComponent(cfg)}&split=${encodeURIComponent(spl)}&offset=${offset}&length=100`;
    try {
      const r = await fetch(u, { headers: { 'User-Agent': 'LeafGridGatherer/2.1' }, signal: AbortSignal.timeout(15000) });
      if (r.status === 429) {
        await new Promise((x) => setTimeout(x, 12000));
        continue;
      }
      if (!r.ok) continue;
      const j = (await r.json()) as {
        features?: Array<{ name?: string; type?: { names?: string[] } }>;
        rows?: Array<{ row?: { label?: number | string; image?: { src?: string } } }>;
      };
      const names = j.features?.find((f) => f.name === 'label')?.type?.names || [];
      const tasks: Array<{ dis: string; src: string }> = [];
      for (const e of j.rows || []) {
        const lbl = typeof e.row?.label === 'number' ? names[e.row.label] || '' : String(e.row?.label || '');
        const hit = map.find(([re]) => re.test(lbl.trim()));
        if (!hit || !e.row?.image?.src) continue;
        if ((counts.get(`tomato::${hit[1]}`) || 0) >= MAX_PER_CLASS) continue;
        tasks.push({ dis: hit[1], src: e.row.image.src });
      }
      await Promise.all(
        tasks.slice(0, 80).map(async (t) => {
          if ((counts.get(`tomato::${t.dis}`) || 0) >= MAX_PER_CLASS) return;
          try {
            const ir = await fetch(t.src, { signal: AbortSignal.timeout(10000) });
            if (!ir.ok) return;
            if (await save('tomato', t.dis, 'agmltom', Buffer.from(await ir.arrayBuffer()))) added++;
          } catch { /* ignore */ }
        })
      );
      await new Promise((x) => setTimeout(x, 500));
    } catch { /* ignore */ }
  }
  console.log(`[SUPP] ${repo} -> +${added}`);
}

async function fetchPlantVillageDirectFolders() {
  // Direct contents API per folder (never times out like recursive root tree!)
  const jobs: Array<[string, string, string, number]> = [
    ['raw/color/Potato___Early_blight', 'potato', 'early_blight', 26],
    ['raw/color/Potato___Late_blight', 'potato', 'late_blight', 26],
    ['raw/color/Potato___healthy', 'potato', 'healthy', 26],
    ['raw/color/Pepper,_bell___Bacterial_spot', 'chili', 'bacterial_leaf_spot', 32],
    ['raw/color/Pepper,_bell___healthy', 'chili', 'healthy', 24],
    ['raw/color/Squash___Powdery_mildew', 'zucchini', 'powdery_mildew', 36],
  ];
  let total = 0;
  for (const [folder, cropId, disId, maxImg] of jobs) {
    if ((counts.get(`${cropId}::${disId}`) || 0) >= MAX_PER_CLASS) continue;
    const url = `https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/${folder.split('/').map(encodeURIComponent).join('/')}?ref=master`;
    try {
      const r = await fetch(url, { headers: { 'User-Agent': 'LeafGridGatherer/2.1' }, signal: AbortSignal.timeout(15000) });
      if (!r.ok) { console.log(`[PV SKIP] ${folder} HTTP ${r.status}`); continue; }
      const files = (await r.json()) as Array<{ name: string; download_url?: string }>;
      const imgs = files.filter((f) => f.download_url && /\.(jpe?g|png)$/i.test(f.name));
      const stride = Math.max(1, Math.floor(imgs.length / maxImg));
      const picked = [];
      for (let i = 0; i < imgs.length && picked.length < maxImg; i += stride) picked.push(imgs[i]);
      let added = 0;
      await Promise.all(
        picked.map(async (item) => {
          try {
            const ir = await fetch(item.download_url!, { signal: AbortSignal.timeout(10000) });
            if (!ir.ok) return;
            if (await save(cropId, disId, 'plantvillage', Buffer.from(await ir.arrayBuffer()))) { added++; total++; }
          } catch { /* ignore */ }
        })
      );
      console.log(`[PV] ${cropId}/${disId} -> +${added}`);
    } catch (e) {
      console.log(`[PV ERR] ${folder}:`, e instanceof Error ? e.message : e);
    }
  }
  console.log(`[PV TOTAL] +${total}`);
}

async function main() {
  await loadExisting();
  await fetchPlantVillageDirectFolders();
  await fetchTomatoAgml();
}

main().catch((e) => { console.error(e); process.exit(1); });
