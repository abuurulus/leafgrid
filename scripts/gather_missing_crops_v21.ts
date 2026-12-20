import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import sharp from 'sharp';
import { CROPS } from '../src/data/taxonomy';
import { VERIFIED_WEB_BENCHMARK_CORPUS } from '../src/data/webBenchmarkCorpus';

const ROOT_DIR = path.resolve(process.cwd(), '.training_data');
const EVAL_IMAGES_DIR = '/tmp/rigorous_eval/images';
const VALID_TAXONOMY = new Set<string>();
for (const c of CROPS) for (const d of c.classes) VALID_TAXONOMY.add(`${c.id}::${d.id}`);

const evalSha = new Set<string>();
const evalSlugs = new Set<string>();
const seenSha = new Set<string>();
const counts = new Map<string, number>();

for (const b of VERIFIED_WEB_BENCHMARK_CORPUS) {
  const s = decodeURIComponent(b.imageUrl.split('?')[0].split('/').pop() || '').replace(/^\d+px-/, '').toLowerCase();
  if (s.length > 5) evalSlugs.add(s);
}

async function init() {
  for (const f of await fs.readdir(EVAL_IMAGES_DIR)) {
    evalSha.add(crypto.createHash('sha256').update(await fs.readFile(path.join(EVAL_IMAGES_DIR, f))).digest('hex'));
  }
  const m = JSON.parse(await fs.readFile('/tmp/rigorous_eval/manifest.json', 'utf8')) as { samples: Array<{ sha256?: string; originUrl?: string }> };
  for (const s of m.samples) {
    if (s.sha256) evalSha.add(s.sha256);
    if (s.originUrl) {
      const sl = decodeURIComponent(s.originUrl.split('?')[0].split('/').pop() || '').replace(/^\d+px-/, '').toLowerCase();
      if (sl.length > 5) evalSlugs.add(sl);
    }
  }
  for (const crop of await fs.readdir(ROOT_DIR).catch(() => [] as string[])) {
    const cp = path.join(ROOT_DIR, crop);
    if (!(await fs.stat(cp)).isDirectory() || crop === '_non_leaf') continue;
    for (const dis of await fs.readdir(cp)) {
      const dp = path.join(cp, dis);
      if (!(await fs.stat(dp)).isDirectory()) continue;
      counts.set(`${crop}::${dis}`, (await fs.readdir(dp)).filter((f) => f.endsWith('.jpg')).length);
    }
  }
}

async function save(cropId: string, diseaseId: string, tag: string, buf: Buffer, cap: number): Promise<boolean> {
  const k = `${cropId}::${diseaseId}`;
  if (!VALID_TAXONOMY.has(k) || (counts.get(k) || 0) >= cap || buf.length < 1500) return false;
  const sha = crypto.createHash('sha256').update(buf).digest('hex');
  if (evalSha.has(sha) || seenSha.has(sha)) return false;
  try {
    const meta = await sharp(buf).rotate().metadata();
    if (!meta.width || !meta.height || Math.min(meta.width, meta.height) < 96) return false;
    const out = await sharp(buf).rotate().resize({ width: 512, height: 512, fit: 'inside', withoutEnlargement: true }).jpeg({ quality: 88 }).toBuffer();
    const outSha = crypto.createHash('sha256').update(out).digest('hex');
    if (evalSha.has(outSha)) return false;
    const dir = path.join(ROOT_DIR, cropId, diseaseId);
    await fs.mkdir(dir, { recursive: true });
    await fs.writeFile(path.join(dir, `${tag}_${sha.slice(0, 12)}.jpg`), out);
    seenSha.add(sha);
    counts.set(k, (counts.get(k) || 0) + 1);
    return true;
  } catch {
    return false;
  }
}

async function topUpTomatoPv() {
  const jobs: Array<[string, string, number]> = [
    ['raw/color/Tomato___Leaf_Mold', 'leaf_mold', 42],
    ['raw/color/Tomato___Spider_mites Two-spotted_spider_mite', 'spider_mites', 42],
    ['raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'yellow_leaf_curl_virus', 42],
    ['raw/color/Tomato___healthy', 'healthy', 44],
    ['raw/color/Tomato___Late_blight', 'late_blight', 52],
    ['raw/color/Tomato___Target_Spot', 'target_spot', 42],
    ['raw/color/Tomato___Tomato_mosaic_virus', 'mosaic_virus', 46],
  ];
  let total = 0;
  for (const [folder, dis, cap] of jobs) {
    const need = cap - (counts.get(`tomato::${dis}`) || 0);
    if (need <= 0) continue;
    const url = `https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/${folder.split('/').map(encodeURIComponent).join('/')}?ref=master`;
    try {
      const r = await fetch(url, { headers: { 'User-Agent': 'LeafGridGatherer/2.1' }, signal: AbortSignal.timeout(12000) });
      if (!r.ok) { console.log(`[PV SKIP] ${dis} HTTP ${r.status}`); continue; }
      const files = (await r.json()) as Array<{ name: string; download_url?: string }>;
      const imgs = files.filter((f) => f.download_url && /\.(jpe?g|png)$/i.test(f.name));
      const stride = Math.max(1, Math.floor(imgs.length / Math.max(1, need)));
      const picked = [];
      for (let i = 0; i < imgs.length && picked.length < need + 4; i += stride) picked.push(imgs[i]);
      let added = 0;
      await Promise.all(picked.map(async (it) => {
        try {
          const ir = await fetch(it.download_url!, { signal: AbortSignal.timeout(10000) });
          if (ir.ok && await save('tomato', dis, 'pvtom', Buffer.from(await ir.arrayBuffer()), cap)) { added++; total++; }
        } catch { /* ignore */ }
      }));
      console.log(`[PV TOMATO] ${dis}: +${added} (now ${counts.get(`tomato::${dis}`)})`);
    } catch { /* ignore */ }
  }
  console.log(`[PV TOMATO TOTAL] +${total}`);
}

async function topUpWikiMissing() {
  const UA = 'LeafGrid-RigorousEval/1.0 (https://leafgrid.app; plant-pathology-audit)';
  const jobs: Array<[string, string, string, number]> = [
    ['mustard', 'healthy', 'Indian mustard leaf', 16],
    ['mustard', 'alternaria_blight', 'Alternaria brassicae', 14],
    ['mustard', 'white_rust', 'Albugo candida', 12],
    ['litchi', 'healthy', 'Litchi chinensis leaves', 18],
    ['bitter_gourd', 'healthy', 'bitter gourd leaf', 16],
    ['papaya', 'healthy', 'Carica papaya leaf', 20],
    ['papaya', 'ringspot_virus', 'Papaya ringspot virus', 12],
    ['wheat', 'septoria_tritici_blotch', 'Zymoseptoria tritici', 18],
    ['wheat', 'stem_rust', 'Puccinia graminis wheat', 14],
    ['cabbage', 'healthy', 'Brassica oleracea capitata leaf', 22],
    ['zucchini', 'healthy', 'Cucurbita pepo leaf', 18],
  ];
  let total = 0;
  for (const [crop, dis, q, cap] of jobs) {
    if (!VALID_TAXONOMY.has(`${crop}::${dis}`)) continue;
    if ((counts.get(`${crop}::${dis}`) || 0) >= cap) continue;
    const api = `https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch=${encodeURIComponent(q)}&gsrlimit=20&prop=imageinfo&iiprop=url|mime|size&iiurlwidth=512&format=json`;
    try {
      const r = await fetch(api, { headers: { 'User-Agent': UA }, signal: AbortSignal.timeout(10000) });
      if (!r.ok) continue;
      const j = (await r.json()) as { query?: { pages?: Record<string, { title?: string; imageinfo?: Array<{ thumburl?: string; url?: string; mime?: string; width?: number; height?: number }> }> } };
      let added = 0;
      for (const p of Object.values(j.query?.pages || {})) {
        if ((counts.get(`${crop}::${dis}`) || 0) >= cap) break;
        const title = (p.title || '').replace(/^File:/, '').toLowerCase();
        if (/diagram|drawing|illustration|map|chart|logo|spore|microscop|conidia|svg|herbarium|recipe|cookbook|fruit|seed|market/.test(title)) continue;
        const info = p.imageinfo?.[0];
        if (!info?.mime?.startsWith('image/') || (info.width || 0) < 200 || (info.height || 0) < 160) continue;
        const imgUrl = info.thumburl || info.url;
        if (!imgUrl) continue;
        const slug = decodeURIComponent(imgUrl.split('?')[0].split('/').pop() || '').replace(/^\d+px-/, '').toLowerCase();
        if (evalSlugs.has(slug)) continue;
        try {
          const ir = await fetch(imgUrl, { headers: { 'User-Agent': UA }, signal: AbortSignal.timeout(6000) });
          if (ir.ok && await save(crop, dis, 'wiki', Buffer.from(await ir.arrayBuffer()), cap)) { added++; total++; }
        } catch { /* ignore */ }
      }
      if (added > 0) console.log(`[WIKI] ${crop}/${dis}: +${added} (now ${counts.get(`${crop}::${dis}`)})`);
      await new Promise((x) => setTimeout(x, 250));
    } catch { /* ignore */ }
  }
  console.log(`[WIKI TOTAL] +${total}`);
}

async function main() {
  await init();
  await topUpTomatoPv();
  await topUpWikiMissing();

  // Prune any class with < 4 images so heads remain solid
  let pruned = 0;
  for (const [k, c] of Array.from(counts.entries())) {
    if (c < 4) {
      const [crop, dis] = k.split('::');
      await fs.rm(path.join(ROOT_DIR, crop, dis), { recursive: true, force: true });
      counts.delete(k);
      pruned++;
    }
  }
  const cropsSet = new Set(Array.from(counts.keys()).map((k) => k.split('::')[0]));
  const totalLeaf = Array.from(counts.values()).reduce((a, b) => a + b, 0);
  console.log(`\n=== FINAL v2.1 POOL: ${cropsSet.size}/37 crops | ${counts.size} classes (pruned ${pruned}) | ${totalLeaf} leaf imgs ===`);
}

main().catch((e) => { console.error(e); process.exit(1); });
