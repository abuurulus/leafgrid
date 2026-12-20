import fs from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import { classifyLeafLocal, loadLocalModelRuntime } from '../src/ml/localClassifier';
import type { EvalSample } from './rigorous_gather';

const OUT_DIR = '/tmp/rigorous_eval';
const MANIFEST_PATH = path.join(OUT_DIR, 'manifest.json');
const RESULTS_PATH = path.join(OUT_DIR, 'results.json');
const SUMMARY_PATH = path.join(OUT_DIR, 'summary.json');

interface EvalRecord {
  id: string;
  source: string;
  datasetId: string;
  expectedCropId: string;
  expectedDiseaseId: string;
  isOutOfScopeCrop: boolean;
  labelRaw: string;
  trainedClass: boolean;
  open: {
    isPlantLeaf: boolean;
    canIdentify: boolean;
    qualityIssueCode: string;
    cropId: string;
    diseaseId: string;
    confidence: number;
    likelihood: string;
    speciesConfidence: number;
    diseaseConfidence: number;
    latencyMs: number;
    top3: Array<{ cropId: string; diseaseId: string; confidence: number }>;
  };
  locked: {
    isPlantLeaf: boolean;
    canIdentify: boolean;
    qualityIssueCode: string;
    cropId: string;
    diseaseId: string;
    confidence: number;
    likelihood: string;
    speciesConfidence: number;
    diseaseConfidence: number;
    latencyMs: number;
  } | null;
}

function pct(n: number, d: number): string {
  if (!d) return 'n/a';
  return `${((n / d) * 100).toFixed(1)}% (${n}/${d})`;
}

function pctNum(n: number, d: number): number {
  if (!d) return 0;
  return Number(((n / d) * 100).toFixed(1));
}

function quantile(arr: number[], q: number): number {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.floor(s.length * q));
  return s[idx];
}

async function runSyntheticNonLeafChecks() {
  const cases = [
    { name: 'solid_white', buf: await sharp({ create: { width: 400, height: 400, channels: 3, background: { r: 245, g: 245, b: 245 } } }).jpeg().toBuffer() },
    { name: 'solid_black', buf: await sharp({ create: { width: 400, height: 400, channels: 3, background: { r: 10, g: 10, b: 10 } } }).jpeg().toBuffer() },
    { name: 'blue_sky_gradient', buf: await sharp({ create: { width: 400, height: 400, channels: 3, background: { r: 80, g: 150, b: 235 } } }).jpeg().toBuffer() },
    { name: 'red_brick_wall', buf: await sharp({ create: { width: 400, height: 400, channels: 3, background: { r: 175, g: 72, b: 58 } } }).jpeg().toBuffer() },
  ];
  const out: Array<{ name: string; rejected: boolean; issueCode: string; conf: number }> = [];
  for (const c of cases) {
    const r = await classifyLeafLocal(c.buf.toString('base64'), 'image/jpeg', 'all_37', 'precision', { filename: `${c.name}.jpg` });
    out.push({ name: c.name, rejected: !r.canIdentify, issueCode: r.qualityIssueCode, conf: r.confidence });
  }
  return out;
}

async function main() {
  const runtime = await loadLocalModelRuntime();
  const trainedSet = new Set(runtime.artifact.classes);

  const manifest = JSON.parse(await fs.readFile(MANIFEST_PATH, 'utf8')) as { samples: EvalSample[] };
  const samples = manifest.samples;
  console.log(`Loaded ${samples.length} external test images. Model has ${trainedSet.size} trained classes across ${runtime.artifact.crops.length} crops.`);

  const records: EvalRecord[] = [];
  const t0 = Date.now();

  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    const buf = await fs.readFile(s.filePath);
    const b64 = buf.toString('base64');
    const trainedClass = !s.isOutOfScopeCrop && trainedSet.has(`${s.expectedCropId}::${s.expectedDiseaseId}`);

    const openRes = await classifyLeafLocal(b64, 'image/jpeg', 'all_37', 'precision', {
      originalWidth: s.width,
      originalHeight: s.height,
      filename: `${s.id}.jpg`,
    });

    let lockedRes: EvalRecord['locked'] = null;
    if (!s.isOutOfScopeCrop) {
      const lr = await classifyLeafLocal(b64, 'image/jpeg', `crop:${s.expectedCropId}`, 'precision', {
        originalWidth: s.width,
        originalHeight: s.height,
        filename: `${s.id}.jpg`,
      });
      lockedRes = {
        isPlantLeaf: lr.isPlantLeaf,
        canIdentify: lr.canIdentify,
        qualityIssueCode: lr.qualityIssueCode,
        cropId: lr.cropId,
        diseaseId: lr.diseaseId,
        confidence: lr.confidence,
        likelihood: lr.likelihood,
        speciesConfidence: lr.speciesConfidence,
        diseaseConfidence: lr.diseaseConfidence,
        latencyMs: lr.latencyMs,
      };
    }

    records.push({
      id: s.id,
      source: s.source,
      datasetId: s.datasetId,
      expectedCropId: s.expectedCropId,
      expectedDiseaseId: s.expectedDiseaseId,
      isOutOfScopeCrop: s.isOutOfScopeCrop,
      labelRaw: s.labelRaw,
      trainedClass,
      open: {
        isPlantLeaf: openRes.isPlantLeaf,
        canIdentify: openRes.canIdentify,
        qualityIssueCode: openRes.qualityIssueCode,
        cropId: openRes.cropId,
        diseaseId: openRes.diseaseId,
        confidence: openRes.confidence,
        likelihood: openRes.likelihood,
        speciesConfidence: openRes.speciesConfidence,
        diseaseConfidence: openRes.diseaseConfidence,
        latencyMs: openRes.latencyMs,
        top3: openRes.topCandidates.map((c) => ({ cropId: c.cropId, diseaseId: c.diseaseId, confidence: c.confidence })),
      },
      locked: lockedRes,
    });

    if ((i + 1) % 20 === 0 || i + 1 === samples.length) {
      const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
      const inSc = records.filter((r) => !r.isOutOfScopeCrop);
      const exact = inSc.filter((r) => r.open.canIdentify && r.open.cropId === r.expectedCropId && r.open.diseaseId === r.expectedDiseaseId).length;
      console.log(`[${i + 1}/${samples.length}] elapsed=${elapsed}s | running open exact: ${pct(exact, inSc.length)}`);
      await fs.writeFile(RESULTS_PATH, JSON.stringify(records, null, 2));
    }
  }

  const nonLeafChecks = await runSyntheticNonLeafChecks();
  await fs.writeFile(RESULTS_PATH, JSON.stringify(records, null, 2));

  // ---------------- COMPUTE HONEST DIAGNOSTICS ----------------
  const inScope = records.filter((r) => !r.isOutOfScopeCrop);
  const oos = records.filter((r) => r.isOutOfScopeCrop);
  const trainedOnly = inScope.filter((r) => r.trainedClass);
  const untrainedOnly = inScope.filter((r) => !r.trainedClass);

  const openCropOk = (r: EvalRecord) => r.open.canIdentify && r.open.cropId === r.expectedCropId;
  const openExactOk = (r: EvalRecord) => r.open.canIdentify && r.open.cropId === r.expectedCropId && r.open.diseaseId === r.expectedDiseaseId;
  const openTop3Ok = (r: EvalRecord) =>
    r.open.canIdentify && r.open.top3.some((c) => c.cropId === r.expectedCropId && c.diseaseId === r.expectedDiseaseId);
  const lockedExactOk = (r: EvalRecord) => Boolean(r.locked?.canIdentify && r.locked.diseaseId === r.expectedDiseaseId);

  const calcStats = (arr: EvalRecord[]) => ({
    n: arr.length,
    accepted: arr.filter((r) => r.open.canIdentify).length,
    rejected: arr.filter((r) => !r.open.canIdentify).length,
    rejectRatePct: pctNum(arr.filter((r) => !r.open.canIdentify).length, arr.length),
    openCropAccPct: pctNum(arr.filter(openCropOk).length, arr.length),
    openExactAccPct: pctNum(arr.filter(openExactOk).length, arr.length),
    openExactOnAcceptedPct: pctNum(arr.filter(openExactOk).length, arr.filter((r) => r.open.canIdentify).length),
    openTop3AccPct: pctNum(arr.filter(openTop3Ok).length, arr.length),
    lockedExactAccPct: pctNum(arr.filter(lockedExactOk).length, arr.length),
    lockedRejectCount: arr.filter((r) => r.locked && !r.locked.canIdentify).length,
  });

  const bySource: Record<string, ReturnType<typeof calcStats>> = {};
  for (const sName of Array.from(new Set(inScope.map((r) => r.source)))) {
    bySource[sName] = calcStats(inScope.filter((r) => r.source === sName));
  }

  const byCrop: Record<string, ReturnType<typeof calcStats>> = {};
  for (const cId of Array.from(new Set(inScope.map((r) => r.expectedCropId))).sort()) {
    byCrop[cId] = calcStats(inScope.filter((r) => r.expectedCropId === cId));
  }

  const byClass: Record<string, { n: number; trained: boolean; openExact: number; openCrop: number; lockedExact: number; rejected: number }> = {};
  for (const r of inScope) {
    const key = `${r.expectedCropId}::${r.expectedDiseaseId}`;
    const cur = byClass[key] || { n: 0, trained: r.trainedClass, openExact: 0, openCrop: 0, lockedExact: 0, rejected: 0 };
    cur.n++;
    if (!r.open.canIdentify) cur.rejected++;
    if (openCropOk(r)) cur.openCrop++;
    if (openExactOk(r)) cur.openExact++;
    if (lockedExactOk(r)) cur.lockedExact++;
    byClass[key] = cur;
  }

  // Top confusion pairs (open mode)
  const confusions = new Map<string, number>();
  for (const r of inScope) {
    if (openExactOk(r)) continue;
    const pred = r.open.canIdentify ? `${r.open.cropId}::${r.open.diseaseId}` : `REJECT:${r.open.qualityIssueCode}`;
    const key = `${r.expectedCropId}::${r.expectedDiseaseId} -> ${pred}`;
    confusions.set(key, (confusions.get(key) || 0) + 1);
  }
  const topConfusions = Array.from(confusions.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 20)
    .map(([pair, count]) => ({ pair, count }));

  // Calibration by Plantix likelihood tier (open mode, accepted only)
  const tiers = ['very_likely', 'likely', 'possible', 'unlikely', 'very_unlikely'];
  const calibration: Record<string, { n: number; cropAccPct: number; exactAccPct: number; avgConf: number }> = {};
  for (const t of tiers) {
    const sub = inScope.filter((r) => r.open.canIdentify && r.open.likelihood === t);
    calibration[t] = {
      n: sub.length,
      cropAccPct: pctNum(sub.filter(openCropOk).length, sub.length),
      exactAccPct: pctNum(sub.filter(openExactOk).length, sub.length),
      avgConf: sub.length ? Number((sub.reduce((a, b) => a + b.open.confidence, 0) / sub.length).toFixed(1)) : 0,
    };
  }

  // Threshold sweep (if we tighten speciesConfidence & diseaseConfidence gate)
  const sweep = [
    { minSp: 12, minDis: 18, label: 'Current (sp>=12, dis>=18)' },
    { minSp: 40, minDis: 35, label: 'sp>=40, dis>=35' },
    { minSp: 50, minDis: 45, label: 'sp>=50, dis>=45' },
    { minSp: 60, minDis: 55, label: 'sp>=60, dis>=55' },
    { minSp: 70, minDis: 65, label: 'sp>=70, dis>=65' },
    { minSp: 80, minDis: 70, label: 'sp>=80, dis>=70' },
  ].map((cfg) => {
    const kept = inScope.filter((r) => r.open.canIdentify && r.open.speciesConfidence >= cfg.minSp && r.open.diseaseConfidence >= cfg.minDis);
    const oosBlocked = oos.filter((r) => !(r.open.canIdentify && r.open.speciesConfidence >= cfg.minSp && r.open.diseaseConfidence >= cfg.minDis));
    return {
      label: cfg.label,
      coveragePct: pctNum(kept.length, inScope.length),
      kept: kept.length,
      cropAccOnKeptPct: pctNum(kept.filter(openCropOk).length, kept.length),
      exactAccOnKeptPct: pctNum(kept.filter(openExactOk).length, kept.length),
      oosRejectedPct: pctNum(oosBlocked.length, oos.length),
    };
  });

  // Out-of-scope crop summary
  const oosAccepted = oos.filter((r) => r.open.canIdentify);
  const oosHighConf = oosAccepted.filter((r) => r.open.confidence >= 70);
  const oosSummary = {
    n: oos.length,
    rejected: oos.length - oosAccepted.length,
    falseAcceptCount: oosAccepted.length,
    falseAcceptRatePct: pctNum(oosAccepted.length, oos.length),
    falseAcceptHighConf70Plus: oosHighConf.length,
    examples: oosAccepted.slice(0, 12).map((r) => ({
      expected: r.expectedCropId,
      pred: `${r.open.cropId}::${r.open.diseaseId}`,
      conf: r.open.confidence,
      spConf: r.open.speciesConfidence,
      disConf: r.open.diseaseConfidence,
    })),
  };

  // Rejection breakdown on true in-scope leaves
  const rejectReasons: Record<string, number> = {};
  for (const r of inScope) {
    if (!r.open.canIdentify) rejectReasons[r.open.qualityIssueCode] = (rejectReasons[r.open.qualityIssueCode] || 0) + 1;
  }

  const latencies = records.map((r) => r.open.latencyMs);
  const summary = {
    evaluatedAt: new Date().toISOString(),
    modelVersion: runtime.artifact.version,
    totalImages: records.length,
    inScopeOverall: calcStats(inScope),
    trainedClassesOnly: calcStats(trainedOnly),
    untrainedClassesOnly: calcStats(untrainedOnly),
    bySource,
    byCrop,
    byClass,
    topConfusions,
    calibration,
    thresholdSweep: sweep,
    rejectReasons,
    oosSummary,
    syntheticNonLeafChecks: nonLeafChecks,
    latencyMs: {
      median: quantile(latencies, 0.5),
      p95: quantile(latencies, 0.95),
      max: Math.max(0, ...latencies),
    },
  };

  await fs.writeFile(SUMMARY_PATH, JSON.stringify(summary, null, 2));

  console.log('\n================ RIGOROUS EXTERNAL SCORECARD ================');
  console.log(`Total evaluated: ${records.length} (${inScope.length} in-scope, ${oos.length} out-of-scope crops)`);
  console.log(`OVERALL (in-scope, all classes):`, summary.inScopeOverall);
  console.log(`TRAINED CLASSES ONLY (n=${trainedOnly.length}):`, summary.trainedClassesOnly);
  console.log(`UNTRAINED CLASSES ONLY (n=${untrainedOnly.length}):`, summary.untrainedClassesOnly);
  console.log('\nBY SOURCE:');
  for (const [k, v] of Object.entries(bySource)) {
    console.log(`  ${k.padEnd(34)} n=${String(v.n).padStart(3)} | crop=${v.openCropAccPct}% | exact=${v.openExactAccPct}% | top3=${v.openTop3AccPct}% | locked=${v.lockedExactAccPct}% | rej=${v.rejectRatePct}%`);
  }
  console.log('\nBY CROP:');
  for (const [k, v] of Object.entries(byCrop)) {
    console.log(`  ${k.padEnd(18)} n=${String(v.n).padStart(3)} | crop=${v.openCropAccPct}% | exact=${v.openExactAccPct}% | locked=${v.lockedExactAccPct}% | rej=${v.rejectRatePct}%`);
  }
  console.log('\nCALIBRATION (Plantix likelihood tiers, open mode accepted):');
  for (const [k, v] of Object.entries(calibration)) {
    console.log(`  ${k.padEnd(14)} n=${String(v.n).padStart(3)} | avgConf=${v.avgConf}% | actualCrop=${v.cropAccPct}% | actualExact=${v.exactAccPct}%`);
  }
  console.log('\nTHRESHOLD SWEEP:');
  for (const row of sweep) {
    console.log(`  ${row.label.padEnd(26)} | cov=${row.coveragePct}% (${row.kept}) | crop=${row.cropAccOnKeptPct}% | exact=${row.exactAccOnKeptPct}% | OOS blocked=${row.oosRejectedPct}%`);
  }
  console.log('\nOUT-OF-SCOPE CROPS:', { n: oosSummary.n, falseAccept: oosSummary.falseAcceptCount, rate: oosSummary.falseAcceptRatePct + '%', highConf70Plus: oosSummary.falseAcceptHighConf70Plus });
  console.log('\nNON-LEAF SANITY:', nonLeafChecks);
  console.log('\nLATENCY (ms):', summary.latencyMs);
  console.log('\nTOP 15 CONFUSIONS:');
  for (const c of topConfusions.slice(0, 15)) console.log(`  ${String(c.count).padStart(3)}x  ${c.pair}`);
  console.log('\nSaved summary:', SUMMARY_PATH);
}

main().catch((err) => {
  console.error('EVAL FAILED:', err);
  process.exit(1);
});
