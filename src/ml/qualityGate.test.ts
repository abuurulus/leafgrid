import test from 'node:test';
import assert from 'node:assert/strict';
import sharp from 'sharp';
import { analyzeImageQuality } from './qualityGate';
import { classifyFeatureVector, extractEmbeddingFromBuffer, loadLocalModelRuntime } from './localClassifier';

async function buildLeafTestBuffer(): Promise<Buffer> {
  const width = 256;
  const height = 256;
  const raw = Buffer.alloc(width * height * 3);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 3;
      const inLeaf = Math.abs(x - 128) < 75 && Math.abs(y - 128) < 88;
      if (inLeaf) {
        // High-frequency crisp venation + green lamina texture
        const vein = (x + y) % 8 === 0 || (x - y + 256) % 11 === 0 ? 42 : 0;
        raw[idx] = 35 + vein;
        raw[idx + 1] = 148 + (vein ? 30 : ((x * 7 + y * 5) % 18));
        raw[idx + 2] = 38;
      } else {
        // Soft natural soil/field backdrop
        raw[idx] = 110 + ((x + y) % 12);
        raw[idx + 1] = 104 + ((x * 3) % 10);
        raw[idx + 2] = 88;
      }
    }
  }

  return sharp(raw, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
}

test('analyzeImageQuality accepts sharp well-lit leaf frame', async () => {
  const leafBuf = await buildLeafTestBuffer();
  const res = await analyzeImageQuality(leafBuf, { originalWidth: 1024, originalHeight: 1024 });
  assert.equal(res.passed, true);
  assert.equal(res.issueCode, 'none');
  assert.equal(res.metrics.colorHistogram32.length, 32);
  assert.ok(res.metrics.centerSharpness >= 6);
});

test('analyzeImageQuality accepts mild mobile softness and rejects extreme unreadable smear', async () => {
  const leafBuf = await buildLeafTestBuffer();
  const mildMobile = await sharp(leafBuf).blur(1.8).jpeg({ quality: 60 }).toBuffer();
  const mildRes = await analyzeImageQuality(mildMobile, { originalWidth: 1024, originalHeight: 1024 });
  assert.equal(mildRes.passed, true);

  const extremeSmear = await sharp(leafBuf).blur(14).jpeg().toBuffer();
  const res = await analyzeImageQuality(extremeSmear);
  assert.equal(res.passed, false);
  assert.equal(res.issueCode, 'motion_blur');
});

test('analyzeImageQuality rejects harsh sun glare', async () => {
  const leafBuf = await buildLeafTestBuffer();
  const glared = await sharp(leafBuf).modulate({ brightness: 3.5 }).linear(1.2, 90).jpeg().toBuffer();
  const res = await analyzeImageQuality(glared);
  assert.equal(res.passed, false);
  assert.equal(res.issueCode, 'overexposed_sunlight');
});

test('analyzeImageQuality rejects deep underexposed shadow', async () => {
  const leafBuf = await buildLeafTestBuffer();
  const dark = await sharp(leafBuf).modulate({ brightness: 0.06 }).jpeg().toBuffer();
  const res = await analyzeImageQuality(dark);
  assert.equal(res.passed, false);
  assert.equal(res.issueCode, 'too_dark_shadow');
});

test('analyzeImageQuality rejects tiny <64px image', async () => {
  const tiny = await sharp({
    create: { width: 32, height: 32, channels: 3, background: { r: 60, g: 130, b: 50 } },
  })
    .jpeg()
    .toBuffer();
  const res = await analyzeImageQuality(tiny);
  assert.equal(res.passed, false);
  assert.equal(res.issueCode, 'too_far_low_detail');
});

test('loadLocalModelRuntime loads trained 36-crop / 139-class v2.1.0 balanced ensemble artifact cleanly', async () => {
  const runtime = await loadLocalModelRuntime();
  assert.equal(runtime.artifact.version, '2.1.0');
  assert.equal(runtime.artifact.crops.length, 36);
  assert.equal(runtime.artifact.classes.length, 139);
  assert.equal(runtime.artifact.classes.includes('rice::leaf_smut'), false);
  assert.ok(runtime.diseaseHead2, 'Expected second ensemble disease head to be loaded');
  assert.ok(runtime.cropExperts.size >= 30, 'Expected per-crop experts to be loaded');

  // Scoped prediction obeys crop:<id> lock when gate passes
  const dummyVec = new Float32Array(runtime.artifact.inputDim);
  dummyVec[0] = 0.5;
  const res = classifyFeatureVector(runtime, dummyVec, 'crop:rice', 'precision');
  if (res.isLeaf) {
    assert.equal(res.cropId, 'rice');
    assert.ok(res.topCandidates.every((c) => c.cropId === 'rice'));
  }
});

test('extractEmbeddingFromBuffer handles mismatched originalWidth/Height hints & EXIF rotation safely', async () => {
  const leafBuf = await buildLeafTestBuffer();
  const rotatedResized = await sharp(leafBuf)
    .resize(320, 240, { fit: 'fill' })
    .withExif({ IFD0: { Orientation: '6' } })
    .jpeg()
    .toBuffer();

  const quality = await analyzeImageQuality(rotatedResized, {
    originalWidth: 4000,
    originalHeight: 3000,
  });
  quality.metrics.watermarkCornerScore = 0.1; // Force clean_full crop path
  quality.metrics.subjectBox = { ymin: 150, xmin: 180, ymax: 780, xmax: 800 }; // Force ROI crop path

  const emb = await extractEmbeddingFromBuffer(rotatedResized, {
    ttaFlip: true,
    qualityMetrics: quality.metrics,
  });
  assert.equal(emb.length, 1184);
});
