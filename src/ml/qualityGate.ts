import sharp from 'sharp';
import {
  JournalDefectCode,
  QualityIssueCode,
  SubjectBoundingBox,
} from '../utils/datasetLogic';

sharp.cache({ memory: 24, files: 0, items: 16 });
sharp.concurrency(2);

export interface QualityGateMetrics {
  width: number;
  height: number;
  centerSharpness: number;
  borderSharpness: number;
  meanLuma: number;
  overexposedRatio: number;
  darkRatio: number;
  plantColorRatio: number;
  skyRatioUpper: number;
  severityPct: number;
  backgroundClutterRatio: number;
  watermarkCornerScore: number;
  subjectBox: SubjectBoundingBox;
  colorHistogram32: number[]; // 16 hue bins + 8 sat bins + 8 val bins (L2-normalized)
}

export interface QualityGateResult {
  passed: boolean;
  issueCode: QualityIssueCode;
  rejectionReason: string;
  retakeTip: string;
  journalDefects: JournalDefectCode[];
  journalSummary: string;
  metrics: QualityGateMetrics;
}

export function getCleanCropRect(
  metrics: QualityGateMetrics,
  origW: number,
  origH: number,
  mode: 'clean_full' | 'roi' = 'roi'
): { left: number; top: number; width: number; height: number } | null {
  if (!origW || !origH || origW < 64 || origH < 64) return null;
  const trimBottom = metrics.watermarkCornerScore > 0.055 ? Math.round(origH * 0.88) : origH;

  if (mode === 'clean_full') {
    if (trimBottom === origH) return null;
    return { left: 0, top: 0, width: origW, height: Math.max(48, trimBottom) };
  }

  const sb = metrics.subjectBox;
  const boxWFrac = (sb.xmax - sb.xmin) / 1000;
  const boxHFrac = (sb.ymax - sb.ymin) / 1000;
  const areaFrac = boxWFrac * boxHFrac;
  // Only crop to ROI when foreground leaf occupies a bounded region (avoid trivial no-ops or tiny noise)
  if (areaFrac < 0.14 || areaFrac > 0.82) {
    return trimBottom < origH ? { left: 0, top: 0, width: origW, height: Math.max(48, trimBottom) } : null;
  }

  const padX = Math.round(((sb.xmax - sb.xmin) / 1000) * origW * 0.08);
  const padY = Math.round(((sb.ymax - sb.ymin) / 1000) * origH * 0.08);
  const left = Math.max(0, Math.round((sb.xmin / 1000) * origW) - padX);
  const top = Math.max(0, Math.round((sb.ymin / 1000) * origH) - padY);
  const right = Math.min(origW, Math.round((sb.xmax / 1000) * origW) + padX);
  const bottom = Math.min(trimBottom, Math.round((sb.ymax / 1000) * origH) + padY);
  const width = right - left;
  const height = bottom - top;
  if (width < 48 || height < 48) return null;
  return { left, top, width, height };
}

function rgbToHsv(r: number, g: number, b: number): [number, number, number] {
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

export async function analyzeImageQuality(
  imageBuffer: Buffer,
  metadataHints?: { originalWidth?: number; originalHeight?: number }
): Promise<QualityGateResult> {
  const instance = sharp(imageBuffer).rotate();
  const meta = await instance.metadata();
  const origW = metadataHints?.originalWidth || meta.width || 0;
  const origH = metadataHints?.originalHeight || meta.height || 0;

  if (!meta.width || !meta.height || Math.min(meta.width, meta.height) < 48) {
    return {
      passed: false,
      issueCode: 'too_far_low_detail',
      rejectionReason: 'Image resolution is too small (<48px) to inspect leaf morphology or disease lesions.',
      retakeTip: 'Move closer and upload or capture a clearer leaf photo.',
      journalDefects: ['low_resolution'],
      journalSummary: 'Image below minimum inspection resolution.',
      metrics: {
        width: origW,
        height: origH,
        centerSharpness: 0,
        borderSharpness: 0,
        meanLuma: 0,
        overexposedRatio: 0,
        darkRatio: 0,
        plantColorRatio: 0,
        skyRatioUpper: 0,
        severityPct: 0,
        backgroundClutterRatio: 0,
        watermarkCornerScore: 0,
        subjectBox: { ymin: 100, xmin: 100, ymax: 900, xmax: 900 },
        colorHistogram32: new Array(32).fill(0),
      },
    };
  }

  const size = 160;
  const { data } = await instance
    .resize(size, size, { fit: 'fill' })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const luma = new Float32Array(size * size);
  const plantMask = new Uint8Array(size * size);
  const greenMask = new Uint8Array(size * size);
  const lesionMask = new Uint8Array(size * size);

  const hueBins = new Float32Array(16);
  const satBins = new Float32Array(8);
  const valBins = new Float32Array(8);

  let lumaSum = 0;
  let overexposedCount = 0;
  let darkCount = 0;
  let plantCount = 0;
  let greenCount = 0;
  let lesionCount = 0;
  let centerOverexposed = 0;
  let centerDark = 0;
  let centerPixels = 0;
  let skyUpperCount = 0;
  let upperPixels = 0;

  // Border background median color estimation (outer 12% margin)
  const borderMargin = Math.floor(size * 0.12);
  let borderEdgeHot = 0;
  let borderTotal = 0;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = y * size + x;
      const o = idx * 3;
      const r = data[o];
      const g = data[o + 1];
      const b = data[o + 2];

      const yv = 0.299 * r + 0.587 * g + 0.114 * b;
      luma[idx] = yv;
      lumaSum += yv;

      const maxC = Math.max(r, g, b);
      if (maxC >= 248 && yv >= 238) overexposedCount++;
      if (yv < 20) darkCount++;

      // Upper 40% sky/horizon detector (blue sky or bright overcast sky)
      if (y < size * 0.4) {
        upperPixels++;
        const isBlueSky = b > r * 1.12 && b >= g * 0.95 && b > 125;
        const isOvercastSky = r > 205 && g > 205 && b > 210 && Math.abs(r - g) < 18 && b >= r;
        if (isBlueSky || isOvercastSky) skyUpperCount++;
      }

      const [h, s, v] = rgbToHsv(r, g, b);
      const hBin = Math.min(15, Math.floor((h / 360) * 16));
      const sBin = Math.min(7, Math.floor(s * 8));
      const vBin = Math.min(7, Math.floor(v * 8));
      hueBins[hBin] += 1;
      satBins[sBin] += 1;
      valBins[vBin] += 1;

      const isGreen = g > r * 0.98 && g > b * 1.04 && h >= 44 && h <= 168 && s >= 0.14 && v >= 0.12;
      const isLesionWarm = h >= 14 && h <= 56 && s >= 0.25 && v >= 0.18 && r > b * 1.24 && g < 220;
      if (isGreen) {
        greenMask[idx] = 1;
        plantMask[idx] = 1;
        greenCount++;
        plantCount++;
      } else if (isLesionWarm) {
        lesionMask[idx] = 1;
        plantMask[idx] = 1;
        lesionCount++;
        plantCount++;
      }

      const inCenter = x >= size * 0.2 && x <= size * 0.8 && y >= size * 0.2 && y <= size * 0.8;
      if (inCenter) {
        centerPixels++;
        if (maxC >= 248 && yv >= 238) centerOverexposed++;
        if (yv < 20) centerDark++;
      }
    }
  }

  let centerLapSum = 0;
  let centerLapCount = 0;
  let borderLapSum = 0;
  let borderLapCount = 0;
  let watermarkHot = 0;
  let watermarkPixels = 0;

  const colEnergy = new Float32Array(size);
  const rowEnergy = new Float32Array(size);
  let foregroundCount = 0;

  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const idx = y * size + x;
      const lap = Math.abs(
        4 * luma[idx] - luma[idx - 1] - luma[idx + 1] - luma[idx - size] - luma[idx + size]
      );

      const inCenter = x >= size * 0.2 && x <= size * 0.8 && y >= size * 0.2 && y <= size * 0.8;
      const isBorder =
        x < borderMargin || x >= size - borderMargin || y < borderMargin || y >= size - borderMargin;

      if (inCenter) {
        centerLapSum += lap;
        centerLapCount++;
      } else if (isBorder) {
        borderLapSum += lap;
        borderLapCount++;
        borderTotal++;
        if (lap > 24 && greenMask[idx] === 1) borderEdgeHot++;
      }

      // Full bottom watermark strip (catches ReLens / Redmi / Oppo / Vivo stamps in bottom center & corners)
      if (y > size * 0.86 && x >= size * 0.05 && x <= size * 0.95) {
        watermarkPixels++;
        if (lap > 32 && luma[idx] > 205) watermarkHot++;
      }

      // Salient foreground leaf weight: strong boost for chlorophyll green + sharp center detail, downweight dull border pixels
      const centerWeight = inCenter ? 1.45 : isBorder ? 0.35 : 0.85;
      const sal =
        greenMask[idx] === 1
          ? (1.0 + Math.min(1.5, lap / 32)) * centerWeight
          : lesionMask[idx] === 1 && inCenter
            ? (0.7 + Math.min(1.0, lap / 36)) * centerWeight
            : inCenter && lap > 22
              ? 0.45
              : 0;

      if (sal > 0) {
        colEnergy[x] += sal;
        rowEnergy[y] += sal;
        if (plantMask[idx] === 1) foregroundCount++;
      }
    }
  }

  // Locate compact foreground bounding box from smoothed 1D energy profiles (trims noisy background fringes)
  let minX = size;
  let maxX = 0;
  let minY = size;
  let maxY = 0;
  let peakCol = 0;
  let peakRow = 0;
  for (let i = 0; i < size; i++) {
    if (colEnergy[i] > peakCol) peakCol = colEnergy[i];
    if (rowEnergy[i] > peakRow) peakRow = rowEnergy[i];
  }
  const colThresh = Math.max(8, peakCol * 0.16);
  const rowThresh = Math.max(8, peakRow * 0.16);
  for (let x = 2; x < size - 2; x++) {
    const smooth = (colEnergy[x - 1] + colEnergy[x] + colEnergy[x + 1]) / 3;
    if (smooth >= colThresh) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
    }
  }
  for (let y = 2; y < size - 2; y++) {
    const smooth = (rowEnergy[y - 1] + rowEnergy[y] + rowEnergy[y + 1]) / 3;
    if (smooth >= rowThresh) {
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  const totalPx = size * size;
  const meanLuma = lumaSum / totalPx;
  const overexposedRatio = centerPixels > 0 ? centerOverexposed / centerPixels : overexposedCount / totalPx;
  const darkRatio = centerPixels > 0 ? centerDark / centerPixels : darkCount / totalPx;
  const plantColorRatio = plantCount / totalPx;
  const greenRatio = greenCount / totalPx;
  const skyRatioUpper = upperPixels > 0 ? skyUpperCount / upperPixels : 0;
  const centerSharpness = centerLapCount > 0 ? centerLapSum / centerLapCount : 0;
  const borderSharpness = borderLapCount > 0 ? borderLapSum / borderLapCount : 0;
  const backgroundClutterRatio = borderTotal > 0 ? borderEdgeHot / borderTotal : 0;
  const watermarkCornerScore = watermarkPixels > 0 ? watermarkHot / watermarkPixels : 0;

  let subjectBox: SubjectBoundingBox = { ymin: 80, xmin: 80, ymax: 920, xmax: 920 };
  if (foregroundCount > 80 && maxX > minX + 12 && maxY > minY + 12) {
    subjectBox = {
      ymin: Math.max(0, Math.round((minY / size) * 1000)),
      xmin: Math.max(0, Math.round((minX / size) * 1000)),
      ymax: Math.min(1000, Math.round((maxY / size) * 1000)),
      xmax: Math.min(1000, Math.round((maxX / size) * 1000)),
    };
  }

  // Estimate lesion severity inside the foreground ROI box
  let roiLesion = 0;
  let roiLeaf = 0;
  const bx0 = Math.max(0, Math.floor((subjectBox.xmin / 1000) * size));
  const bx1 = Math.min(size - 1, Math.ceil((subjectBox.xmax / 1000) * size));
  const by0 = Math.max(0, Math.floor((subjectBox.ymin / 1000) * size));
  const by1 = Math.min(size - 1, Math.ceil((subjectBox.ymax / 1000) * size));
  for (let y = by0; y <= by1; y++) {
    for (let x = bx0; x <= bx1; x++) {
      const idx = y * size + x;
      if (plantMask[idx] === 1) {
        roiLeaf++;
        if (lesionMask[idx] === 1) roiLesion++;
      }
    }
  }
  const severityPct = roiLeaf > 40 ? Math.min(100, Math.round((roiLesion / roiLeaf) * 100)) : Math.round((lesionCount / Math.max(1, greenCount + lesionCount)) * 100);

  // L2-normalized 32-dim HSV color histogram
  const rawHist = [...Array.from(hueBins), ...Array.from(satBins), ...Array.from(valBins)];
  let norm = 0;
  for (const val of rawHist) norm += val * val;
  norm = Math.sqrt(norm) || 1;
  const colorHistogram32 = rawHist.map((v) => v / norm);

  const metrics: QualityGateMetrics = {
    width: origW,
    height: origH,
    centerSharpness: Math.round(centerSharpness * 100) / 100,
    borderSharpness: Math.round(borderSharpness * 100) / 100,
    meanLuma: Math.round(meanLuma * 10) / 10,
    overexposedRatio: Math.round(overexposedRatio * 1000) / 1000,
    darkRatio: Math.round(darkRatio * 1000) / 1000,
    plantColorRatio: Math.round(plantColorRatio * 1000) / 1000,
    skyRatioUpper: Math.round(skyRatioUpper * 1000) / 1000,
    severityPct,
    backgroundClutterRatio: Math.round(backgroundClutterRatio * 1000) / 1000,
    watermarkCornerScore: Math.round(watermarkCornerScore * 1000) / 1000,
    subjectBox,
    colorHistogram32,
  };

  // Journal hygiene audit tags (advisory metadata — mild softness/low-res is accepted into dataset)
  const journalDefects: JournalDefectCode[] = [];
  if (Math.min(origW, origH) > 0 && Math.min(origW, origH) < 500) {
    journalDefects.push('low_resolution');
  }
  if (watermarkCornerScore > 0.055) {
    journalDefects.push('watermark_or_text');
  }
  if (backgroundClutterRatio > 0.3) {
    journalDefects.push('background_clutter');
  }
  if (centerSharpness < 4.5 || overexposedRatio > 0.35 || darkRatio > 0.72) {
    journalDefects.push('blur_or_glare');
  }

  // Mobile-friendly field quality gate: accept normal & mildly soft phone shots; reject only pitch-black, blown white, sky horizons, or completely smeared frames
  if (meanLuma < 12 || darkRatio > 0.9) {
    return {
      passed: false,
      issueCode: 'too_dark_shadow',
      rejectionReason: `Frame is nearly pitch black (mean brightness ${Math.round(meanLuma)}/255) to distinguish leaf tissue.`,
      retakeTip: 'Move into open light and retake.',
      journalDefects,
      journalSummary: 'Rejected for pitch-black exposure.',
      metrics,
    };
  }

  if (overexposedRatio > 0.7 || meanLuma > 250) {
    return {
      passed: false,
      issueCode: 'overexposed_sunlight',
      rejectionReason: 'Extreme whiteout glare completely washed out the center frame.',
      retakeTip: 'Shield the leaf lightly with your hand to reduce direct glare and retake.',
      journalDefects,
      journalSummary: 'Rejected for extreme whiteout glare.',
      metrics,
    };
  }

  const extremeSmear =
    centerSharpness < 1.05 || (centerSharpness < 2.6 && borderSharpness > centerSharpness * 3.8);
  if (extremeSmear) {
    return {
      passed: false,
      issueCode: 'motion_blur',
      rejectionReason: `Frame has extreme motion smear (center edge energy ${centerSharpness.toFixed(1)}) with no readable leaf features.`,
      retakeTip: 'Tap screen on the leaf blade and hold steady briefly before capturing.',
      journalDefects,
      journalSummary: 'Rejected for extreme unreadable smear.',
      metrics,
    };
  }

  // Distant field/sky landscape horizon check (calibrated on real field frames: skyUpper > 0.45 never occurs on close-up single-leaf photos)
  if (skyRatioUpper > 0.45 && greenRatio < 0.55) {
    return {
      passed: false,
      issueCode: 'too_far_low_detail',
      rejectionReason: 'Frame captures a wide field/sky horizon rather than a single close-up leaf.',
      retakeTip: 'Step closer and fill the frame with 1–2 individual leaves against a steady angle.',
      journalDefects,
      journalSummary: 'Rejected for distant field horizon framing.',
      metrics,
    };
  }

  const boxSpan = Math.max(subjectBox.xmax - subjectBox.xmin, subjectBox.ymax - subjectBox.ymin);
  if (boxSpan < 110 && foregroundCount < 25) {
    return {
      passed: false,
      issueCode: 'too_far_low_detail',
      rejectionReason: 'Target leaf area is too tiny in the frame to inspect symptoms.',
      retakeTip: 'Move slightly closer so a leaf blade fills more of the center frame.',
      journalDefects,
      journalSummary: 'Rejected for distant/low-detail subject framing.',
      metrics,
    };
  }

  return {
    passed: true,
    issueCode: 'none',
    rejectionReason: '',
    retakeTip: '',
    journalDefects,
    journalSummary:
      journalDefects.length === 0
        ? 'Clean foreground leaf framing, crisp venation/lesion focus, and no visible watermarks.'
        : 'Accepted for training/dataset; review flagged journal framing items before publication.',
    metrics,
  };
}
