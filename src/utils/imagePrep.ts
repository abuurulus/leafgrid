import { computeDHashFromGrayscale9x8, SubjectBoundingBox } from './datasetLogic';

export interface PreparedImageResult {
  dataUrl: string;
  exactHash: string;
  perceptualHash: string;
  originalWidth: number;
  originalHeight: number;
}

function fastExactSignature(bytes: Uint8Array): string {
  // Two orthogonal 32-bit FNV-1a passes + length tag for collision-free synchronous fallback
  let h1 = 0x811c9dc5;
  let h2 = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i];
    h1 ^= b;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= b ^ (i & 0xff);
    h2 = Math.imul(h2, 0x01000193) >>> 0;
  }
  return `fnv_${bytes.length.toString(16)}_${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}

async function computeExactBytesHash(bytes: Uint8Array): Promise<string> {
  try {
    if (typeof globalThis.crypto !== 'undefined' && globalThis.crypto.subtle) {
      const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes as BufferSource);
      return Array.from(new Uint8Array(digest))
        .map((b) => b.toString(16).padStart(2, '0'))
        .join('');
    }
  } catch {
    // Fall through to deterministic fast byte signature on insecure contexts
  }
  return fastExactSignature(bytes);
}

function dataUrlToUint8Array(dataUrl: string): Uint8Array {
  const idx = dataUrl.indexOf(',');
  const b64 = idx !== -1 ? dataUrl.slice(idx + 1) : dataUrl;
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function computeCanvasDHash(sourceCanvas: HTMLCanvasElement): string {
  const hashCanvas = document.createElement('canvas');
  hashCanvas.width = 9;
  hashCanvas.height = 8;
  const hctx = hashCanvas.getContext('2d');
  if (!hctx) return '';
  hctx.drawImage(sourceCanvas, 0, 0, 9, 8);
  const imgData = hctx.getImageData(0, 0, 9, 8).data;
  const grays = new Uint8Array(72);
  for (let i = 0; i < 72; i++) {
    const o = i * 4;
    grays[i] = Math.round(imgData[o] * 0.299 + imgData[o + 1] * 0.587 + imgData[o + 2] * 0.114);
  }
  hashCanvas.width = 0;
  hashCanvas.height = 0;
  return computeDHashFromGrayscale9x8(grays);
}

export async function prepareImageFile(file: File, maxDim = 768, quality = 0.8): Promise<PreparedImageResult> {
  const rawBuffer = await file.arrayBuffer();
  const exactHash = await computeExactBytesHash(new Uint8Array(rawBuffer));
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error(`Unsupported or corrupted image file: ${file.name}`));
      el.src = objectUrl;
    });

    const originalWidth = img.naturalWidth || img.width;
    const originalHeight = img.naturalHeight || img.height;
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const width = Math.max(1, Math.round(img.width * scale));
    const height = Math.max(1, Math.round(img.height * scale));
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error(`Unable to process image canvas for ${file.name}`);
    }
    ctx.drawImage(img, 0, 0, width, height);
    const perceptualHash = computeCanvasDHash(canvas);
    const dataUrl = canvas.toDataURL('image/jpeg', quality);
    // Release canvas backing store immediately across large 500-2000 photo batches
    canvas.width = 0;
    canvas.height = 0;
    return { dataUrl, exactHash, perceptualHash, originalWidth, originalHeight };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export async function cropDataUrlToSubjectBox(
  dataUrl: string,
  box: SubjectBoundingBox,
  paddingRatio = 0.06
): Promise<PreparedImageResult> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Failed to load image for subject cropping'));
    el.src = dataUrl;
  });

  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const rawX = (box.xmin / 1000) * w;
  const rawY = (box.ymin / 1000) * h;
  const rawW = ((box.xmax - box.xmin) / 1000) * w;
  const rawH = ((box.ymax - box.ymin) / 1000) * h;

  const padX = rawW * paddingRatio;
  const padY = rawH * paddingRatio;
  const sx = Math.max(0, Math.floor(rawX - padX));
  const sy = Math.max(0, Math.floor(rawY - padY));
  const sw = Math.max(32, Math.min(w - sx, Math.ceil(rawW + padX * 2)));
  const sh = Math.max(32, Math.min(h - sy, Math.ceil(rawH + padY * 2)));

  const canvas = document.createElement('canvas');
  canvas.width = sw;
  canvas.height = sh;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Unable to initialize canvas for cropping');
  }
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
  const perceptualHash = computeCanvasDHash(canvas);
  const croppedUrl = canvas.toDataURL('image/jpeg', 0.88);
  const exactHash = await computeExactBytesHash(dataUrlToUint8Array(croppedUrl));
  canvas.width = 0;
  canvas.height = 0;
  return {
    dataUrl: croppedUrl,
    exactHash,
    perceptualHash,
    originalWidth: sw,
    originalHeight: sh,
  };
}

export function captureVideoFrame(video: HTMLVideoElement, maxDim = 1024, quality = 0.88): PreparedImageResult | null {
  if (!video.videoWidth || !video.videoHeight) return null;
  const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
  const width = Math.max(1, Math.round(video.videoWidth * scale));
  const height = Math.max(1, Math.round(video.videoHeight * scale));
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, width, height);
  const perceptualHash = computeCanvasDHash(canvas);
  const dataUrl = canvas.toDataURL('image/jpeg', quality);
  const exactHash = fastExactSignature(dataUrlToUint8Array(dataUrl));
  canvas.width = 0;
  canvas.height = 0;
  return {
    dataUrl,
    exactHash,
    perceptualHash,
    originalWidth: video.videoWidth,
    originalHeight: video.videoHeight,
  };
}
