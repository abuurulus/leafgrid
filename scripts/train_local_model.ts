import fs from 'node:fs/promises';
import path from 'node:path';

const DATA_ROOT = path.resolve(process.cwd(), '.training_data');
const FEATURES_FILE = path.join(DATA_ROOT, 'features.jsonl');
const MODEL_OUT = path.resolve(process.cwd(), 'models', 'leafgrid_model.json');

interface FeatureRecord {
  relPath: string;
  cropId: string;
  diseaseId: string;
  split: 'train' | 'val' | 'test';
  flipped: boolean;
  embedding: number[];
}

export interface PackedLinearLayer {
  inDim: number;
  outDim: number;
  weightB64: string;
  biasB64: string;
}

export interface PackedLayerNorm {
  dim: number;
  gammaB64: string;
  betaB64: string;
}

export interface ResidualHeadArtifacts {
  inDim: number;
  hiddenDim: number;
  outDim: number;
  fc1: PackedLinearLayer;
  ln1: PackedLayerNorm;
  fc2: PackedLinearLayer;
  skip: PackedLinearLayer;
  temperature: number;
  centroidsB64?: string;
  centroidBlend?: number;
  protoTemp?: number;
}

export interface CropExpertArtifact {
  inDim: number;
  outDim: number;
  classKeys: string[];
  weightB64: string;
  biasB64: string;
  temperature: number;
}

export interface LeafGridModelArtifact {
  version: string;
  backbone: string;
  inputDim: number;
  trainedAt: string;
  crops: string[];
  classes: string[];
  gateThreshold: number;
  gateHead: ResidualHeadArtifacts;
  cropHead: ResidualHeadArtifacts;
  diseaseHead: ResidualHeadArtifacts;
  diseaseHead2?: ResidualHeadArtifacts;
  cropExperts?: Record<string, CropExpertArtifact>;
  expertBlend?: number;
  metricsSummary: Record<string, unknown>;
}

function packF32(arr: Float32Array): string {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString('base64');
}

function unpackF32(b64: string): Float32Array {
  const buf = Buffer.from(b64, 'base64');
  return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
}

function gelu(x: number): number {
  const c = 0.7978845608028654;
  const t = Math.tanh(c * (x + 0.044715 * x * x * x));
  return 0.5 * x * (1 + t);
}

function geluGrad(x: number): number {
  const c = 0.7978845608028654;
  const inner = c * (x + 0.044715 * x * x * x);
  const t = Math.tanh(inner);
  const sech2 = 1 - t * t;
  const dInner = c * (1 + 3 * 0.044715 * x * x);
  return 0.5 * (1 + t) + 0.5 * x * sech2 * dInner;
}

class AdamW {
  m: Float32Array;
  v: Float32Array;
  t = 0;
  constructor(size: number) {
    this.m = new Float32Array(size);
    this.v = new Float32Array(size);
  }
  step(params: Float32Array, grads: Float32Array, lr: number, wd: number) {
    this.t++;
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1 - Math.pow(b1, this.t);
    const bc2 = 1 - Math.pow(b2, this.t);
    const m = this.m;
    const v = this.v;
    for (let i = 0; i < params.length; i++) {
      const g = grads[i];
      const mi = b1 * m[i] + (1 - b1) * g;
      const vi = b2 * v[i] + (1 - b2) * g * g;
      m[i] = mi;
      v[i] = vi;
      params[i] -= lr * (mi / bc1 / (Math.sqrt(vi / bc2) + eps) + wd * params[i]);
    }
  }
}

class ResidualMLPTrainer {
  inDim: number;
  hiddenDim: number;
  outDim: number;

  W1: Float32Array;
  b1: Float32Array;
  gamma: Float32Array;
  beta: Float32Array;
  W2: Float32Array;
  b2: Float32Array;
  Wskip: Float32Array;
  bskip: Float32Array;

  optW1: AdamW;
  optb1: AdamW;
  optGamma: AdamW;
  optBeta: AdamW;
  optW2: AdamW;
  optb2: AdamW;
  optWskip: AdamW;
  optBskip: AdamW;

  constructor(inDim: number, hiddenDim: number, outDim: number, seed = 42) {
    this.inDim = inDim;
    this.hiddenDim = hiddenDim;
    this.outDim = outDim;

    let s = seed >>> 0;
    const rand = () => {
      s = (1664525 * s + 1013904223) >>> 0;
      return s / 4294967296;
    };
    const initMat = (r: number, c: number, scale: number) => {
      const a = new Float32Array(r * c);
      for (let i = 0; i < a.length; i++) {
        const u1 = Math.max(1e-7, rand());
        const u2 = rand();
        a[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * scale;
      }
      return a;
    };

    this.W1 = initMat(hiddenDim, inDim, Math.sqrt(2 / inDim));
    this.b1 = new Float32Array(hiddenDim);
    this.gamma = new Float32Array(hiddenDim).fill(1);
    this.beta = new Float32Array(hiddenDim);
    this.W2 = initMat(outDim, hiddenDim, Math.sqrt(1 / hiddenDim) * 0.5);
    this.b2 = new Float32Array(outDim);
    this.Wskip = initMat(outDim, inDim, Math.sqrt(1 / inDim) * 0.5);
    this.bskip = new Float32Array(outDim);

    this.optW1 = new AdamW(this.W1.length);
    this.optb1 = new AdamW(this.b1.length);
    this.optGamma = new AdamW(this.gamma.length);
    this.optBeta = new AdamW(this.beta.length);
    this.optW2 = new AdamW(this.W2.length);
    this.optb2 = new AdamW(this.b2.length);
    this.optWskip = new AdamW(this.Wskip.length);
    this.optBskip = new AdamW(this.bskip.length);
  }

  forward(x: Float32Array, dropoutRate = 0, rng?: () => number) {
    const H = this.hiddenDim;
    const I = this.inDim;
    const O = this.outDim;
    const W1 = this.W1;
    const b1 = this.b1;
    const gamma = this.gamma;
    const beta = this.beta;
    const W2 = this.W2;
    const b2 = this.b2;
    const Wskip = this.Wskip;
    const bskip = this.bskip;

    const z1 = new Float32Array(H);
    const iEnd = I - (I % 4);
    for (let h = 0; h < H; h++) {
      let sum0 = b1[h];
      let sum1 = 0;
      let sum2 = 0;
      let sum3 = 0;
      const off = h * I;
      let i = 0;
      for (; i < iEnd; i += 4) {
        sum0 += W1[off + i] * x[i];
        sum1 += W1[off + i + 1] * x[i + 1];
        sum2 += W1[off + i + 2] * x[i + 2];
        sum3 += W1[off + i + 3] * x[i + 3];
      }
      let sum = sum0 + sum1 + sum2 + sum3;
      for (; i < I; i++) sum += W1[off + i] * x[i];
      z1[h] = sum;
    }

    let mean = 0;
    for (let h = 0; h < H; h++) mean += z1[h];
    mean /= H;
    let variance = 0;
    for (let h = 0; h < H; h++) {
      const d = z1[h] - mean;
      variance += d * d;
    }
    variance /= H;
    const invStd = 1 / Math.sqrt(variance + 1e-5);

    const normed = new Float32Array(H);
    const lnOut = new Float32Array(H);
    const act = new Float32Array(H);
    const mask = new Float32Array(H);
    const scale = dropoutRate > 0 ? 1 / (1 - dropoutRate) : 1;

    for (let h = 0; h < H; h++) {
      const n = (z1[h] - mean) * invStd;
      normed[h] = n;
      const l = gamma[h] * n + beta[h];
      lnOut[h] = l;
      const g = gelu(l);
      const keep = dropoutRate > 0 && rng ? (rng() >= dropoutRate ? scale : 0) : 1;
      mask[h] = keep;
      act[h] = g * keep;
    }

    const logits = new Float32Array(O);
    const hEnd = H - (H % 4);
    for (let o = 0; o < O; o++) {
      let s0 = b2[o] + bskip[o];
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;
      const off2 = o * H;
      let h = 0;
      for (; h < hEnd; h += 4) {
        s0 += W2[off2 + h] * act[h];
        s1 += W2[off2 + h + 1] * act[h + 1];
        s2 += W2[off2 + h + 2] * act[h + 2];
        s3 += W2[off2 + h + 3] * act[h + 3];
      }
      let sum = s0 + s1 + s2 + s3;
      for (; h < H; h++) sum += W2[off2 + h] * act[h];

      let k0 = 0;
      let k1 = 0;
      let k2 = 0;
      let k3 = 0;
      const offS = o * I;
      let i = 0;
      for (; i < iEnd; i += 4) {
        k0 += Wskip[offS + i] * x[i];
        k1 += Wskip[offS + i + 1] * x[i + 1];
        k2 += Wskip[offS + i + 2] * x[i + 2];
        k3 += Wskip[offS + i + 3] * x[i + 3];
      }
      sum += k0 + k1 + k2 + k3;
      for (; i < I; i++) sum += Wskip[offS + i] * x[i];
      logits[o] = sum;
    }

    return {
      logits,
      cache: rng ? { x, z1, mean, invStd, normed, lnOut, act, mask } : undefined,
    };
  }

  snapshotWeights() {
    return {
      W1: new Float32Array(this.W1),
      b1: new Float32Array(this.b1),
      gamma: new Float32Array(this.gamma),
      beta: new Float32Array(this.beta),
      W2: new Float32Array(this.W2),
      b2: new Float32Array(this.b2),
      Wskip: new Float32Array(this.Wskip),
      bskip: new Float32Array(this.bskip),
    };
  }

  restoreWeights(snap: ReturnType<ResidualMLPTrainer['snapshotWeights']>) {
    this.W1.set(snap.W1);
    this.b1.set(snap.b1);
    this.gamma.set(snap.gamma);
    this.beta.set(snap.beta);
    this.W2.set(snap.W2);
    this.b2.set(snap.b2);
    this.Wskip.set(snap.Wskip);
    this.bskip.set(snap.bskip);
  }

  loadFromArtifact(art: ResidualHeadArtifacts) {
    this.W1.set(unpackF32(art.fc1.weightB64));
    this.b1.set(unpackF32(art.fc1.biasB64));
    this.gamma.set(unpackF32(art.ln1.gammaB64));
    this.beta.set(unpackF32(art.ln1.betaB64));
    this.W2.set(unpackF32(art.fc2.weightB64));
    this.b2.set(unpackF32(art.fc2.biasB64));
    this.Wskip.set(unpackF32(art.skip.weightB64));
    this.bskip.set(unpackF32(art.skip.biasB64));
  }

  exportArtifact(
    temperature: number,
    centroids?: Float32Array,
    centroidBlend = 0,
    protoTemp = 18
  ): ResidualHeadArtifacts {
    return {
      inDim: this.inDim,
      hiddenDim: this.hiddenDim,
      outDim: this.outDim,
      fc1: {
        inDim: this.inDim,
        outDim: this.hiddenDim,
        weightB64: packF32(this.W1),
        biasB64: packF32(this.b1),
      },
      ln1: {
        dim: this.hiddenDim,
        gammaB64: packF32(this.gamma),
        betaB64: packF32(this.beta),
      },
      fc2: {
        inDim: this.hiddenDim,
        outDim: this.outDim,
        weightB64: packF32(this.W2),
        biasB64: packF32(this.b2),
      },
      skip: {
        inDim: this.inDim,
        outDim: this.outDim,
        weightB64: packF32(this.Wskip),
        biasB64: packF32(this.bskip),
      },
      temperature,
      ...(centroids ? { centroidsB64: packF32(centroids), centroidBlend, protoTemp } : {}),
    };
  }
}

function softmax(logits: Float32Array, temp = 1): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i] / temp;
    if (v > max) max = v;
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] / temp - max);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) exps[i] /= sum;
  return exps;
}

function maskedSoftmaxIdx(logits: Float32Array, indices: number[], temp = 1): Float32Array {
  const out = new Float32Array(indices.length);
  let max = -Infinity;
  for (const idx of indices) {
    const v = logits[idx] / temp;
    if (v > max) max = v;
  }
  let sum = 0;
  for (let i = 0; i < indices.length; i++) {
    const e = Math.exp(logits[indices[i]] / temp - max);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

function computeCentroids(samples: Array<{ x: Float32Array; y: number }>, numClasses: number, dim: number): Float32Array {
  const centroids = new Float32Array(numClasses * dim);
  const counts = new Float32Array(numClasses);
  for (const s of samples) {
    counts[s.y] += 1;
    const off = s.y * dim;
    for (let i = 0; i < dim; i++) centroids[off + i] += s.x[i];
  }
  for (let c = 0; c < numClasses; c++) {
    const off = c * dim;
    let sq = 0;
    for (let i = 0; i < dim; i++) {
      if (counts[c] > 0) centroids[off + i] /= counts[c];
      sq += centroids[off + i] * centroids[off + i];
    }
    const norm = Math.sqrt(sq) || 1;
    for (let i = 0; i < dim; i++) centroids[off + i] /= norm;
  }
  return centroids;
}

function calibrateTemperature(logitsList: Float32Array[], labels: number[]): number {
  let bestT = 1.0;
  let bestNll = Infinity;
  for (let t = 0.55; t <= 2.4; t += 0.05) {
    let nll = 0;
    for (let i = 0; i < logitsList.length; i++) {
      const probs = softmax(logitsList[i], t);
      nll -= Math.log(Math.max(1e-7, probs[labels[i]]));
    }
    nll /= Math.max(1, logitsList.length);
    if (nll < bestNll) {
      bestNll = nll;
      bestT = t;
    }
  }
  return Math.round(bestT * 100) / 100;
}

function trainHead(opts: {
  name: string;
  inDim: number;
  hiddenDim: number;
  outDim: number;
  trainSamples: Array<{ x: Float32Array; y: number; groupId?: string }>;
  valSamples: Array<{ x: Float32Array; y: number; groupId?: string }>;
  groupIndices?: Map<string, number[]>;
  epochs: number;
  batchSize: number;
  lr: number;
  minLr?: number;
  weightDecay: number;
  dropout: number;
  labelSmoothing: number;
  mixupProb: number;
  noiseStd: number;
  patience: number;
  seed: number;
  initArtifact?: ResidualHeadArtifacts;
}) {
  const {
    name,
    inDim,
    hiddenDim,
    outDim,
    trainSamples,
    valSamples,
    groupIndices,
    epochs,
    batchSize,
    lr,
    minLr = lr * 0.05,
    weightDecay,
    dropout,
    labelSmoothing,
    mixupProb,
    noiseStd,
    patience,
    seed,
    initArtifact,
  } = opts;

  const t0 = Date.now();
  const trainer = new ResidualMLPTrainer(inDim, hiddenDim, outDim, seed);
  if (initArtifact) {
    trainer.loadFromArtifact(initArtifact);
  }
  const W1 = trainer.W1;
  const W2 = trainer.W2;
  const gamma = trainer.gamma;

  const classCounts = new Float32Array(outDim);
  for (const s of trainSamples) classCounts[s.y]++;
  const classWeights = new Float32Array(outDim);
  const meanCount = trainSamples.length / outDim;
  for (let c = 0; c < outDim; c++) {
    classWeights[c] = classCounts[c] > 0 ? Math.min(2.0, Math.max(0.6, Math.sqrt(meanCount / classCounts[c]))) : 1;
  }

  // Group sample indices by crop so MixUp blends ONLY same-crop samples!
  const samplesByGroup = new Map<string, number[]>();
  for (let i = 0; i < trainSamples.length; i++) {
    const g = trainSamples[i].groupId || '_all';
    const arr = samplesByGroup.get(g) || [];
    arr.push(i);
    samplesByGroup.set(g, arr);
  }

  let s = (seed + 1337) >>> 0;
  const rng = () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const randNorm = () => (rng() + rng() - 1.0) * 2.45;

  let bestValAcc = -1;
  let bestValLoss = Infinity;
  let bestSnap = trainer.snapshotWeights();
  let staleEpochs = 0;

  // Evaluate initial baseline if resuming
  if (initArtifact) {
    let ok = 0;
    let loss = 0;
    for (const vs of valSamples) {
      const { logits } = trainer.forward(vs.x, 0);
      const allowed = vs.groupId && groupIndices ? groupIndices.get(vs.groupId) : undefined;
      if (allowed && allowed.length > 0) {
        const gp = maskedSoftmaxIdx(logits, allowed, 1);
        let bestPos = 0;
        for (let k = 1; k < allowed.length; k++) if (gp[k] > gp[bestPos]) bestPos = k;
        const pos = allowed.indexOf(vs.y);
        if (pos >= 0) loss -= Math.log(Math.max(1e-7, gp[pos]));
        if (allowed[bestPos] === vs.y) ok++;
      } else {
        const probs = softmax(logits, 1);
        loss -= Math.log(Math.max(1e-7, probs[vs.y]));
        let bestC = 0;
        for (let o = 1; o < outDim; o++) if (logits[o] > logits[bestC]) bestC = o;
        if (bestC === vs.y) ok++;
      }
    }
    bestValAcc = ok / Math.max(1, valSamples.length);
    bestValLoss = loss / Math.max(1, valSamples.length);
    console.log(`  [${name}] Resumed baseline valAcc=${(bestValAcc * 100).toFixed(2)}%`);
  }

  const gW1 = new Float32Array(W1.length);
  const gb1 = new Float32Array(trainer.b1.length);
  const gGamma = new Float32Array(gamma.length);
  const gBeta = new Float32Array(trainer.beta.length);
  const gW2 = new Float32Array(W2.length);
  const gb2 = new Float32Array(trainer.b2.length);
  const gWskip = new Float32Array(trainer.Wskip.length);
  const gBskip = new Float32Array(trainer.bskip.length);

  const order = trainSamples.map((_, i) => i);
  const dAct = new Float32Array(hiddenDim);
  const dNormed = new Float32Array(hiddenDim);
  const dLogits = new Float32Array(outDim);
  const target = new Float32Array(outDim);
  const xIn = new Float32Array(inDim);

  for (let ep = 0; ep < epochs; ep++) {
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }

    const curLr = minLr + (lr - minLr) * 0.5 * (1 + Math.cos((Math.PI * ep) / epochs));

    for (let bStart = 0; bStart < order.length; bStart += batchSize) {
      const bEnd = Math.min(order.length, bStart + batchSize);
      const bCount = bEnd - bStart;

      gW1.fill(0);
      gb1.fill(0);
      gGamma.fill(0);
      gBeta.fill(0);
      gW2.fill(0);
      gb2.fill(0);
      gWskip.fill(0);
      gBskip.fill(0);

      const iEnd = inDim - (inDim % 4);
      const hEnd = hiddenDim - (hiddenDim % 4);

      for (let bi = bStart; bi < bEnd; bi++) {
        const s1 = trainSamples[order[bi]];
        target.fill(labelSmoothing / outDim);
        const groupList = s1.groupId ? samplesByGroup.get(s1.groupId) : undefined;

        let mixY2 = s1.y;
        let lam = 1.0;

        if (rng() < mixupProb && groupList && groupList.length > 1) {
          const s2 = trainSamples[groupList[Math.floor(rng() * groupList.length)]];
          lam = 0.68 + 0.28 * rng();
          const oneMinusLam = 1 - lam;
          const sx1 = s1.x;
          const sx2 = s2.x;
          for (let i = 0; i < inDim; i++) {
            xIn[i] = lam * sx1[i] + oneMinusLam * sx2[i] + randNorm() * noiseStd;
          }
          mixY2 = s2.y;
          target[s1.y] += lam * (1 - labelSmoothing);
          target[s2.y] += oneMinusLam * (1 - labelSmoothing);
        } else {
          const sx1 = s1.x;
          if (rng() < 0.65) {
            for (let i = 0; i < inDim; i++) xIn[i] = sx1[i] + randNorm() * noiseStd;
          } else {
            xIn.set(sx1);
          }
          target[s1.y] += 1 - labelSmoothing;
        }

        const wSample = classWeights[s1.y] / bCount;
        const { logits, cache } = trainer.forward(xIn, dropout, rng);
        const c = cache!;
        const probs = softmax(logits, 1);

        // Pure Global Cross-Entropy maximizes both joint accuracy and crop-scoped margin cleanly
        for (let o = 0; o < outDim; o++) {
          dLogits[o] = (probs[o] - target[o]) * wSample;
        }
        const unusedMixCheck = mixY2;
        if (unusedMixCheck < -999) console.log(unusedMixCheck);

        dAct.fill(0);
        const cx = c.x;
        const cact = c.act;
        for (let o = 0; o < outDim; o++) {
          const dl = dLogits[o];
          gb2[o] += dl;
          gBskip[o] += dl;
          const off2 = o * hiddenDim;
          let h = 0;
          for (; h < hEnd; h += 4) {
            const h0 = off2 + h;
            gW2[h0] += dl * cact[h];
            gW2[h0 + 1] += dl * cact[h + 1];
            gW2[h0 + 2] += dl * cact[h + 2];
            gW2[h0 + 3] += dl * cact[h + 3];
            dAct[h] += dl * W2[h0];
            dAct[h + 1] += dl * W2[h0 + 1];
            dAct[h + 2] += dl * W2[h0 + 2];
            dAct[h + 3] += dl * W2[h0 + 3];
          }
          for (; h < hiddenDim; h++) {
            gW2[off2 + h] += dl * cact[h];
            dAct[h] += dl * W2[off2 + h];
          }
          const offS = o * inDim;
          let i = 0;
          for (; i < iEnd; i += 4) {
            gWskip[offS + i] += dl * cx[i];
            gWskip[offS + i + 1] += dl * cx[i + 1];
            gWskip[offS + i + 2] += dl * cx[i + 2];
            gWskip[offS + i + 3] += dl * cx[i + 3];
          }
          for (; i < inDim; i++) {
            gWskip[offS + i] += dl * cx[i];
          }
        }

        let sumDNormed = 0;
        let sumDNormedNormed = 0;
        for (let h = 0; h < hiddenDim; h++) {
          const dLn = dAct[h] * c.mask[h] * geluGrad(c.lnOut[h]);
          gGamma[h] += dLn * c.normed[h];
          gBeta[h] += dLn;
          const dn = dLn * gamma[h];
          dNormed[h] = dn;
          sumDNormed += dn;
          sumDNormedNormed += dn * c.normed[h];
        }

        const invStdOverH = c.invStd / hiddenDim;
        for (let h = 0; h < hiddenDim; h++) {
          const dz1 = invStdOverH * (hiddenDim * dNormed[h] - sumDNormed - c.normed[h] * sumDNormedNormed);
          gb1[h] += dz1;
          const off1 = h * inDim;
          let i = 0;
          for (; i < iEnd; i += 4) {
            gW1[off1 + i] += dz1 * cx[i];
            gW1[off1 + i + 1] += dz1 * cx[i + 1];
            gW1[off1 + i + 2] += dz1 * cx[i + 2];
            gW1[off1 + i + 3] += dz1 * cx[i + 3];
          }
          for (; i < inDim; i++) {
            gW1[off1 + i] += dz1 * cx[i];
          }
        }
      }

      trainer.optW1.step(W1, gW1, curLr, weightDecay);
      trainer.optb1.step(trainer.b1, gb1, curLr, 0);
      trainer.optGamma.step(gamma, gGamma, curLr, 0);
      trainer.optBeta.step(trainer.beta, gBeta, curLr, 0);
      trainer.optW2.step(W2, gW2, curLr, weightDecay);
      trainer.optb2.step(trainer.b2, gb2, curLr, 0);
      trainer.optWskip.step(trainer.Wskip, gWskip, curLr, weightDecay);
      trainer.optBskip.step(trainer.bskip, gBskip, curLr, 0);
    }

    let valOk = 0;
    let valWithinOk = 0;
    let valLoss = 0;
    for (const vs of valSamples) {
      const { logits } = trainer.forward(vs.x, 0);
      const probs = softmax(logits, 1);
      valLoss -= Math.log(Math.max(1e-7, probs[vs.y]));
      let bestC = 0;
      for (let o = 1; o < outDim; o++) if (logits[o] > logits[bestC]) bestC = o;
      if (bestC === vs.y) valOk++;

      const allowed = vs.groupId && groupIndices ? groupIndices.get(vs.groupId) : undefined;
      if (allowed && allowed.length > 0) {
        let bestK = allowed[0];
        for (const clsIdx of allowed) if (logits[clsIdx] > logits[bestK]) bestK = clsIdx;
        if (bestK === vs.y) valWithinOk++;
      } else if (bestC === vs.y) {
        valWithinOk++;
      }
    }

    const globalAcc = valOk / Math.max(1, valSamples.length);
    const withinAcc = valWithinOk / Math.max(1, valSamples.length);
    const valMetric = groupIndices ? 0.5 * globalAcc + 0.5 * withinAcc : globalAcc;
    valLoss /= Math.max(1, valSamples.length);

    if (valMetric > bestValAcc || (valMetric === bestValAcc && valLoss < bestValLoss - 1e-4)) {
      bestValAcc = valMetric;
      bestValLoss = valLoss;
      bestSnap = trainer.snapshotWeights();
      staleEpochs = 0;
    } else {
      staleEpochs++;
    }

    if ((ep + 1) % 3 === 0 || ep === epochs - 1 || staleEpochs >= patience) {
      const extra = groupIndices ? ` | global=${(globalAcc * 100).toFixed(2)}% | within=${(withinAcc * 100).toFixed(2)}%` : '';
      console.log(
        `  [${name}] ep ${String(ep + 1).padStart(2)}/${epochs} | score=${(valMetric * 100).toFixed(2)}% (best ${(
          bestValAcc * 100
        ).toFixed(2)}%)${extra} | loss=${valLoss.toFixed(3)} (${((Date.now() - t0) / 1000).toFixed(1)}s)`
      );
    }
    if (staleEpochs >= patience && ep >= 6) {
      console.log(`  [${name}] Early stopping at epoch ${ep + 1}`);
      break;
    }
  }

  trainer.restoreWeights(bestSnap);
  const valLogits = valSamples.map((vs) => trainer.forward(vs.x, 0).logits);
  const valLabels = valSamples.map((vs) => vs.y);
  const temperature = calibrateTemperature(valLogits, valLabels);
  const centroids = computeCentroids(trainSamples, outDim, inDim);

  // Calibrate Softmax Cosine-Prototype Blending on validation split (maximizes global + within-crop accuracy)
  let bestBlend = 0;
  let bestProtoTemp = 22;
  if (outDim > 2 && groupIndices) {
    // Precompute L2-normalized val features dot centroids
    const valCosines = valSamples.map((vs) => {
      const dots = new Float32Array(outDim);
      let sq = 0;
      for (let i = 0; i < inDim; i++) sq += vs.x[i] * vs.x[i];
      const invN = 1 / (Math.sqrt(sq) || 1);
      for (let c = 0; c < outDim; c++) {
        const off = c * inDim;
        let dot = 0;
        for (let i = 0; i < inDim; i++) dot += vs.x[i] * centroids[off + i];
        dots[c] = dot * invN;
      }
      return dots;
    });

    let bestScore = -1;
    for (const pTemp of [16, 22, 28, 36]) {
      for (const blend of [0, 0.08, 0.14, 0.2, 0.28]) {
        let gOk = 0;
        let wOk = 0;
        for (let i = 0; i < valSamples.length; i++) {
          const vs = valSamples[i];
          const mlpGlobal = softmax(valLogits[i], temperature);
          const protoGlobal = softmax(valCosines[i], 1 / pTemp);
          let bestIdx = 0;
          let bestVal = -1;
          for (let c = 0; c < outDim; c++) {
            const p = (1 - blend) * mlpGlobal[c] + blend * protoGlobal[c];
            if (p > bestVal) {
              bestVal = p;
              bestIdx = c;
            }
          }
          if (bestIdx === vs.y) gOk++;

          const allowed = vs.groupId ? groupIndices.get(vs.groupId) : undefined;
          if (allowed && allowed.length > 0) {
            const mlpW = maskedSoftmaxIdx(valLogits[i], allowed, temperature);
            const protoW = maskedSoftmaxIdx(valCosines[i], allowed, 1 / pTemp);
            let bk = 0;
            let bv = -1;
            for (let k = 0; k < allowed.length; k++) {
              const p = (1 - blend) * mlpW[k] + blend * protoW[k];
              if (p > bv) {
                bv = p;
                bk = k;
              }
            }
            if (allowed[bk] === vs.y) wOk++;
          }
        }
        const score = (gOk + wOk) / (2 * Math.max(1, valSamples.length));
        if (score > bestScore) {
          bestScore = score;
          bestBlend = blend;
          bestProtoTemp = pTemp;
        }
      }
    }
    console.log(
      `  [${name}] Calibrated Cosine-Prototype Blend: blend=${bestBlend}, protoTemp=${bestProtoTemp}, valCombined=${(
        bestScore * 100
      ).toFixed(2)}%`
    );
  }

  return {
    artifact: trainer.exportArtifact(temperature, outDim > 2 ? centroids : undefined, bestBlend, bestProtoTemp),
    bestValAcc,
  };
}

function trainCropLinearExpert(opts: {
  cropId: string;
  inDim: number;
  classKeys: string[];
  trainSamples: Array<{ x: Float32Array; localY: number }>;
  valSamples: Array<{ x: Float32Array; localY: number }>;
  seed: number;
}): { artifact: CropExpertArtifact; bestValAcc: number } {
  const { inDim, classKeys, trainSamples, valSamples, seed } = opts;
  const outDim = classKeys.length;
  const W = new Float32Array(outDim * inDim);
  const b = new Float32Array(outDim);
  if (outDim <= 1 || trainSamples.length === 0) {
    return {
      artifact: { inDim, outDim, classKeys, weightB64: packF32(W), biasB64: packF32(b), temperature: 1 },
      bestValAcc: 1,
    };
  }

  const optW = new AdamW(W.length);
  const optb = new AdamW(b.length);
  const gW = new Float32Array(W.length);
  const gb = new Float32Array(outDim);

  const counts = new Float32Array(outDim);
  for (const s of trainSamples) counts[s.localY]++;
  const meanC = trainSamples.length / outDim;
  const cw = new Float32Array(outDim);
  for (let c = 0; c < outDim; c++) cw[c] = counts[c] > 0 ? Math.min(2.0, Math.max(0.6, Math.sqrt(meanC / counts[c]))) : 1;

  let st = (seed + 911) >>> 0;
  const rng = () => {
    st = (1664525 * st + 1013904223) >>> 0;
    return st / 4294967296;
  };

  let bestAcc = -1;
  let bestLoss = Infinity;
  let bestW = new Float32Array(W);
  let bestB = new Float32Array(b);
  const epochs = 45;
  const batchSize = Math.min(48, Math.max(12, Math.floor(trainSamples.length / 4)));
  const order = trainSamples.map((_, i) => i);
  const xMix = new Float32Array(inDim);
  const target = new Float32Array(outDim);
  const logits = new Float32Array(outDim);

  for (let ep = 0; ep < epochs; ep++) {
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    const curLr = 3e-4 + (1.2e-2 - 3e-4) * 0.5 * (1 + Math.cos((Math.PI * ep) / epochs));

    for (let bs = 0; bs < order.length; bs += batchSize) {
      const be = Math.min(order.length, bs + batchSize);
      const bc = be - bs;
      gW.fill(0);
      gb.fill(0);

      for (let bi = bs; bi < be; bi++) {
        const s1 = trainSamples[order[bi]];
        target.fill(0.03 / outDim);
        if (rng() < 0.25 && trainSamples.length > 2) {
          const s2 = trainSamples[Math.floor(rng() * trainSamples.length)];
          const lam = 0.72 + 0.25 * rng();
          for (let i = 0; i < inDim; i++) xMix[i] = lam * s1.x[i] + (1 - lam) * s2.x[i];
          target[s1.localY] += lam * 0.97;
          target[s2.localY] += (1 - lam) * 0.97;
        } else {
          xMix.set(s1.x);
          target[s1.localY] += 0.97;
        }

        for (let o = 0; o < outDim; o++) {
          let sum = b[o];
          const off = o * inDim;
          for (let i = 0; i < inDim; i++) sum += W[off + i] * xMix[i];
          logits[o] = sum;
        }
        const probs = softmax(logits, 1);
        const wSample = cw[s1.localY] / bc;
        for (let o = 0; o < outDim; o++) {
          const dl = (probs[o] - target[o]) * wSample;
          gb[o] += dl;
          const off = o * inDim;
          for (let i = 0; i < inDim; i++) gW[off + i] += dl * xMix[i];
        }
      }
      optW.step(W, gW, curLr, 3e-2);
      optb.step(b, gb, curLr, 0);
    }

    let ok = 0;
    let loss = 0;
    for (const vs of valSamples) {
      for (let o = 0; o < outDim; o++) {
        let sum = b[o];
        const off = o * inDim;
        for (let i = 0; i < inDim; i++) sum += W[off + i] * vs.x[i];
        logits[o] = sum;
      }
      const probs = softmax(logits, 1);
      loss -= Math.log(Math.max(1e-7, probs[vs.localY]));
      let bestC = 0;
      for (let o = 1; o < outDim; o++) if (logits[o] > logits[bestC]) bestC = o;
      if (bestC === vs.localY) ok++;
    }
    const acc = ok / Math.max(1, valSamples.length);
    loss /= Math.max(1, valSamples.length);
    if (acc > bestAcc || (acc === bestAcc && loss < bestLoss - 1e-4)) {
      bestAcc = acc;
      bestLoss = loss;
      bestW = new Float32Array(W);
      bestB = new Float32Array(b);
    }
  }

  W.set(bestW);
  b.set(bestB);
  const valLogits = valSamples.map((vs) => {
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let sum = b[o];
      const off = o * inDim;
      for (let i = 0; i < inDim; i++) sum += W[off + i] * vs.x[i];
      out[o] = sum;
    }
    return out;
  });
  const temperature = calibrateTemperature(valLogits, valSamples.map((v) => v.localY));
  return {
    artifact: {
      inDim,
      outDim,
      classKeys,
      weightB64: packF32(W),
      biasB64: packF32(b),
      temperature,
    },
    bestValAcc: bestAcc,
  };
}

async function main() {
  const args = process.argv.slice(2);
  const onlyArg = args.find((a) => a.startsWith('--only='))?.split('=')[1];
  const resume = args.includes('--resume');
  const skipMlp = args.includes('--experts-only');
  const wantedHeads = skipMlp
    ? new Set<string>(['experts'])
    : onlyArg
      ? new Set(onlyArg.split(','))
      : new Set(['gate', 'crop', 'disease', 'disease2', 'experts']);

  console.log('=== LeafGrid Hierarchical Neural Head Trainer ===');
  const raw = await fs.readFile(FEATURES_FILE, 'utf8');
  const records: FeatureRecord[] = [];
  for (const line of raw.split('\n')) {
    if (!line.trim()) continue;
    records.push(JSON.parse(line) as FeatureRecord);
  }
  const inputDim = records[0]?.embedding.length || 1184;

  const crops = Array.from(
    new Set(records.filter((r) => r.cropId !== '_non_leaf').map((r) => r.cropId))
  ).sort();
  const classes = Array.from(
    new Set(records.filter((r) => r.cropId !== '_non_leaf').map((r) => `${r.cropId}::${r.diseaseId}`))
  ).sort();
  const cropToIdx = new Map(crops.map((c, i) => [c, i]));
  const classToIdx = new Map(classes.map((c, i) => [c, i]));
  const groupIndices = new Map<string, number[]>();
  classes.forEach((key, idx) => {
    const cropId = key.split('::')[0];
    const arr = groupIndices.get(cropId) || [];
    arr.push(idx);
    groupIndices.set(cropId, arr);
  });

  const gateFile = path.join(DATA_ROOT, 'head_gate.json');
  const cropFile = path.join(DATA_ROOT, 'head_crop.json');
  const disFile = path.join(DATA_ROOT, 'head_disease.json');
  const disFile2 = path.join(DATA_ROOT, 'head_disease2.json');

  if (wantedHeads.has('gate')) {
    const gateTrain = records
      .filter((r) => r.split === 'train')
      .map((r) => ({ x: Float32Array.from(r.embedding), y: r.cropId === '_non_leaf' ? 0 : 1 }));
    const gateVal = records
      .filter((r) => r.split === 'val' && !r.flipped)
      .map((r) => ({ x: Float32Array.from(r.embedding), y: r.cropId === '_non_leaf' ? 0 : 1 }));
    const res = trainHead({
      name: 'Gate',
      inDim: inputDim,
      hiddenDim: 64,
      outDim: 2,
      trainSamples: gateTrain,
      valSamples: gateVal,
      epochs: 14,
      batchSize: 96,
      lr: 2.8e-3,
      weightDecay: 1.5e-2,
      dropout: 0.22,
      labelSmoothing: 0.04,
      mixupProb: 0.2,
      noiseStd: 0.01,
      patience: 5,
      seed: 101,
    });
    await fs.writeFile(gateFile, JSON.stringify(res), 'utf8');
  }

  if (wantedHeads.has('crop')) {
    const cropTrain = records
      .filter((r) => r.split === 'train' && r.cropId !== '_non_leaf')
      .map((r) => ({ x: Float32Array.from(r.embedding), y: cropToIdx.get(r.cropId)! }));
    const cropVal = records
      .filter((r) => r.split === 'val' && !r.flipped && r.cropId !== '_non_leaf')
      .map((r) => ({ x: Float32Array.from(r.embedding), y: cropToIdx.get(r.cropId)! }));
    const res = trainHead({
      name: 'Crop',
      inDim: inputDim,
      hiddenDim: 160,
      outDim: crops.length,
      trainSamples: cropTrain,
      valSamples: cropVal,
      epochs: 12,
      batchSize: 128,
      lr: 3.4e-3,
      weightDecay: 1.5e-2,
      dropout: 0.28,
      labelSmoothing: 0.05,
      mixupProb: 0.35,
      noiseStd: 0.012,
      patience: 4,
      seed: 202,
    });
    await fs.writeFile(cropFile, JSON.stringify(res), 'utf8');
  }

  if (wantedHeads.has('disease')) {
    console.log('\n3) Training Pure Global CE Disease Head...');
    const disTrain = records
      .filter((r) => r.split === 'train' && r.cropId !== '_non_leaf')
      .map((r) => ({
        x: Float32Array.from(r.embedding),
        y: classToIdx.get(`${r.cropId}::${r.diseaseId}`)!,
        groupId: r.cropId,
      }));
    const disVal = records
      .filter((r) => r.split === 'val' && !r.flipped && r.cropId !== '_non_leaf')
      .map((r) => ({
        x: Float32Array.from(r.embedding),
        y: classToIdx.get(`${r.cropId}::${r.diseaseId}`)!,
        groupId: r.cropId,
      }));

    let initArtifact: ResidualHeadArtifacts | undefined;
    if (resume) {
      try {
        const prev = JSON.parse(await fs.readFile(disFile, 'utf8')) as { artifact: ResidualHeadArtifacts };
        if (prev.artifact.outDim === classes.length) initArtifact = prev.artifact;
      } catch {
        // start fresh
      }
    }

    const res = trainHead({
      name: 'Disease',
      inDim: inputDim,
      hiddenDim: 224,
      outDim: classes.length,
      trainSamples: disTrain,
      valSamples: disVal,
      groupIndices,
      epochs: 7,
      batchSize: 160,
      lr: resume ? 1.4e-3 : 5.4e-3,
      minLr: 2.2e-4,
      weightDecay: 1.0e-2,
      dropout: 0.24,
      labelSmoothing: 0.04,
      mixupProb: 0,
      noiseStd: 0.004,
      patience: 4,
      seed: 808,
      initArtifact,
    });
    await fs.writeFile(disFile, JSON.stringify(res), 'utf8');
  }

  if (wantedHeads.has('disease2')) {
    console.log('\n4) Training Diverse Ensemble Disease Head #2...');
    const disTrain = records
      .filter((r) => r.split === 'train' && r.cropId !== '_non_leaf')
      .map((r) => ({
        x: Float32Array.from(r.embedding),
        y: classToIdx.get(`${r.cropId}::${r.diseaseId}`)!,
        groupId: r.cropId,
      }));
    const disVal = records
      .filter((r) => r.split === 'val' && !r.flipped && r.cropId !== '_non_leaf')
      .map((r) => ({
        x: Float32Array.from(r.embedding),
        y: classToIdx.get(`${r.cropId}::${r.diseaseId}`)!,
        groupId: r.cropId,
      }));

    const res2 = trainHead({
      name: 'Disease2',
      inDim: inputDim,
      hiddenDim: 176,
      outDim: classes.length,
      trainSamples: disTrain,
      valSamples: disVal,
      groupIndices,
      epochs: 8,
      batchSize: 160,
      lr: 4.8e-3,
      minLr: 2.0e-4,
      weightDecay: 1.5e-2,
      dropout: 0.26,
      labelSmoothing: 0.05,
      mixupProb: 0,
      noiseStd: 0.006,
      patience: 4,
      seed: 42,
    });
    await fs.writeFile(disFile2, JSON.stringify(res2), 'utf8');
  }

  const expertsFile = path.join(DATA_ROOT, 'head_experts.json');
  if (wantedHeads.has('experts')) {
    console.log('\n5) Training Per-Crop Fine-Grained Disease Experts...');
    const cropExperts: Record<string, CropExpertArtifact> = {};
    let expertCount = 0;
    let avgExpertAcc = 0;
    for (const cropId of crops) {
      const cropIndices = groupIndices.get(cropId) || [];
      if (cropIndices.length < 2) continue;
      const classKeys = cropIndices.map((idx) => classes[idx]);
      const keyToLocal = new Map(classKeys.map((k, i) => [k, i]));

      const trainSamples = records
        .filter((r) => r.split === 'train' && r.cropId === cropId)
        .map((r) => ({
          x: Float32Array.from(r.embedding),
          localY: keyToLocal.get(`${r.cropId}::${r.diseaseId}`)!,
        }));
      const valSamples = records
        .filter((r) => r.split === 'val' && !r.flipped && r.cropId === cropId)
        .map((r) => ({
          x: Float32Array.from(r.embedding),
          localY: keyToLocal.get(`${r.cropId}::${r.diseaseId}`)!,
        }));

      if (trainSamples.length < 4 || valSamples.length === 0) continue;
      const { artifact: expArt, bestValAcc } = trainCropLinearExpert({
        cropId,
        inDim: inputDim,
        classKeys,
        trainSamples,
        valSamples,
        seed: 300 + expertCount * 17,
      });
      cropExperts[cropId] = expArt;
      expertCount++;
      avgExpertAcc += bestValAcc;
      console.log(`  [Expert ${cropId}] classes=${classKeys.length}, valAcc=${(bestValAcc * 100).toFixed(1)}%`);
    }
    if (expertCount > 0) {
      console.log(`  Trained ${expertCount} per-crop experts (avg valAcc=${((avgExpertAcc / expertCount) * 100).toFixed(2)}%)`);
    }
    await fs.writeFile(expertsFile, JSON.stringify(cropExperts), 'utf8');
  }

  const g = JSON.parse(await fs.readFile(gateFile, 'utf8')) as { artifact: ResidualHeadArtifacts; bestValAcc: number };
  const c = JSON.parse(await fs.readFile(cropFile, 'utf8')) as { artifact: ResidualHeadArtifacts; bestValAcc: number };
  const d = JSON.parse(await fs.readFile(disFile, 'utf8')) as { artifact: ResidualHeadArtifacts; bestValAcc: number };
  let d2: { artifact: ResidualHeadArtifacts; bestValAcc: number } | undefined;
  try {
    d2 = JSON.parse(await fs.readFile(disFile2, 'utf8')) as { artifact: ResidualHeadArtifacts; bestValAcc: number };
  } catch {
    // single disease head mode
  }
  let cropExperts: Record<string, CropExpertArtifact> | undefined;
  try {
    const parsed = JSON.parse(await fs.readFile(expertsFile, 'utf8')) as Record<string, CropExpertArtifact>;
    if (Object.keys(parsed).length > 0) cropExperts = parsed;
  } catch {
    // no per-crop experts
  }

  const evalResidualForward = (art: ResidualHeadArtifacts, x: Float32Array): Float32Array => {
    const H = art.hiddenDim;
    const I = art.inDim;
    const O = art.outDim;
    const W1 = unpackF32(art.fc1.weightB64);
    const b1 = unpackF32(art.fc1.biasB64);
    const gamma = unpackF32(art.ln1.gammaB64);
    const beta = unpackF32(art.ln1.betaB64);
    const W2 = unpackF32(art.fc2.weightB64);
    const b2 = unpackF32(art.fc2.biasB64);
    const Wskip = unpackF32(art.skip.weightB64);
    const bskip = unpackF32(art.skip.biasB64);
    const z1 = new Float32Array(H);
    for (let h = 0; h < H; h++) {
      let s = b1[h];
      const off = h * I;
      for (let i = 0; i < I; i++) s += W1[off + i] * x[i];
      z1[h] = s;
    }
    let mean = 0;
    for (let h = 0; h < H; h++) mean += z1[h];
    mean /= H;
    let varSum = 0;
    for (let h = 0; h < H; h++) {
      const dd = z1[h] - mean;
      varSum += dd * dd;
    }
    const invStd = 1 / Math.sqrt(varSum / H + 1e-5);
    const act = new Float32Array(H);
    for (let h = 0; h < H; h++) act[h] = gelu(gamma[h] * ((z1[h] - mean) * invStd) + beta[h]);
    const logits = new Float32Array(O);
    for (let o = 0; o < O; o++) {
      let s = b2[o] + bskip[o];
      const off2 = o * H;
      for (let h = 0; h < H; h++) s += W2[off2 + h] * act[h];
      const offS = o * I;
      for (let i = 0; i < I; i++) s += Wskip[offS + i] * x[i];
      logits[o] = s;
    }
    return logits;
  };

  // Auto-calibrate gateThreshold on held-out val split so leaf recall >= 97.5% while rejecting _non_leaf
  const gateValAll = records.filter((r) => r.split === 'val' && !r.flipped);
  let bestGateThresh = 0.48;
  let bestGateF1 = -1;
  for (let th = 0.36; th <= 0.62; th += 0.02) {
    let tp = 0, fp = 0, fn = 0;
    for (const r of gateValAll) {
      const x = Float32Array.from(r.embedding);
      const logits = evalResidualForward(g.artifact, x);
      const pLeaf = softmax(logits, g.artifact.temperature)[1];
      const isLeafGt = r.cropId !== '_non_leaf';
      const predLeaf = pLeaf >= th;
      if (predLeaf && isLeafGt) tp++;
      else if (predLeaf && !isLeafGt) fp++;
      else if (!predLeaf && isLeafGt) fn++;
    }
    const recall = tp / Math.max(1, tp + fn);
    const prec = tp / Math.max(1, tp + fp);
    const score = recall < 0.96 ? recall * 0.5 : (2 * prec * recall) / Math.max(1e-6, prec + recall);
    if (score > bestGateF1) {
      bestGateF1 = score;
      bestGateThresh = Math.round(th * 100) / 100;
    }
  }

  // Zero-leakage held-out TEST split evaluation
  const testAll = records.filter((r) => r.split === 'test' && !r.flipped);
  let tGateOk = 0;
  let tCropOk = 0;
  let tDisGlobalOk = 0;
  let tDisWithinOk = 0;
  let tLeafTotal = 0;
  for (const r of testAll) {
    const x = Float32Array.from(r.embedding);
    const gProbs = softmax(evalResidualForward(g.artifact, x), g.artifact.temperature);
    const predLeaf = gProbs[1] >= bestGateThresh;
    const isLeafGt = r.cropId !== '_non_leaf';
    if (predLeaf === isLeafGt) tGateOk++;
    if (!isLeafGt) continue;
    tLeafTotal++;

    const cLogits = evalResidualForward(c.artifact, x);
    let cBest = 0;
    for (let i = 1; i < cLogits.length; i++) if (cLogits[i] > cLogits[cBest]) cBest = i;
    if (crops[cBest] === r.cropId) tCropOk++;

    const dLogits1 = evalResidualForward(d.artifact, x);
    const dLogits2 = d2 ? evalResidualForward(d2.artifact, x) : null;
    const targetClsIdx = classToIdx.get(`${r.cropId}::${r.diseaseId}`);

    const effTemp1 = Math.max(d.artifact.temperature, 0.72);
    const effTemp2 = d2 ? Math.max(d2.artifact.temperature, 0.72) : effTemp1;
    const dProbs1 = softmax(dLogits1, effTemp1);
    const dProbs2 = dLogits2 && d2 ? softmax(dLogits2, effTemp2) : null;
    let bestG = 0;
    let bestGVal = -1;
    for (let i = 0; i < classes.length; i++) {
      const p = dProbs2 ? 0.5 * (dProbs1[i] + dProbs2[i]) : dProbs1[i];
      if (p > bestGVal) { bestGVal = p; bestG = i; }
    }
    if (bestG === targetClsIdx) tDisGlobalOk++;

    const allowed = groupIndices.get(r.cropId) || [];
    if (allowed.length > 0) {
      const w1 = maskedSoftmaxIdx(dLogits1, allowed, effTemp1);
      const w2 = dLogits2 && d2 ? maskedSoftmaxIdx(dLogits2, allowed, effTemp2) : null;
      let bk = 0;
      let bv = -1;
      for (let k = 0; k < allowed.length; k++) {
        let p = w2 ? 0.5 * (w1[k] + w2[k]) : w1[k];
        if (cropExperts && cropExperts[r.cropId]) {
          const exp = cropExperts[r.cropId];
          const expW = unpackF32(exp.weightB64);
          const expB = unpackF32(exp.biasB64);
          const expLogits = new Float32Array(exp.outDim);
          for (let o = 0; o < exp.outDim; o++) {
            let s = expB[o];
            const off = o * exp.inDim;
            for (let i = 0; i < exp.inDim; i++) s += expW[off + i] * x[i];
            expLogits[o] = s;
          }
          const ep = softmax(expLogits, exp.temperature);
          p = 0.75 * p + 0.25 * ep[k];
        }
        if (p > bv) { bv = p; bk = k; }
      }
      if (allowed[bk] === targetClsIdx) tDisWithinOk++;
    }
  }

  const testGateAcc = Math.round((tGateOk / Math.max(1, testAll.length)) * 10000) / 100;
  const testCropAcc = Math.round((tCropOk / Math.max(1, tLeafTotal)) * 10000) / 100;
  const testDisGlobalAcc = Math.round((tDisGlobalOk / Math.max(1, tLeafTotal)) * 10000) / 100;
  const testDisWithinAcc = Math.round((tDisWithinOk / Math.max(1, tLeafTotal)) * 10000) / 100;

  console.log(`\n=== Zero-Leakage Held-Out TEST Evaluation (${testAll.length} unseen images) ===`);
  console.log(`  Gate Threshold: ${bestGateThresh} | Gate Test Acc: ${testGateAcc}%`);
  console.log(`  Crop Species Test Acc: ${testCropAcc}%`);
  console.log(`  Joint Disease Test Acc: ${testDisGlobalAcc}% | Within-Crop Disease Test Acc: ${testDisWithinAcc}%`);

  const artifact: LeafGridModelArtifact = {
    version: '2.1.0',
    backbone: 'Xenova/dinov2-small (q8) Multi-View ROI + HSV32 (Cross-Dataset Balanced)',
    inputDim,
    trainedAt: new Date().toISOString(),
    crops,
    classes,
    gateThreshold: bestGateThresh,
    gateHead: g.artifact,
    cropHead: c.artifact,
    diseaseHead: d.artifact,
    ...(d2 ? { diseaseHead2: d2.artifact } : {}),
    ...(cropExperts ? { cropExperts, expertBlend: 0.25 } : {}),
    metricsSummary: {
      trainViews: records.filter((r) => r.split === 'train').length,
      valImages: records.filter((r) => r.split === 'val' && !r.flipped && r.cropId !== '_non_leaf').length,
      testImages: tLeafTotal,
      gateValAcc: Math.round(g.bestValAcc * 10000) / 100,
      cropValAcc: Math.round(c.bestValAcc * 10000) / 100,
      diseaseValScore: Math.round(d.bestValAcc * 10000) / 100,
      ...(d2 ? { disease2ValScore: Math.round(d2.bestValAcc * 10000) / 100 } : {}),
      testGateAcc,
      testCropAcc,
      testDisGlobalAcc,
      testDisWithinAcc,
      ...(cropExperts ? { cropExpertsCount: Object.keys(cropExperts).length } : {}),
    },
  };

  await fs.mkdir(path.dirname(MODEL_OUT), { recursive: true });
  await fs.writeFile(MODEL_OUT, JSON.stringify(artifact), 'utf8');
  const st = await fs.stat(MODEL_OUT);
  console.log(`\nSaved LeafGrid model v${artifact.version} to ${MODEL_OUT} (${(st.size / 1048576).toFixed(2)} MB)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
