export type SprayUnit = 'g' | 'mL';
export type LandUnit = 'acre' | 'ha' | 'bigha';

export interface SprayMixInput {
  productName: string;
  dosePerLiter: number;
  doseUnit: SprayUnit;
  tankSizeLiters: number;
  sprayVolumeLitersPerHa: number;
  areaValue: number;
  landUnit: LandUnit;
  phiDays: number;
  applicationDateIso?: string;
}

export interface SprayMixResult {
  productName: string;
  areaHa: number;
  totalWaterLiters: number;
  tankSizeLiters: number;
  exactTanks: number;
  fullTanks: number;
  partialTankLiters: number;
  productPerFullTank: number;
  productPerPartialTank: number;
  totalProductAmount: number;
  doseUnit: SprayUnit;
  totalProductDisplay: string;
  perTankDisplay: string;
  phiDays: number;
  safeHarvestDateIso: string | null;
  safetyChecklist: string[];
}

export function landAreaToHectares(areaValue: number, unit: LandUnit): number {
  const safe = Number.isFinite(areaValue) && areaValue > 0 ? areaValue : 1;
  if (unit === 'ha') return safe;
  if (unit === 'acre') return safe * 0.404686;
  // Standard South Asian bigha (33 decimal = 0.33 acre)
  return safe * 0.133546;
}

export function parseDosageRateString(raw: string): {
  dosePerLiter: number;
  unit: SprayUnit;
} {
  const text = String(raw || '').trim();
  const unit: SprayUnit = /\bml\b/i.test(text) ? 'mL' : 'g';
  // Extract first number or midpoint of a range like "1.5–2.0 g/L" or "2-3 mL/L"
  const rangeMatch = text.match(/(\d+(?:\.\d+)?)\s*[–\-to]+\s*(\d+(?:\.\d+)?)/i);
  if (rangeMatch) {
    const lo = Number(rangeMatch[1]);
    const hi = Number(rangeMatch[2]);
    if (Number.isFinite(lo) && Number.isFinite(hi) && hi >= lo) {
      return { dosePerLiter: Number(((lo + hi) / 2).toFixed(2)), unit };
    }
  }
  const singleMatch = text.match(/(\d+(?:\.\d+)?)/);
  if (singleMatch) {
    const val = Number(singleMatch[1]);
    if (Number.isFinite(val) && val > 0) {
      return { dosePerLiter: val, unit };
    }
  }
  return { dosePerLiter: 2, unit };
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function formatTotalAmount(amount: number, unit: SprayUnit): string {
  if (amount >= 1000) {
    return `${(amount / 1000).toFixed(2)} ${unit === 'g' ? 'kg' : 'L'}`;
  }
  return `${round1(amount)} ${unit}`;
}

export function addDaysIso(startIso: string, days: number): string | null {
  if (!Number.isFinite(days) || days < 0) return null;
  const match = startIso.match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!match) return null;
  const dt = new Date(Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3])));
  if (Number.isNaN(dt.getTime())) return null;
  dt.setUTCDate(dt.getUTCDate() + Math.round(days));
  return dt.toISOString().slice(0, 10);
}

export function calculateSprayMix(input: SprayMixInput): SprayMixResult {
  const safeDose = Math.max(0.05, Number(input.dosePerLiter) || 2);
  const safeTank = Math.max(1, Math.min(2000, Number(input.tankSizeLiters) || 16));
  const safeVolumePerHa = Math.max(50, Math.min(2000, Number(input.sprayVolumeLitersPerHa) || 400));
  const areaHa = landAreaToHectares(input.areaValue, input.landUnit);

  const totalWaterLiters = round1(areaHa * safeVolumePerHa);
  const exactTanks = totalWaterLiters / safeTank;
  const fullTanks = Math.floor(exactTanks + 1e-9);
  const remainderRaw = totalWaterLiters - fullTanks * safeTank;
  const partialTankLiters = remainderRaw >= 0.25 ? round1(remainderRaw) : 0;

  const productPerFullTank = round1(safeTank * safeDose);
  const productPerPartialTank = round1(partialTankLiters * safeDose);
  const totalProductAmount = round1(totalWaterLiters * safeDose);

  const phiDays = Math.max(0, Math.round(Number(input.phiDays) || 0));
  const baseDate = input.applicationDateIso || new Date().toISOString().slice(0, 10);
  const safeHarvestDateIso = phiDays > 0 ? addDaysIso(baseDate, phiDays) : baseDate;

  const isCopper = /copper|bordeaux/i.test(input.productName);
  const safetyChecklist = [
    'Spray in calm early morning or late afternoon (wind under 12 km/h, no rain forecast for 4+ hours).',
    'Pre-mix measured product in a small bucket of clean water before filling the sprayer tank.',
    'Wear gloves, mask, and eye protection; wash sprayer thoroughly with clean water away from ponds.',
    isCopper
      ? 'Do not tank-mix copper fungicides with strongly acidic or foliar calcium/urea sprays.'
      : 'Rotate chemical FRAC/IRAC groups between consecutive sprays to prevent pathogen resistance.',
  ];

  return {
    productName: input.productName.trim() || 'Selected crop protection product',
    areaHa: Number(areaHa.toFixed(2)),
    totalWaterLiters,
    tankSizeLiters: safeTank,
    exactTanks: round1(exactTanks),
    fullTanks,
    partialTankLiters,
    productPerFullTank,
    productPerPartialTank,
    totalProductAmount,
    doseUnit: input.doseUnit,
    totalProductDisplay: formatTotalAmount(totalProductAmount, input.doseUnit),
    perTankDisplay: `${productPerFullTank} ${input.doseUnit} per ${safeTank} L tank`,
    phiDays,
    safeHarvestDateIso,
    safetyChecklist,
  };
}

export function isSprayableChemicalAction(activeIngredient: string): boolean {
  const text = String(activeIngredient || '').trim().toLowerCase();
  if (!text) return false;
  if (
    /^no\b/.test(text) ||
    /no synthetic|no chemical|not required|no spray|none required|none needed/.test(text) ||
    text === 'none' ||
    text === 'n/a'
  ) {
    return false;
  }
  return true;
}

export interface SprayPresetPrefill {
  productName: string;
  dosePerLiter: number;
  doseUnit: SprayUnit;
  phiDays: number;
  cropLabel?: string;
}
