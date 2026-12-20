import test from 'node:test';
import assert from 'node:assert/strict';
import {
  addDaysIso,
  calculateSprayMix,
  isSprayableChemicalAction,
  landAreaToHectares,
  parseDosageRateString,
} from './sprayCalculator';

test('parseDosageRateString extracts single values, ranges, and units accurately', () => {
  assert.deepEqual(parseDosageRateString('2.5 g/L'), { dosePerLiter: 2.5, unit: 'g' });
  assert.deepEqual(parseDosageRateString('1.5–2.5 mL/L'), { dosePerLiter: 2, unit: 'mL' });
  assert.deepEqual(parseDosageRateString('1-2 ml per liter'), { dosePerLiter: 1.5, unit: 'mL' });
  assert.deepEqual(parseDosageRateString('label rate'), { dosePerLiter: 2, unit: 'g' });
});

test('landAreaToHectares converts acre, ha, and bigha cleanly', () => {
  assert.equal(landAreaToHectares(2, 'ha'), 2);
  assert.ok(Math.abs(landAreaToHectares(1, 'acre') - 0.404686) < 1e-6);
  assert.ok(Math.abs(landAreaToHectares(1, 'bigha') - 0.133546) < 1e-6);
});

test('calculateSprayMix computes exact tanks, product totals, kg/L formatting, and PHI safe harvest date', () => {
  const res = calculateSprayMix({
    productName: 'Mancozeb 75% WP',
    dosePerLiter: 2.5,
    doseUnit: 'g',
    tankSizeLiters: 16,
    sprayVolumeLitersPerHa: 500,
    areaValue: 2,
    landUnit: 'ha',
    phiDays: 14,
    applicationDateIso: '2026-12-01',
  });

  assert.equal(res.areaHa, 2);
  assert.equal(res.totalWaterLiters, 1000);
  assert.equal(res.fullTanks, 62);
  assert.equal(res.partialTankLiters, 8);
  assert.equal(res.productPerFullTank, 40);
  assert.equal(res.productPerPartialTank, 20);
  assert.equal(res.totalProductAmount, 2500);
  assert.equal(res.totalProductDisplay, '2.50 kg');
  assert.equal(res.safeHarvestDateIso, '2026-12-15');
  assert.equal(res.safetyChecklist.length, 4);
});

test('addDaysIso rolls cleanly across month and year boundaries', () => {
  assert.equal(addDaysIso('2026-12-25', 10), '2027-01-04');
  assert.equal(addDaysIso('2026-02-27', 3), '2026-03-02');
  assert.equal(addDaysIso('invalid', 7), null);
});

test('isSprayableChemicalAction hides tank-mix CTA for healthy/no-spray advisories', () => {
  assert.equal(isSprayableChemicalAction('No synthetic fungicide or insecticide required'), false);
  assert.equal(isSprayableChemicalAction('No chemical spray needed'), false);
  assert.equal(isSprayableChemicalAction('None'), false);
  assert.equal(isSprayableChemicalAction('Mancozeb 75% WP'), true);
  assert.equal(isSprayableChemicalAction('Copper oxychloride 50% WP'), true);
});
