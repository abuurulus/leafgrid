import test from 'node:test';
import assert from 'node:assert/strict';
import { CROPS } from './taxonomy';
import { calculateFertilizerPlan, getCropFertilityProfile, getTreatmentPlan } from './treatments';

test('getTreatmentPlan returns complete clinical protocols across all 37 taxonomy crops and disease classes', () => {
  assert.equal(CROPS.length, 37, 'Expected 37 crops in taxonomy');

  let totalClasses = 0;
  for (const crop of CROPS) {
    for (const dis of crop.classes) {
      totalClasses++;
      const plan = getTreatmentPlan(crop.id, dis.id);
      assert.ok(plan.summary.length > 15, `Missing summary for ${crop.id}/${dis.id}`);
      assert.ok(plan.symptoms.length >= 1, `Missing symptoms for ${crop.id}/${dis.id}`);
      assert.ok(plan.organicControl.length >= 1, `Missing organic control for ${crop.id}/${dis.id}`);
      assert.ok(plan.chemicalControl.length >= 1, `Missing chemical control for ${crop.id}/${dis.id}`);
      assert.ok(plan.prevention.length >= 1, `Missing prevention for ${crop.id}/${dis.id}`);
      assert.ok(plan.favorableWeather.length > 10, `Missing weather note for ${crop.id}/${dis.id}`);
      for (const chem of plan.chemicalControl) {
        assert.ok(chem.activeIngredient.length > 0);
        assert.ok(chem.dosagePerLiter.length > 0);
        assert.ok(chem.phiDays >= 0);
      }
    }
  }
  assert.equal(totalClasses, 242, 'Expected 242 leaf disease classes across all 37 crops');
});

test('getTreatmentPlan distinguishes healthy, specific overrides, bacterial, viral, pest, and abiotic classes', () => {
  const healthy = getTreatmentPlan('rice', 'healthy');
  assert.match(healthy.summary, /vigorous and healthy/i);
  assert.match(healthy.chemicalControl[0].activeIngredient, /No synthetic fungicide/i);
  assert.equal(healthy.chemicalControl[0].phiDays, 0);

  const riceBlast = getTreatmentPlan('rice', 'blast');
  assert.match(riceBlast.chemicalControl[0].activeIngredient, /Tricyclazole/i);
  assert.ok(riceBlast.symptoms.some((s) => /diamond|spindle/i.test(s)));

  const lateBlight = getTreatmentPlan('tomato', 'late_blight');
  assert.match(lateBlight.summary, /oomycete/i);
  assert.ok(lateBlight.chemicalControl.some((c) => /Cymoxanil|Mandipropamid|Metalaxyl/i.test(c.activeIngredient)));

  const blackSigatoka = getTreatmentPlan('banana', 'black_sigatoka');
  assert.match(blackSigatoka.chemicalControl[0].activeIngredient, /Propiconazole/i);

  const blb = getTreatmentPlan('rice', 'bacterial_leaf_blight');
  assert.match(blb.summary, /bacterial/i);

  const yvmv = getTreatmentPlan('okra', 'yellow_vein_mosaic_virus');
  assert.match(yvmv.summary, /Whitefly-transmitted/i);

  const viralGeneric = getTreatmentPlan('rice', 'tungro');
  assert.match(viralGeneric.summary, /Systemic plant virus/i);

  const pestPlan = getTreatmentPlan('rice', 'hispa');
  assert.match(pestPlan.summary, /Foliar pest damage/i);
});

test('calculateFertilizerPlan accurately converts area units and adjusts for soil N-P-K fertility levels', () => {
  const oneHa = calculateFertilizerPlan({
    cropId: 'rice',
    areaValue: 1,
    unit: 'ha',
    soilN: 'med',
    soilP: 'med',
    soilK: 'med',
  });
  assert.equal(oneHa.areaHa, 1);
  assert.equal(oneHa.nRequiredKg, 120);
  assert.equal(oneHa.pRequiredKg, 60);
  assert.equal(oneHa.kRequiredKg, 40);
  assert.ok(oneHa.dapKg > 125 && oneHa.dapKg < 135); // 60 / 0.46 ≈ 130.4
  assert.ok(oneHa.ureaKg > 200 && oneHa.ureaKg < 220); // (120 - 130.4*0.18)/0.46 ≈ 209.8
  assert.ok(oneHa.mopKg > 64 && oneHa.mopKg < 68); // 40 / 0.6 ≈ 66.7
  assert.ok(oneHa.splits.length >= 2);

  const oneAcreLow = calculateFertilizerPlan({
    cropId: 'rice',
    areaValue: 1,
    unit: 'acre',
    soilN: 'low',
    soilP: 'low',
    soilK: 'low',
  });
  const oneAcreHigh = calculateFertilizerPlan({
    cropId: 'rice',
    areaValue: 1,
    unit: 'acre',
    soilN: 'high',
    soilP: 'high',
    soilK: 'high',
  });
  assert.equal(oneAcreLow.areaHa, 0.405);
  assert.ok(oneAcreLow.ureaKg > oneAcreHigh.ureaKg);
  assert.ok(oneAcreLow.dapKg > oneAcreHigh.dapKg);
  assert.ok(oneAcreLow.mopKg > oneAcreHigh.mopKg);

  const bighaPlan = calculateFertilizerPlan({
    cropId: 'potato',
    areaValue: 2,
    unit: 'bigha',
    soilN: 'med',
    soilP: 'med',
    soilK: 'med',
  });
  assert.equal(bighaPlan.areaHa, 0.268);
  assert.ok(bighaPlan.dapBags50kg >= 0);
  assert.ok(bighaPlan.ureaBags50kg >= 0);
  assert.ok(bighaPlan.mopBags50kg >= 0);

  // Every crop in taxonomy must produce a valid fertility profile
  for (const crop of CROPS) {
    const prof = getCropFertilityProfile(crop.id);
    assert.ok(prof.nKgPerHa > 0 && prof.pKgPerHa > 0 && prof.kKgPerHa > 0);
    assert.ok(prof.splits.length >= 1);
  }
});
