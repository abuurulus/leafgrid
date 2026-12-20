import { getCropById, getDiseaseById } from './taxonomy';

export interface ChemicalOption {
  activeIngredient: string;
  dosagePerLiter: string;
  phiDays: number;
  notes: string;
}

export interface TreatmentPlan {
  summary: string;
  symptoms: string[];
  organicControl: string[];
  chemicalControl: ChemicalOption[];
  prevention: string[];
  favorableWeather: string;
}

export interface CropFertilityProfile {
  cropId: string;
  nKgPerHa: number;
  pKgPerHa: number;
  kKgPerHa: number;
  splits: string[];
}

export interface FertilizerCalculation {
  cropId: string;
  cropLabel: string;
  areaHa: number;
  nRequiredKg: number;
  pRequiredKg: number;
  kRequiredKg: number;
  dapKg: number;
  ureaKg: number;
  mopKg: number;
  dapBags50kg: number;
  ureaBags50kg: number;
  mopBags50kg: number;
  splits: string[];
}

const CROP_FERTILITY_MAP: Record<string, CropFertilityProfile> = {
  rice: {
    cropId: 'rice',
    nKgPerHa: 120,
    pKgPerHa: 60,
    kKgPerHa: 40,
    splits: [
      'Basal (transplanting): 100% DAP + 50% MOP + 33% Urea',
      'Active Tillering (21 DAT): 33% Urea top-dressing',
      'Panicle Initiation (42 DAT): 34% Urea + 50% MOP',
    ],
  },
  wheat: {
    cropId: 'wheat',
    nKgPerHa: 120,
    pKgPerHa: 60,
    kKgPerHa: 40,
    splits: [
      'Basal (sowing): 100% DAP + 100% MOP + 50% Urea',
      'Crown Root Initiation (21 DAS): 25% Urea after first irrigation',
      'Tillering / Booting (45 DAS): 25% Urea',
    ],
  },
  maize: {
    cropId: 'maize',
    nKgPerHa: 150,
    pKgPerHa: 75,
    kKgPerHa: 60,
    splits: [
      'Basal (sowing): 100% DAP + 100% MOP + 33% Urea',
      'Knee-High Stage (V6): 33% Urea side-dress',
      'Tasseling Stage (VT): 34% Urea',
    ],
  },
  sugarcane: {
    cropId: 'sugarcane',
    nKgPerHa: 250,
    pKgPerHa: 115,
    kKgPerHa: 115,
    splits: [
      'Planting Basal: 100% DAP + 50% MOP + 25% Urea',
      '45 DAP (Tillering): 35% Urea',
      '90–120 DAP (Grand Growth & Earthing Up): 40% Urea + 50% MOP',
    ],
  },
  potato: {
    cropId: 'potato',
    nKgPerHa: 150,
    pKgPerHa: 100,
    kKgPerHa: 120,
    splits: [
      'Planting Furrow: 100% DAP + 100% MOP + 50% Urea',
      'Earthing Up (30 DAP): 50% Urea',
    ],
  },
  tomato: {
    cropId: 'tomato',
    nKgPerHa: 120,
    pKgPerHa: 80,
    kKgPerHa: 80,
    splits: [
      'Transplanting Basal: 100% DAP + 50% MOP + 33% Urea',
      'Flowering (25 DAT): 33% Urea',
      'Fruit Set (50 DAT): 34% Urea + 50% MOP',
    ],
  },
  chili: {
    cropId: 'chili',
    nKgPerHa: 110,
    pKgPerHa: 60,
    kKgPerHa: 60,
    splits: [
      'Transplanting Basal: 100% DAP + 50% MOP + 33% Urea',
      '30 DAT: 33% Urea top-dress',
      'First Picking (60 DAT): 34% Urea + 50% MOP',
    ],
  },
  eggplant: {
    cropId: 'eggplant',
    nKgPerHa: 120,
    pKgPerHa: 60,
    kKgPerHa: 50,
    splits: [
      'Transplanting Basal: 100% DAP + 100% MOP + 33% Urea',
      '30 DAT & 60 DAT: Split remaining 67% Urea',
    ],
  },
  banana: {
    cropId: 'banana',
    nKgPerHa: 220,
    pKgPerHa: 80,
    kKgPerHa: 280,
    splits: [
      '2 Months after planting: 33% Urea + 100% DAP + 25% MOP',
      '4 & 6 Months: 33% Urea + 35% MOP per round',
      'Shooting Stage (8 Months): 34% Urea + 40% MOP',
    ],
  },
  cotton: {
    cropId: 'cotton',
    nKgPerHa: 100,
    pKgPerHa: 50,
    kKgPerHa: 50,
    splits: [
      'Sowing Basal: 100% DAP + 50% MOP + 33% Urea',
      'Square Formation (35 DAS): 33% Urea',
      'Boll Development (65 DAS): 34% Urea + 50% MOP',
    ],
  },
  cabbage: {
    cropId: 'cabbage',
    nKgPerHa: 120,
    pKgPerHa: 60,
    kKgPerHa: 60,
    splits: [
      'Transplanting Basal: 100% DAP + 100% MOP + 50% Urea',
      'Head Initiation (30 DAT): 50% Urea',
    ],
  },
  cauliflower: {
    cropId: 'cauliflower',
    nKgPerHa: 120,
    pKgPerHa: 60,
    kKgPerHa: 60,
    splits: [
      'Transplanting Basal: 100% DAP + 100% MOP + 50% Urea',
      'Curd Initiation (30 DAT): 50% Urea (check Boron spray if hollow stem)',
    ],
  },
  okra: {
    cropId: 'okra',
    nKgPerHa: 100,
    pKgPerHa: 50,
    kKgPerHa: 50,
    splits: [
      'Sowing Basal: 100% DAP + 100% MOP + 50% Urea',
      'Flowering Start (30 DAS): 50% Urea top-dress',
    ],
  },
  mustard: {
    cropId: 'mustard',
    nKgPerHa: 90,
    pKgPerHa: 45,
    kKgPerHa: 35,
    splits: [
      'Sowing Basal: 100% DAP + 100% MOP + 50% Urea',
      'First Irrigation (30 DAS): 50% Urea',
    ],
  },
  groundnut: {
    cropId: 'groundnut',
    nKgPerHa: 25,
    pKgPerHa: 50,
    kKgPerHa: 45,
    splits: ['Sowing Basal: 100% DAP + 100% MOP + 100% Urea (Rhizobium fixes remainder N)'],
  },
  bean: {
    cropId: 'bean',
    nKgPerHa: 30,
    pKgPerHa: 60,
    kKgPerHa: 40,
    splits: ['Sowing Basal: 100% DAP + 100% MOP + 100% Urea'],
  },
  black_gram: {
    cropId: 'black_gram',
    nKgPerHa: 25,
    pKgPerHa: 50,
    kKgPerHa: 25,
    splits: ['Sowing Basal: 100% DAP + 100% MOP + starter Urea'],
  },
  yardlong_bean: {
    cropId: 'yardlong_bean',
    nKgPerHa: 35,
    pKgPerHa: 60,
    kKgPerHa: 50,
    splits: ['Sowing Basal: 100% DAP + 100% MOP + 50% Urea; remainder Urea at flowering'],
  },
  mango: {
    cropId: 'mango',
    nKgPerHa: 100,
    pKgPerHa: 50,
    kKgPerHa: 100,
    splits: [
      'Post-Harvest (June–July): 50% Urea + 100% DAP + 50% MOP in root basin',
      'Fruit Set / Marble Stage: 50% Urea + 50% MOP',
    ],
  },
  guava: {
    cropId: 'guava',
    nKgPerHa: 90,
    pKgPerHa: 45,
    kKgPerHa: 90,
    splits: [
      'Monsoon Flush (June): 50% Urea + 100% DAP + 50% MOP',
      'Winter Crop / Post-Set (October): 50% Urea + 50% MOP',
    ],
  },
  lemon: {
    cropId: 'lemon',
    nKgPerHa: 110,
    pKgPerHa: 55,
    kKgPerHa: 90,
    splits: [
      'Spring Flush (Feb): 40% Urea + 100% DAP + 50% MOP',
      'Monsoon & Post-Monsoon: Split 60% Urea + 50% MOP',
    ],
  },
  papaya: {
    cropId: 'papaya',
    nKgPerHa: 200,
    pKgPerHa: 200,
    kKgPerHa: 250,
    splits: [
      'Apply in 6 bi-monthly split rings around drip line starting 2 months after planting',
    ],
  },
};

export function getCropFertilityProfile(cropId: string): CropFertilityProfile {
  if (CROP_FERTILITY_MAP[cropId]) return CROP_FERTILITY_MAP[cropId];
  // Group defaults for remaining cucurbits, tree crops, root/fiber crops
  const crop = getCropById(cropId);
  if (crop?.lookAlikeGroup === 'Cucurbit Vine Leaves') {
    return {
      cropId,
      nKgPerHa: 100,
      pKgPerHa: 60,
      kKgPerHa: 60,
      splits: [
        'Pit/Bed Basal: 100% DAP + 50% MOP + 33% Urea',
        'Vining (25 DAS): 33% Urea',
        'Flowering / Fruit Set (45 DAS): 34% Urea + 50% MOP',
      ],
    };
  }
  if (crop?.family === 'Brassicaceae') {
    return {
      cropId,
      nKgPerHa: 80,
      pKgPerHa: 50,
      kKgPerHa: 50,
      splits: [
        'Sowing Basal: 100% DAP + 100% MOP + 50% Urea',
        'Top-Dress (25 DAS): 50% Urea',
      ],
    };
  }
  return {
    cropId,
    nKgPerHa: 90,
    pKgPerHa: 50,
    kKgPerHa: 50,
    splits: [
      'Basal Incorporation: 100% DAP + 50% MOP + 50% Urea',
      'Active Vegetative / Pre-Flowering (30 DAS): 50% Urea + 50% MOP',
    ],
  };
}

export function calculateFertilizerPlan(opts: {
  cropId: string;
  areaValue: number;
  unit: 'ha' | 'acre' | 'bigha';
  soilN: 'low' | 'med' | 'high';
  soilP: 'low' | 'med' | 'high';
  soilK: 'low' | 'med' | 'high';
}): FertilizerCalculation {
  const { cropId, areaValue, unit, soilN, soilP, soilK } = opts;
  const safeArea = Math.max(0.01, Number.isFinite(areaValue) ? areaValue : 1);
  const haFactor = unit === 'ha' ? 1 : unit === 'acre' ? 0.404686 : 0.1338; // Standard South Asian 33-decimal bigha ≈ 0.1338 ha
  const areaHa = Math.round(safeArea * haFactor * 1000) / 1000;

  const mult = (lvl: 'low' | 'med' | 'high') => (lvl === 'low' ? 1.15 : lvl === 'high' ? 0.78 : 1.0);
  const prof = getCropFertilityProfile(cropId);
  const crop = getCropById(cropId);

  const nRequiredKg = Math.round(prof.nKgPerHa * areaHa * mult(soilN) * 10) / 10;
  const pRequiredKg = Math.round(prof.pKgPerHa * areaHa * mult(soilP) * 10) / 10;
  const kRequiredKg = Math.round(prof.kKgPerHa * areaHa * mult(soilK) * 10) / 10;

  // DAP (18-46-0): supplies 46% P2O5 + 18% N; MOP (0-0-60): 60% K2O; Urea (46-0-0): 46% remaining N
  const dapKg = Math.round((pRequiredKg / 0.46) * 10) / 10;
  const nFromDap = dapKg * 0.18;
  const remainingN = Math.max(0, nRequiredKg - nFromDap);
  const ureaKg = Math.round((remainingN / 0.46) * 10) / 10;
  const mopKg = Math.round((kRequiredKg / 0.6) * 10) / 10;

  return {
    cropId,
    cropLabel: crop?.label || cropId,
    areaHa,
    nRequiredKg,
    pRequiredKg,
    kRequiredKg,
    dapKg,
    ureaKg,
    mopKg,
    dapBags50kg: Math.round((dapKg / 50) * 100) / 100,
    ureaBags50kg: Math.round((ureaKg / 50) * 100) / 100,
    mopBags50kg: Math.round((mopKg / 50) * 100) / 100,
    splits: prof.splits,
  };
}

const SPECIFIC_DISEASE_OVERRIDES: Record<string, Partial<TreatmentPlan>> = {
  blast: {
    summary: 'Fungal diamond-lesion leaf/neck blast controlled early via silicon balance, drainage, and systemic triazole/strobilurin sprays.',
    organicControl: [
      'Pseudomonas fluorescens @ 10 g/L foliar spray at initial spindle-spot sighting.',
      'Avoid excess nitrogen top-dressing during active fog or dew weeks.',
      'Apply potassium silicate / rice-husk ash soil amendment to stiffen leaf epidermis.',
    ],
    chemicalControl: [
      { activeIngredient: 'Tricyclazole 75% WP', dosagePerLiter: '0.6 g / L water', phiDays: 21, notes: 'Targeted systemic rice blast protectant; cover upper canopy evenly.' },
      { activeIngredient: 'Azoxystrobin 18.2% + Difenoconazole 11.4% SC', dosagePerLiter: '1.0 mL / L water', phiDays: 21, notes: 'Rotate FRAC modes on panicle neck risk.' },
    ],
    prevention: [
      'Treat seed with Tricyclazole or carbendazim-free Trichoderma slurry before nursery sowing.',
      'Maintain split N dosing instead of heavy single urea dumps.',
      'Remove collateral grass weed hosts along paddy bunds.',
    ],
    favorableWeather: 'Cool nights (20–24°C), heavy morning dew > 9 h, and overcast RH > 90%.',
  },
  bacterial_leaf_blight: {
    summary: 'Vascular bacterial ooze pathogen spreading rapidly via rain splash and irrigation water; antibiotics and copper suppress secondary spread.',
    organicControl: [
      'Drain standing paddy water briefly to lower humidity at the collar.',
      'Spray Bacillus subtilis or Pseudomonas fluorescens @ 5–10 g/L in dry evening air.',
      'Top-dress extra Potash (MOP) to strengthen vascular walls and halt nitrogen top-ups immediately.',
    ],
    chemicalControl: [
      { activeIngredient: 'Copper Oxychloride 50% WP', dosagePerLiter: '2.5 g / L water', phiDays: 7, notes: 'Contact bactericide barrier; apply before rain.' },
      { activeIngredient: 'Streptomycin Sulfate 90% + Tetracycline 10% (Agrimycin) + Copper', dosagePerLiter: '0.1 g + 2.0 g / L water', phiDays: 14, notes: 'Follow local antibiotic agricultural regulations strictly; rotate immediately.' },
    ],
    prevention: [
      'Avoid clipping seedling leaf tips when transplanting.',
      'Never transfer irrigation water downstream from an infected plot.',
      'Grow resistant rice varieties in lowland flood-prone blocks.',
    ],
    favorableWeather: 'Warm rainy monsoon gusts (25–34°C), flooding, and driving wind.',
  },
  sheath_blight: {
    summary: 'Soil-borne sclerotial fungus thriving in dense shaded lower canopies; requires deep canopy spray penetration.',
    organicControl: [
      'Trichoderma viride / harzianum @ 10 g/L directed onto lower sheaths and soil waterline.',
      'Alternate wetting & drying (AWD) irrigation instead of continuous deep flooding.',
    ],
    chemicalControl: [
      { activeIngredient: 'Hexaconazole 5% EC', dosagePerLiter: '2.0 mL / L water', phiDays: 21, notes: 'Direct spray nozzle downward into basal sheath zone.' },
      { activeIngredient: 'Azoxystrobin 11% + Tebuconazole 18.3% SC', dosagePerLiter: '1.5 mL / L water', phiDays: 21, notes: 'Stops upward climbing toward flag leaf.' },
    ],
    prevention: [
      'Use wider hill spacing (20 × 20 cm) for lower-canopy ventilation.',
      'Skim floating sclerotia off flooded fields before puddling.',
    ],
    favorableWeather: 'Hot humid stagnant canopy (> 28°C & RH > 92%).',
  },
  brown_spot: {
    summary: 'Stress-linked Bipolaris leaf spot often triggered by potassium/zinc deficiency and drought stress.',
    organicControl: [
      'Foliar spray 2% Urea + 0.5% Zinc Sulfate + Potash correction if soil is starved.',
      'Pseudomonas fluorescens @ 10 g/L bio-fungicide spray.',
    ],
    chemicalControl: [
      { activeIngredient: 'Mancozeb 75% WP', dosagePerLiter: '2.0 g / L water', phiDays: 14, notes: 'Broad-spectrum protectant.' },
      { activeIngredient: 'Propiconazole 25% EC', dosagePerLiter: '1.0 mL / L water', phiDays: 21, notes: 'Systemic control during booting if spots multiply.' },
    ],
    prevention: [
      'Fix soil K, Silicon, and Zinc deficiencies before tillering.',
      'Hot-water seed soak (53°C for 10 min) or bio-priming.',
    ],
    favorableWeather: 'Warm moist nights (25–30°C) coupled with nutrient-poor dry spells.',
  },
  late_blight: {
    summary: 'Fast-moving oomycete blight capable of defoliating potato/tomato blocks within days during cool wet fog.',
    organicControl: [
      'Copper Hydroxide or Copper Oxychloride @ 2.5 g/L preventative cover before forecast rain.',
      'Prune and bury (do not compost) blighted lower stems immediately.',
    ],
    chemicalControl: [
      { activeIngredient: 'Cymoxanil 8% + Mancozeb 64% WP', dosagePerLiter: '2.5 g / L water', phiDays: 7, notes: 'Curative kickback + protectant coat.' },
      { activeIngredient: 'Mandipropamid 23.4% SC or Metalaxyl-M + Mancozeb', dosagePerLiter: '0.8–2.0 mL/g / L', phiDays: 7, notes: 'Alternate FRAC groups every 7 days.' },
    ],
    prevention: [
      'Avoid overhead sprinkler irrigation after afternoon.',
      'Hill potato ridges high to shield developing tubers from washed spores.',
      'Destroy volunteer potato/tomato plants and cull piles.',
    ],
    favorableWeather: 'Cool overcast wet weather (12–22°C & RH > 88%).',
  },
  early_blight: {
    summary: 'Alternaria target-ring blight attacking older shaded leaves first during warm alternating wet/dry cycles.',
    organicControl: [
      'Bacillus subtilis QST 713 or Neem oil 3 mL/L + bicarbonate buffer.',
      'Mulch beds with straw to stop soil-borne spore splash onto lower leaves.',
    ],
    chemicalControl: [
      { activeIngredient: 'Azoxystrobin 23% SC', dosagePerLiter: '1.0 mL / L water', phiDays: 7, notes: 'Strong Alternaria activity; max 2 sequential sprays.' },
      { activeIngredient: 'Mancozeb 75% WP or Chlorothalonil 75% WP', dosagePerLiter: '2.0 g / L water', phiDays: 7, notes: 'Protective leaf coating every 7–10 days.' },
    ],
    prevention: [
      'Stake and prune lowest 20 cm leaves on tomatoes.',
      'Rotate Solanaceae out for 2–3 seasons.',
    ],
    favorableWeather: 'Warm days (24–29°C) with heavy morning dew or sporadic showers.',
  },
  downy_mildew: {
    summary: 'Obligate oomycete causing yellow vein-limited mosaic squares above and gray-purple sporulation underneath.',
    organicControl: [
      'Potassium phosphite bio-stimulant + Copper hydroxide @ 2.0 g/L spraying leaf undersides.',
      'Trellis cucurbits vertically and water strictly via furrow/drip in morning.',
    ],
    chemicalControl: [
      { activeIngredient: 'Dimethomorph 50% WP + Mancozeb', dosagePerLiter: '1.0 g + 1.5 g / L water', phiDays: 5, notes: 'Direct hollow-cone nozzle upward under foliage.' },
      { activeIngredient: 'Metalaxyl-M 4% + Mancozeb 64% WP', dosagePerLiter: '2.0 g / L water', phiDays: 7, notes: 'Systemic + contact oomycete treatment.' },
    ],
    prevention: [
      'Ensure morning sunlight dries dew quickly; avoid dense overlapping vines.',
      'Select downy-mildew tolerant cucurbit hybrids.',
    ],
    favorableWeather: 'Cool humid nights (15–22°C), morning fog, and leaf wetness > 6 hours.',
  },
  powdery_mildew: {
    summary: 'Superficial white floury fungus thriving in warm dry days with humid stagnant microclimates—no standing rain needed.',
    organicControl: [
      'Wettable Sulfur 80% WP @ 2.0–2.5 g/L (do not apply above 32°C or within 14 days of oil sprays).',
      'Potassium bicarbonate @ 4 g/L or Neem oil 3 mL/L foliar wash.',
    ],
    chemicalControl: [
      { activeIngredient: 'Myclobutanil 10% WP or Tebuconazole', dosagePerLiter: '0.8–1.0 g / L water', phiDays: 7, notes: 'Curative systemic demethylation inhibitor.' },
      { activeIngredient: 'Azoxystrobin + Difenoconazole SC', dosagePerLiter: '0.8 mL / L water', phiDays: 7, notes: 'Rotate away from single-site chemistry.' },
    ],
    prevention: [
      'Avoid excessive nitrogen flush.',
      'Prune dense interior shoots to admit sunlight.',
    ],
    favorableWeather: 'Warm dry afternoons (22–30°C) followed by humid cool nights (50–85% RH).',
  },
  yellow_stripe_rust: {
    summary: 'Wind-borne cereal stripe rust producing long linear yellow pustule tracks between wheat veins.',
    organicControl: [
      'Sulfur wettable dust (early localized foci only) + avoid susceptible volunteer wheat.',
    ],
    chemicalControl: [
      { activeIngredient: 'Propiconazole 25% EC or Tebuconazole 25.9% EC', dosagePerLiter: '1.0 mL / L water', phiDays: 30, notes: 'Urgent systemic treatment at 1–5% flag-leaf severity.' },
    ],
    prevention: [
      'Plant resistant wheat varieties and avoid early oversown green bridges.',
    ],
    favorableWeather: 'Cool wet spring/winter breezes (10–18°C).',
  },
  black_sigatoka: {
    summary: 'Aggressive Mycosphaerella streak disease prematurely ripening banana bunches if > 30% leaves necrotize.',
    organicControl: [
      'De-leafing: trim spotted leaf tips/halves weekly and place face-down on soil.',
      'Horticultural mineral oil (paraffinic spray oil) @ 5 mL/L misting.',
    ],
    chemicalControl: [
      { activeIngredient: 'Propiconazole 25% EC + Mineral Spray Oil', dosagePerLiter: '1.0 mL + 4.0 mL / L', phiDays: 14, notes: 'Rotate with Mancozeb protectant cycles.' },
    ],
    prevention: [
      'Ensure deep drainage channels to prevent banana root waterlogging.',
      'Space suckers cleanly and remove weed undergrowth.',
    ],
    favorableWeather: 'Warm humid tropical rainfall (25–30°C & > 85% RH).',
  },
  yellow_leaf_curl_virus: {
    summary: 'Begomovirus transmitted exclusively by whiteflies (Bemisia tabaci); chemicals cannot cure the virus directly, so vector control is critical.',
    organicControl: [
      'Install 15–20 Yellow Sticky Traps per acre to intercept migrating whiteflies.',
      'Spray Azadirachtin (Neem oil 1500–3000 ppm) @ 3–4 mL/L targeting leaf undersides.',
      'Rogue & bag severely stunted/curled plants immediately so whiteflies do not spread virus.',
    ],
    chemicalControl: [
      { activeIngredient: 'Imidacloprid 17.8% SL or Thiamethoxam 25% WG (Vector Control)', dosagePerLiter: '0.4 mL or 0.3 g / L water', phiDays: 7, notes: 'Targets whitefly vector; spray late afternoon to spare foraging bees.' },
      { activeIngredient: 'Spiromesifen or Diafenthiuron (if whitefly resistance occurs)', dosagePerLiter: '1.0 mL / L water', phiDays: 7, notes: 'Rotational whitefly nymphicide.' },
    ],
    prevention: [
      'Raise nurseries inside 40-mesh insect-proof nylon netting.',
      'Use reflective silver mulch and plant 2 rows of border maize/sorghum barrier.',
    ],
    favorableWeather: 'Hot dry spells (28–36°C) driving rapid whitefly multiplication.',
  },
  yellow_vein_mosaic_virus: {
    summary: 'Whitefly-transmitted okra/bhendi virus causing golden vein netting; protect early crop stages from whiteflies.',
    organicControl: [
      'Pull out earliest symptomatic okra plants into sealed sacks before whiteflies feed on them.',
      'Neem seed kernel extract (NSKE 5%) or Azadirachtin 3 mL/L + Yellow Sticky Traps.',
    ],
    chemicalControl: [
      { activeIngredient: 'Acetamiprid 20% SP or Thiamethoxam 25% WG', dosagePerLiter: '0.3–0.4 g / L water', phiDays: 7, notes: 'Stops Bemisia whitefly transmission across remaining healthy rows.' },
    ],
    prevention: [
      'Sow YVMV-tolerant okra hybrids (e.g., Arka Anamika / Parbhani Kranti lineage).',
      'Control alternative weed hosts around field bunds.',
    ],
    favorableWeather: 'Warm dry pre-monsoon heatwaves (30–38°C).',
  },
};

export function getTreatmentPlan(cropId: string, diseaseId: string): TreatmentPlan {
  const crop = getCropById(cropId);
  const dis = getDiseaseById(cropId, diseaseId);
  const cropLabel = crop?.label || cropId;
  const disLabel = dis?.label || diseaseId;
  const pathogen = dis?.pathogenType || 'fungal';

  if (diseaseId === 'healthy') {
    return {
      summary: `${cropLabel} foliage looks vigorous and healthy with intact chlorophyll and no active lesions.`,
      symptoms: [
        dis?.visualMarkers || `Clean uniform green ${cropLabel} blade without chlorosis, pustules, or water-soaked spots.`,
        'Continue weekly scouting on lower and underside leaves after rain or irrigation.',
      ],
      organicControl: [
        'Maintain soil organic compost & bio-consortia (Trichoderma + Azotobacter/Rhizobium).',
        'Optional preventative Neem oil 2 mL/L during peak pest flight weeks.',
      ],
      chemicalControl: [
        { activeIngredient: 'No synthetic fungicide or insecticide required', dosagePerLiter: '0 mL / L', phiDays: 0, notes: 'Avoid unnecessary preventive sprays to preserve beneficial predators.' },
      ],
      prevention: [
        'Balance N-P-K nutrition using the NPK Fertilizer Calculator.',
        'Irrigate in morning hours so leaves dry well before nightfall.',
        'Keep field bunds clear of broadleaf host weeds.',
      ],
      favorableWeather: 'Optimal growing vigor; monitor when RH > 85% or temperatures swing sharply.',
    };
  }

  const baseMarkers = dis?.visualMarkers ? [dis.visualMarkers] : [];
  const override = SPECIFIC_DISEASE_OVERRIDES[diseaseId];
  if (override) {
    return {
      summary: override.summary || `${disLabel} detected on ${cropLabel}.`,
      symptoms: [...baseMarkers, ...(override.symptoms || [])],
      organicControl: override.organicControl || [],
      chemicalControl: override.chemicalControl || [],
      prevention: override.prevention || [],
      favorableWeather: override.favorableWeather || 'Warm humid field conditions.',
    };
  }

  if (pathogen === 'bacterial') {
    return {
      summary: `Bacterial infection (${dis?.causalAgent || disLabel}) entering through stomata, hydathodes, or insect wounds on ${cropLabel}.`,
      symptoms: [
        ...baseMarkers,
        'Water-soaked translucent margins turning dark brown-black, often ringed by bright yellow halos.',
      ],
      organicControl: [
        'Prune infected leaves during dry midday hours and disinfect secateurs with 70% alcohol/bleach.',
        'Copper Oxychloride 50% WP (OMRI-grade where certified) @ 2.0–2.5 g/L or Pseudomonas fluorescens @ 10 g/L.',
      ],
      chemicalControl: [
        { activeIngredient: 'Copper Hydroxide 77% WP or Copper Oxychloride 50% WP', dosagePerLiter: '2.0–2.5 g / L water', phiDays: 7, notes: 'Core bacterial barrier spray; avoid spraying in blazing >34°C noon sun.' },
        { activeIngredient: 'Kasugamycin 3% SL (where registered)', dosagePerLiter: '1.5–2.0 mL / L water', phiDays: 14, notes: 'Foliar bactericide for severe outbreaks; alternate with copper.' },
      ],
      prevention: [
        'Never work or harvest inside wet fields—hands and tools spread bacterial ooze rapidly.',
        'Switch from overhead sprinklers to drip or furrow irrigation.',
        'Use certified pathogen-free seed and 2-year non-host rotation.',
      ],
      favorableWeather: 'Warm rainy storms (24–32°C), wind-driven rain splash, and prolonged morning dew.',
    };
  }

  if (pathogen === 'viral') {
    return {
      summary: `Systemic plant virus (${dis?.causalAgent || disLabel}) spread by sap-sucking insect vectors (whiteflies, aphids, or hoppers); cure focuses on containment and vector control.`,
      symptoms: [
        ...baseMarkers,
        'Yellow-green mosaic mottling, leaf curling, vein clearing, or shoot stunting.',
      ],
      organicControl: [
        'Uproot and bury/destroy early infected plants so vectors stop acquiring virus.',
        'Deploy Yellow/Blue Sticky Traps (15–20/acre) and spray Neem Oil (Azadirachtin 1500 ppm) @ 3–4 mL/L on leaf undersides.',
      ],
      chemicalControl: [
        { activeIngredient: 'Imidacloprid 17.8% SL or Thiamethoxam 25% WG (Vector Control)', dosagePerLiter: '0.3–0.5 mL / L water', phiDays: 7, notes: 'Curbs whitefly/aphid/hopper spread to neighboring healthy plants.' },
      ],
      prevention: [
        'Inspect and shield nursery seedlings under 40-mesh insect netting.',
        'Wash hands and pruning blades with milk/detergent between rows for mechanical mosaic viruses (TMV/PVY).',
      ],
      favorableWeather: 'Dry warm spells (27–36°C) boosting sap-sucking vector flights.',
    };
  }

  if (pathogen === 'pest') {
    return {
      summary: `Foliar pest damage (${dis?.causalAgent || disLabel}) affecting photosynthesis and opening entry wounds for secondary fungi on ${cropLabel}.`,
      symptoms: [
        ...baseMarkers,
        'Check undersides of leaves with a hand lens for mites, aphids, eggs, silk webbing, or tiny beetles.',
      ],
      organicControl: [
        'Insecticidal potassium soap (3–5 mL/L) or Neem Oil 1500 ppm @ 3 mL/L thoroughly wetting undersides.',
        'Conserve natural ladybeetles, lacewings, and predatory mites.',
      ],
      chemicalControl: [
        { activeIngredient: 'Abamectin 1.9% EC (for mites/miners) OR Emamectin Benzoate 5% SG (caterpillars)', dosagePerLiter: '0.5–0.8 mL or 0.4 g / L', phiDays: 7, notes: 'Match active strictly to pest order; spray dusk to protect pollinators.' },
      ],
      prevention: [
        'Avoid excessive soft nitrogen lushness that attracts sucking insects.',
        'Clean crop residues after harvest to disrupt pupation.',
      ],
      favorableWeather: 'Dry dusty weather (mites) or mild evening humidity (caterpillars/beetles).',
    };
  }

  if (pathogen === 'abiotic') {
    return {
      summary: `Physiological/nutrient stress (${dis?.causalAgent || disLabel}) on ${cropLabel}; do not waste fungicides—remediate soil/water balance.`,
      symptoms: [
        ...baseMarkers,
        'Symmetric interveinal chlorosis or uniform tip burn across whole leaf age zones without fungal spores.',
      ],
      organicControl: [
        'Apply well-decomposed vermicompost + chelated micronutrients (Fe/Zn/Mg) foliar spray @ 2 g/L.',
      ],
      chemicalControl: [
        { activeIngredient: 'Balanced Chelated Micronutrient / NPK Foliar Grade (19-19-19 + TE)', dosagePerLiter: '3–5 g / L water', phiDays: 0, notes: 'Apply in cool morning hours; verify soil pH is 6.0–7.2.' },
      ],
      prevention: [
        'Test soil pH and EC; avoid waterlogged cold roots which block Fe/Mg uptake.',
      ],
      favorableWeather: 'High soil pH, sudden cold snaps, or leaching after heavy rains.',
    };
  }

  // Default Fungal protocol tailored with exact crop + causalAgent
  return {
    summary: `Fungal foliar disease (${dis?.causalAgent || disLabel}) on ${cropLabel}; remove heavily infected lower leaves and protect new flushes.`,
    symptoms: [
      ...baseMarkers,
      'Distinct necrotic spots, concentric rings, or powdery/crusty spore structures on blade tissue.',
    ],
    organicControl: [
      'Prune heavily spotted leaves below knee level to widen airflow.',
      'Spray Trichoderma viride (5–10 g/L) or Copper Oxychloride / Sulfur (crop-safe rate) on clean growth.',
    ],
    chemicalControl: [
      { activeIngredient: 'Mancozeb 75% WP (Contact Protectant)', dosagePerLiter: '2.0 g / L water', phiDays: 7, notes: 'Apply thoroughly before rain or irrigation.' },
      { activeIngredient: 'Azoxystrobin + Difenoconazole SC or Carbendazim-free Triazole', dosagePerLiter: '1.0 mL / L water', phiDays: 14, notes: 'Systemic eradicant if lesions spread above lower canopy.' },
    ],
    prevention: [
      'Avoid evening overhead irrigation; keep leaves dry overnight.',
      'Rotate away from the same crop family for 2 growing cycles.',
      'Incorporate or remove diseased crop debris post-harvest.',
    ],
    favorableWeather: 'Warm humid canopies (22–30°C & RH > 82%) with prolonged dew.',
  };
}
