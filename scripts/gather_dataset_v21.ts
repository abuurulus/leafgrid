import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import sharp from 'sharp';
import { CROPS } from '../src/data/taxonomy';
import { VERIFIED_WEB_BENCHMARK_CORPUS } from '../src/data/webBenchmarkCorpus';

const ROOT_DIR = path.resolve(process.cwd(), '.training_data');
const EVAL_IMAGES_DIR = '/tmp/rigorous_eval/images';
const DEFAULT_MAX_PER_CLASS = 42;
const CORE_MAX_PER_CLASS = 64;
const MAX_NON_LEAF = 320;
const CORE_CROPS = new Set(['rice', 'tomato', 'potato', 'maize', 'wheat', 'eggplant', 'cotton', 'chili']);

// Strictly forbidden repos (held-out external evaluation sets — zero leakage!)
const FORBIDDEN_REPOS = new Set([
  'Project-AgML/rice_leaf_disease_classification_india',
  'Project-AgML/rice_leaf_disease_classification_2',
  'InriaXagriscienceFM/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification',
  'Spitblaze/Corn_or_Maize_Leaf_Disease_Dataset',
  'Project-AgML/plant_leaf_disease_classification',
  'yashalnawaid/cosev-cotton-leaf-clean',
  'tomatica/tomato-leaf-disease',
  // Excluded single-source lab-sheet attractor (no field sibling dataset)
  'InriaXagriscienceFM/riceleafdiseases_classification',
  'Project-AgML/uci_rice_leaf_diseases_classification',
]);

const VALID_TAXONOMY = new Set<string>();
for (const c of CROPS) {
  for (const d of c.classes) VALID_TAXONOMY.add(`${c.id}::${d.id}`);
}

const BENCHMARK_EXCLUSION_SLUGS = new Set(
  VERIFIED_WEB_BENCHMARK_CORPUS.map((b) =>
    decodeURIComponent(b.imageUrl.split('/').pop() || '').replace(/^\d+px-/, '').toLowerCase()
  )
);

const seenSha256 = new Set<string>();
const evalSha256Blocklist = new Set<string>();
const evalFilenameSlugs = new Set<string>();
const classCounts = new Map<string, number>();
let nonLeafCount = 0;

function maxForClass(cropId: string, diseaseId: string): number {
  if (cropId === '_non_leaf') return MAX_NON_LEAF;
  if (CORE_CROPS.has(cropId)) return CORE_MAX_PER_CLASS;
  return DEFAULT_MAX_PER_CLASS;
}

function getClassCount(cropId: string, diseaseId: string): number {
  if (cropId === '_non_leaf') return nonLeafCount;
  return classCounts.get(`${cropId}::${diseaseId}`) || 0;
}

function isClassFull(cropId: string, diseaseId: string): boolean {
  return getClassCount(cropId, diseaseId) >= maxForClass(cropId, diseaseId);
}

interface LabelMapRule {
  match: RegExp;
  cropId: string;
  diseaseId: string;
}

interface HfDatasetJob {
  group: string;
  repo: string;
  subdir: 'data' | 'raw';
  fallbackLabelNames?: string[];
  cropTypeField?: string;
  plantPartField?: string;
  preferredShards?: number[];
  perClassCap?: number;
  mapRow?: (row: Record<string, unknown>, labelStr: string) => { cropId: string; diseaseId: string } | null;
  rules?: LabelMapRule[];
}

const HF_JOBS: HfDatasetJob[] = [
  // --- RICE (6 diverse field datasets, NO UCI white-sheet leaf_smut attractor!) ---
  {
    group: 'rice',
    repo: 'Project-AgML/rice_leaf_disease_classification',
    subdir: 'data',
    preferredShards: [0, 1],
    perClassCap: 20,
    rules: [
      { match: /^bacterial_leaf_blight$/i, cropId: 'rice', diseaseId: 'bacterial_leaf_blight' },
      { match: /^brown_spot$/i, cropId: 'rice', diseaseId: 'brown_spot' },
      { match: /^healthy/i, cropId: 'rice', diseaseId: 'healthy' },
      { match: /^leaf_blast$/i, cropId: 'rice', diseaseId: 'blast' },
      { match: /^sheath_blight$/i, cropId: 'rice', diseaseId: 'sheath_blight' },
    ],
  },
  {
    group: 'rice',
    repo: 'Project-AgML/rice_disease_classification_bangladesh',
    subdir: 'raw',
    preferredShards: [0, 1],
    perClassCap: 18,
    rules: [
      { match: /^healthy$/i, cropId: 'rice', diseaseId: 'healthy' },
      { match: /^rice blast$/i, cropId: 'rice', diseaseId: 'blast' },
      { match: /^rice tungro$/i, cropId: 'rice', diseaseId: 'tungro' },
      { match: /^insect$/i, cropId: 'rice', diseaseId: 'hispa' },
    ],
  },
  {
    group: 'rice',
    repo: 'Project-AgML/rice_leaf_disease_classification_bd',
    subdir: 'data',
    perClassCap: 18,
    rules: [
      { match: /^bacterial_leaf_blight$/i, cropId: 'rice', diseaseId: 'bacterial_leaf_blight' },
      { match: /^brown_spot$/i, cropId: 'rice', diseaseId: 'brown_spot' },
      { match: /^healthy$/i, cropId: 'rice', diseaseId: 'healthy' },
      { match: /^leaf_blast$/i, cropId: 'rice', diseaseId: 'blast' },
      { match: /^narrow_brown_spot$/i, cropId: 'rice', diseaseId: 'narrow_brown_spot' },
    ],
  },
  {
    group: 'rice',
    repo: 'Project-AgML/Dhan-Shomadhan_rice_leaf_disease_classification',
    subdir: 'data',
    perClassCap: 18,
    rules: [
      { match: /^(Brown Spot|Browon Spot)$/i, cropId: 'rice', diseaseId: 'brown_spot' },
      { match: /^Rice Blast$/i, cropId: 'rice', diseaseId: 'blast' },
      { match: /^(Rice Tungro|Rice Turgro)$/i, cropId: 'rice', diseaseId: 'tungro' },
      { match: /^(Sheath Blight|Shath Blight)$/i, cropId: 'rice', diseaseId: 'sheath_blight' },
    ],
  },
  // NEW cross-region rice #5
  {
    group: 'rice',
    repo: 'sharmin3/Rice-Leaf-Disease',
    subdir: 'data',
    perClassCap: 22,
    rules: [
      { match: /^Bacterialblight$/i, cropId: 'rice', diseaseId: 'bacterial_leaf_blight' },
      { match: /^Blast$/i, cropId: 'rice', diseaseId: 'blast' },
      { match: /^Brownspot$/i, cropId: 'rice', diseaseId: 'brown_spot' },
      { match: /^Healthy$/i, cropId: 'rice', diseaseId: 'healthy' },
      { match: /^Tungro$/i, cropId: 'rice', diseaseId: 'tungro' },
    ],
  },
  // NEW cross-region rice #6
  {
    group: 'rice',
    repo: 'InriaXagriscienceFM/rice_leaf_disease_kaggle_sl_classification',
    subdir: 'data',
    perClassCap: 20,
    rules: [
      { match: /^Bacterialblight$/i, cropId: 'rice', diseaseId: 'bacterial_leaf_blight' },
      { match: /^Blast$/i, cropId: 'rice', diseaseId: 'blast' },
      { match: /^Brownspot$/i, cropId: 'rice', diseaseId: 'brown_spot' },
      { match: /^Tungro$/i, cropId: 'rice', diseaseId: 'tungro' },
    ],
  },

  // --- COTTON (adds NEW alternaria_leaf_spot & fusarium_wilt!) ---
  {
    group: 'cotton',
    repo: 'Project-AgML/cotton_leaf_disease_classification',
    subdir: 'raw',
    rules: [
      { match: /^Alternaria_Leaf$/i, cropId: 'cotton', diseaseId: 'alternaria_leaf_spot' },
      { match: /^Bacterial_Blight$/i, cropId: 'cotton', diseaseId: 'bacterial_blight' },
      { match: /^Fusarium_Wilt$/i, cropId: 'cotton', diseaseId: 'fusarium_wilt' },
      { match: /^Healthy_Leaf$/i, cropId: 'cotton', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'cotton',
    repo: 'Project-AgML/cotton_leaf_disease_classification_bangladesh_2',
    subdir: 'raw',
    perClassCap: 32,
    rules: [
      { match: /bacterial blight/i, cropId: 'cotton', diseaseId: 'bacterial_blight' },
      { match: /healthy leaf/i, cropId: 'cotton', diseaseId: 'healthy' },
    ],
  },

  // --- BANANA (adds NEW panama_wilt!) ---
  {
    group: 'banana',
    repo: 'Project-AgML/banana_leaf_disease_classification',
    subdir: 'data',
    rules: [
      { match: /^healthy$/i, cropId: 'banana', diseaseId: 'healthy' },
      { match: /segatoka|sigatoka/i, cropId: 'banana', diseaseId: 'black_sigatoka' },
      { match: /xamthomonas|xanthomonas|moko/i, cropId: 'banana', diseaseId: 'moko_bacterial_wilt' },
    ],
  },
  {
    group: 'banana',
    repo: 'InriaXagriscienceFM/banana_tree_disease_new_update_classification',
    subdir: 'data',
    rules: [
      { match: /^fusarium_wilt$/i, cropId: 'banana', diseaseId: 'panama_wilt' },
      { match: /^healthy$/i, cropId: 'banana', diseaseId: 'healthy' },
    ],
  },

  // --- EGGPLANT (adds NEW little_leaf_phytoplasma + large IN-FIELD pool!) ---
  {
    group: 'eggplant',
    repo: 'InriaXagriscienceFM/eggplant_aubergine_slif_brinjal_in_field_leaf_for_d_classifi',
    subdir: 'data',
    perClassCap: 32,
    rules: [
      { match: /^Cercospora_Leaf_Spot$/i, cropId: 'eggplant', diseaseId: 'cercospora_leaf_spot' },
      { match: /^Healthy$/i, cropId: 'eggplant', diseaseId: 'healthy' },
      { match: /^Little_Leaf$/i, cropId: 'eggplant', diseaseId: 'little_leaf_phytoplasma' },
      { match: /^Mosaic_Virus$/i, cropId: 'eggplant', diseaseId: 'mosaic_virus' },
      { match: /^Bacterial_Wilt$/i, cropId: 'eggplant', diseaseId: 'verticillium_wilt' },
    ],
  },
  {
    group: 'eggplant',
    repo: 'Project-AgML/eggplant_leaf_disease_classification',
    subdir: 'raw',
    perClassCap: 32,
    rules: [
      { match: /^cercospora leaf spot$/i, cropId: 'eggplant', diseaseId: 'cercospora_leaf_spot' },
      { match: /^fresh eggplant leaf$/i, cropId: 'eggplant', diseaseId: 'healthy' },
      { match: /^(aphids|flea beetles)$/i, cropId: 'eggplant', diseaseId: 'insect_pest_damage' },
      { match: /^tobacco mosaic virus$/i, cropId: 'eggplant', diseaseId: 'mosaic_virus' },
      { match: /^leaf wilt$/i, cropId: 'eggplant', diseaseId: 'verticillium_wilt' },
      { match: /^(fresh eggplant|defect eggplant)$/i, cropId: '_non_leaf', diseaseId: 'eggplant_fruit' },
    ],
  },

  // --- CITRUS / LEMON (adds NEW huanglongbing_greening!) ---
  {
    group: 'lemon',
    repo: 'Project-AgML/citrus_fruit_leaf_disease_classification',
    subdir: 'data',
    rules: [
      { match: /^canker$/i, cropId: 'lemon', diseaseId: 'citrus_canker' },
      { match: /^greening$/i, cropId: 'lemon', diseaseId: 'huanglongbing_greening' },
      { match: /^healthy$/i, cropId: 'lemon', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'lemon',
    repo: 'Project-AgML/lemon_leaf_disease_classification',
    subdir: 'raw',
    rules: [
      { match: /^anthracnose$/i, cropId: 'lemon', diseaseId: 'anthracnose' },
      { match: /^citrus canker$/i, cropId: 'lemon', diseaseId: 'citrus_canker' },
      { match: /^healthy leaf$/i, cropId: 'lemon', diseaseId: 'healthy' },
      { match: /sooty mould/i, cropId: 'lemon', diseaseId: 'sooty_mold' },
    ],
  },

  // --- SUGARCANE (adds NEW red_rot!) ---
  {
    group: 'sugarcane',
    repo: 'InriaXagriscienceFM/sugarcane_leaf_disease_2_kaggle_classification',
    subdir: 'data',
    perClassCap: 28,
    rules: [
      { match: /^Healthy$/i, cropId: 'sugarcane', diseaseId: 'healthy' },
      { match: /^Mosaic$/i, cropId: 'sugarcane', diseaseId: 'mosaic_virus' },
      { match: /^RedRot$/i, cropId: 'sugarcane', diseaseId: 'red_rot' },
      { match: /^Rust$/i, cropId: 'sugarcane', diseaseId: 'brown_rust' },
      { match: /^Yellow$/i, cropId: 'sugarcane', diseaseId: 'yellow_leaf_disease' },
    ],
  },
  {
    group: 'sugarcane',
    repo: 'Project-AgML/sugarcane_leaf_disease_classification',
    subdir: 'data',
    preferredShards: [0],
    perClassCap: 24,
    rules: [
      { match: /^brownrust$/i, cropId: 'sugarcane', diseaseId: 'brown_rust' },
      { match: /^healthy$/i, cropId: 'sugarcane', diseaseId: 'healthy' },
      { match: /^smut$/i, cropId: 'sugarcane', diseaseId: 'smut' },
      { match: /^viral disease$/i, cropId: 'sugarcane', diseaseId: 'mosaic_virus' },
      { match: /^yellow leaf$/i, cropId: 'sugarcane', diseaseId: 'yellow_leaf_disease' },
    ],
  },

  // --- MAIZE (adds NEW southern_corn_leaf_blight!) ---
  {
    group: 'maize',
    repo: 'InriaXagriscienceFM/maize_corn_corn_leaf_disease_classification',
    subdir: 'data',
    rules: [
      { match: /^Bipolaris_Maydis$/i, cropId: 'maize', diseaseId: 'southern_corn_leaf_blight' },
      { match: /^Common_Rust$/i, cropId: 'maize', diseaseId: 'common_rust' },
      { match: /^Northern-Leaf-Blight$/i, cropId: 'maize', diseaseId: 'northern_corn_leaf_blight' },
    ],
  },
  {
    group: 'maize',
    repo: 'Project-AgML/corn_maize_leaf_disease',
    subdir: 'data',
    perClassCap: 28,
    fallbackLabelNames: ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy'],
    rules: [
      { match: /^blight$/i, cropId: 'maize', diseaseId: 'northern_corn_leaf_blight' },
      { match: /^common_rust$/i, cropId: 'maize', diseaseId: 'common_rust' },
      { match: /^gray_leaf_spot$/i, cropId: 'maize', diseaseId: 'gray_leaf_spot' },
      { match: /^healthy$/i, cropId: 'maize', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'maize',
    repo: 'InriaXagriscienceFM/maize_corn_consolidated_corn_classification',
    subdir: 'data',
    perClassCap: 28,
    rules: [
      { match: /^Common Rust$/i, cropId: 'maize', diseaseId: 'common_rust' },
      { match: /^Gray Leaf Spot$/i, cropId: 'maize', diseaseId: 'gray_leaf_spot' },
      { match: /^Healthy$/i, cropId: 'maize', diseaseId: 'healthy' },
      { match: /^Northern Leaf Blight$/i, cropId: 'maize', diseaseId: 'northern_corn_leaf_blight' },
    ],
  },

  // --- SPONGE GOURD & RIDGE GOURD (fixes single-class sponge_gourd!) ---
  {
    group: 'sponge_gourd',
    repo: 'InriaXagriscienceFM/ridge_gourd_plant_disease_for_classification',
    subdir: 'data',
    rules: [
      { match: /^Ridge Gourd CMV$/i, cropId: 'ridge_gourd', diseaseId: 'mosaic_virus' },
      { match: /^Ridge Gourd Healthy$/i, cropId: 'ridge_gourd', diseaseId: 'healthy' },
      { match: /^Sponge Gourd Anthracnose$/i, cropId: 'sponge_gourd', diseaseId: 'anthracnose' },
      { match: /^Sponge Gourd CMV$/i, cropId: 'sponge_gourd', diseaseId: 'mosaic_virus' },
      { match: /^Sponge Gourd Healthy$/i, cropId: 'sponge_gourd', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'ridge_gourd',
    repo: 'Project-AgML/Luffa_disease_classification',
    subdir: 'data',
    preferredShards: [0],
    rules: [
      { match: /^alternaria$/i, cropId: 'ridge_gourd', diseaseId: 'alternaria_leaf_spot' },
      { match: /^fresh$/i, cropId: 'ridge_gourd', diseaseId: 'healthy' },
      { match: /mosaic virus/i, cropId: 'ridge_gourd', diseaseId: 'mosaic_virus' },
    ],
  },

  // --- WHEAT (adds brown_rust dataset diversity!) ---
  {
    group: 'wheat',
    repo: 'InriaXagriscienceFM/bread_wheat_yellow_rust_19_wheat_classification',
    subdir: 'data',
    preferredShards: [0],
    rules: [
      { match: /^(0|R)$/i, cropId: 'wheat', diseaseId: 'healthy' },
      { match: /^(S|MS|MRMS)$/i, cropId: 'wheat', diseaseId: 'yellow_stripe_rust' },
    ],
  },
  {
    group: 'wheat',
    repo: 'InriaXagriscienceFM/bread_wheat_wheat_nitrogen_deficiency_and_leaf_rust_classifi',
    subdir: 'data',
    perClassCap: 32,
    rules: [
      { match: /^control$/i, cropId: 'wheat', diseaseId: 'healthy' },
      { match: /^diseased$/i, cropId: 'wheat', diseaseId: 'brown_rust' },
    ],
  },

  // --- OTHER VERIFIED CROPS ---
  {
    group: 'black_gram',
    repo: 'Project-AgML/blackgram_plant_leaf_disease_classification',
    subdir: 'data',
    rules: [
      { match: /^anthracnose$/i, cropId: 'black_gram', diseaseId: 'anthracnose' },
      { match: /^healthy$/i, cropId: 'black_gram', diseaseId: 'healthy' },
      { match: /crinckle|crinkle/i, cropId: 'black_gram', diseaseId: 'leaf_crinkle_virus' },
      { match: /powdery_mildew/i, cropId: 'black_gram', diseaseId: 'powdery_mildew' },
      { match: /yellow_mosaic/i, cropId: 'black_gram', diseaseId: 'yellow_mosaic_virus' },
    ],
  },
  {
    group: 'bean',
    repo: 'Project-AgML/bean_cowpea_leaf_disease_classification',
    subdir: 'data',
    cropTypeField: 'crop_type',
    preferredShards: [0, 1],
    mapRow: (row, labelStr) => {
      const ct = String(row.crop_type || 'bean').toLowerCase();
      const targetCrop = ct === 'cowpea' ? 'yardlong_bean' : 'bean';
      if (/^fresh leaf$/i.test(labelStr)) return { cropId: targetCrop, diseaseId: 'healthy' };
      if (/mosaic virus/i.test(labelStr)) return { cropId: targetCrop, diseaseId: 'mosaic_virus' };
      if (/rust/i.test(labelStr)) return { cropId: targetCrop, diseaseId: 'bean_rust' };
      if (targetCrop === 'bean' && /bacterial wilt/i.test(labelStr)) {
        return { cropId: 'bean', diseaseId: 'common_bacterial_blight' };
      }
      return null;
    },
    rules: [
      { match: /^fresh leaf$/i, cropId: 'bean', diseaseId: 'healthy' },
      { match: /mosaic virus/i, cropId: 'bean', diseaseId: 'mosaic_virus' },
      { match: /rust/i, cropId: 'bean', diseaseId: 'bean_rust' },
    ],
  },
  {
    group: 'bean',
    repo: 'InriaXagriscienceFM/common_bean_bean_plant_pathologies_classification',
    subdir: 'data',
    rules: [
      { match: /^als$/i, cropId: 'bean', diseaseId: 'angular_leaf_spot' },
      { match: /^bean_rust$/i, cropId: 'bean', diseaseId: 'bean_rust' },
      { match: /^healthy$/i, cropId: 'bean', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'bottle_gourd',
    repo: 'InriaXagriscienceFM/bottle_gourd_a_for_of_bottle_g_classification',
    subdir: 'data',
    rules: [
      { match: /alternaria/i, cropId: 'bottle_gourd', diseaseId: 'alternaria_blight' },
      { match: /^anthracnose$/i, cropId: 'bottle_gourd', diseaseId: 'anthracnose' },
      { match: /^downy_mildew$/i, cropId: 'bottle_gourd', diseaseId: 'downy_mildew' },
      { match: /^healthy$/i, cropId: 'bottle_gourd', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'cauliflower',
    repo: 'Project-AgML/cauliflower_leaf_disease_classification',
    subdir: 'data',
    preferredShards: [0, 5],
    rules: [
      { match: /^black rot$/i, cropId: 'cauliflower', diseaseId: 'black_rot' },
      { match: /^healthy$/i, cropId: 'cauliflower', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'cabbage',
    repo: 'InriaXagriscienceFM/comprehensive_vegetable_leaf_disease_ima_classification',
    subdir: 'data',
    rules: [
      { match: /^Cabbage Alternaria leaf spot$/i, cropId: 'cabbage', diseaseId: 'alternaria_leaf_spot' },
      { match: /^Cabbage Healthy leaf$/i, cropId: 'cabbage', diseaseId: 'healthy' },
      { match: /^Cauliflower Alternaria leaf spot$/i, cropId: 'cauliflower', diseaseId: 'alternaria_leaf_spot' },
      { match: /^Cauliflower Bacterial soft rot$/i, cropId: 'cauliflower', diseaseId: 'bacterial_soft_rot' },
      { match: /^Cauliflower Healthy leaf$/i, cropId: 'cauliflower', diseaseId: 'healthy' },
      { match: /^Turnip Alternaria leaf spot$/i, cropId: 'turnip', diseaseId: 'alternaria_leaf_spot' },
      { match: /^Turnip Healthy leaf$/i, cropId: 'turnip', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'chili',
    repo: 'Project-AgML/COLD_chili_leaf_disease_classification',
    subdir: 'raw',
    fallbackLabelNames: ['cercospora', 'healthy', 'mites_and_trips', 'nutritional', 'powdery mildew'],
    rules: [
      { match: /^cercospora$/i, cropId: 'chili', diseaseId: 'cercospora_leaf_spot' },
      { match: /^healthy$/i, cropId: 'chili', diseaseId: 'healthy' },
      { match: /^mites_and_trips$/i, cropId: 'chili', diseaseId: 'whitefly_damage' },
      { match: /powdery/i, cropId: 'chili', diseaseId: 'powdery_mildew' },
    ],
  },
  {
    group: 'cucumber',
    repo: 'Project-AgML/cucumber_disease_classification',
    subdir: 'data',
    preferredShards: [0, 3],
    fallbackLabelNames: [
      'Anthracnose',
      'Bacterial_Wilt',
      'Belly_Rot',
      'Downy_Mildew',
      'Fresh_Cucumber',
      'Fresh_Leaf',
      'Gummy_Stem_Blight',
      'Pythium_Fruit_Rot',
    ],
    rules: [
      { match: /^anthracnose$/i, cropId: 'cucumber', diseaseId: 'anthracnose' },
      { match: /^downy[_ ]mildew$/i, cropId: 'cucumber', diseaseId: 'downy_mildew' },
      { match: /^fresh[_ ]leaf$/i, cropId: 'cucumber', diseaseId: 'healthy' },
      { match: /^gummy[_ ]stem[_ ]blight$/i, cropId: 'cucumber', diseaseId: 'gummy_stem_blight' },
    ],
  },
  {
    group: 'groundnut',
    repo: 'Project-AgML/groundnut_leaf_disease_classification',
    subdir: 'data',
    preferredShards: [0, 1],
    fallbackLabelNames: ['ALTERNARIA LEAF SPOT', 'HEALTHY', 'LEAF SPOT', 'ROSETTE', 'RUST'],
    rules: [
      { match: /^alternaria leaf spot$/i, cropId: 'groundnut', diseaseId: 'alternaria_leaf_spot' },
      { match: /^healthy$/i, cropId: 'groundnut', diseaseId: 'healthy' },
      { match: /^leaf spot$/i, cropId: 'groundnut', diseaseId: 'early_leaf_spot' },
      { match: /^rosette$/i, cropId: 'groundnut', diseaseId: 'rosette_virus' },
      { match: /^rust$/i, cropId: 'groundnut', diseaseId: 'rust' },
    ],
  },
  {
    group: 'guava',
    repo: 'Project-AgML/guava_disease_classification',
    subdir: 'raw',
    plantPartField: 'plant_part',
    preferredShards: [2, 3],
    mapRow: (row, labelStr) => {
      const part = String(row.plant_part || '').toLowerCase();
      if (part === 'fruit') return { cropId: '_non_leaf', diseaseId: 'guava_fruit' };
      if (part !== 'leaf') return null;
      if (/anthracnose/i.test(labelStr)) return { cropId: 'guava', diseaseId: 'anthracnose' };
      if (/canker/i.test(labelStr)) return { cropId: 'guava', diseaseId: 'canker' };
      if (/healthy/i.test(labelStr)) return { cropId: 'guava', diseaseId: 'healthy' };
      if (/rust/i.test(labelStr)) return { cropId: 'guava', diseaseId: 'red_rust' };
      return null;
    },
  },
  {
    group: 'jackfruit',
    repo: 'InriaXagriscienceFM/jackfruit_leaf_diseases_classification',
    subdir: 'data',
    rules: [
      { match: /algal_leaf_spot/i, cropId: 'jackfruit', diseaseId: 'algal_leaf_spot' },
      { match: /black_spot/i, cropId: 'jackfruit', diseaseId: 'anthracnose' },
      { match: /healthy_leaf/i, cropId: 'jackfruit', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'jute',
    repo: 'Project-AgML/jute_disease_classification',
    subdir: 'data',
    rules: [
      { match: /^fresh$/i, cropId: 'jute', diseaseId: 'healthy' },
      { match: /stem soft rot/i, cropId: 'jute', diseaseId: 'stem_rot' },
    ],
  },
  {
    group: 'jute',
    repo: 'InriaXagriscienceFM/white_jute_jute_leaf_disease_classification',
    subdir: 'data',
    rules: [
      { match: /cercospora leaf spot/i, cropId: 'jute', diseaseId: 'cercospora_leaf_spot' },
      { match: /golden mosaic/i, cropId: 'jute', diseaseId: 'yellow_mosaic_virus' },
      { match: /healthy leaf/i, cropId: 'jute', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'malabar_spinach',
    repo: 'Project-AgML/malabar_spinach_disease_classification',
    subdir: 'raw',
    preferredShards: [0],
    rules: [
      { match: /anthracnose_leaf_spot/i, cropId: 'malabar_spinach', diseaseId: 'anthracnose' },
      { match: /^healthy$/i, cropId: 'malabar_spinach', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'mango',
    repo: 'Project-AgML/MangoLeafBD_disease_classification',
    subdir: 'data',
    rules: [
      { match: /^anthracnose$/i, cropId: 'mango', diseaseId: 'anthracnose' },
      { match: /^bacterial canker$/i, cropId: 'mango', diseaseId: 'bacterial_canker' },
      { match: /^die back$/i, cropId: 'mango', diseaseId: 'die_back' },
      { match: /^gall midge$/i, cropId: 'mango', diseaseId: 'gall_midge' },
      { match: /^healthy$/i, cropId: 'mango', diseaseId: 'healthy' },
      { match: /^powdery mildew$/i, cropId: 'mango', diseaseId: 'powdery_mildew' },
      { match: /^sooty mould$/i, cropId: 'mango', diseaseId: 'sooty_mold' },
    ],
  },
  {
    group: 'moringa',
    repo: 'Project-AgML/MoringaLeafNet_disease_classification',
    subdir: 'raw',
    preferredShards: [0, 2],
    rules: [
      { match: /cercospora leaf spot/i, cropId: 'moringa', diseaseId: 'cercospora_leaf_spot' },
      { match: /^healthy$/i, cropId: 'moringa', diseaseId: 'healthy' },
      { match: /bacterial leaf spot/i, cropId: 'moringa', diseaseId: 'leaf_blight' },
    ],
  },
  {
    group: 'okra',
    repo: 'Project-AgML/OkraDiseaseNet_disease_classification',
    subdir: 'data',
    preferredShards: [0, 6],
    rules: [
      { match: /alternaria leaf spot/i, cropId: 'okra', diseaseId: 'alternaria_leaf_spot' },
      { match: /cercospora leaf spot/i, cropId: 'okra', diseaseId: 'cercospora_leaf_spot' },
      { match: /^healthy$/i, cropId: 'okra', diseaseId: 'healthy' },
      { match: /leaf curly virus/i, cropId: 'okra', diseaseId: 'leaf_curl_virus' },
    ],
  },
  {
    group: 'okra',
    repo: 'InriaXagriscienceFM/okraleafbd_okra_leaf_bangladesh_classification',
    subdir: 'data',
    rules: [
      { match: /^Fresh$/i, cropId: 'okra', diseaseId: 'healthy' },
      { match: /^Leaf_curl$/i, cropId: 'okra', diseaseId: 'leaf_curl_virus' },
      { match: /^Leaf_spot$/i, cropId: 'okra', diseaseId: 'cercospora_leaf_spot' },
      { match: /^Yellow_vein_mosaic_virus$/i, cropId: 'okra', diseaseId: 'yellow_vein_mosaic_virus' },
    ],
  },
  {
    group: 'papaya',
    repo: 'Project-AgML/papaya_leaf_disease_classification_bangladesh',
    subdir: 'raw',
    preferredShards: [0, 4],
    rules: [
      { match: /^healthy leaf$/i, cropId: 'papaya', diseaseId: 'healthy' },
      { match: /^leaf curl$/i, cropId: 'papaya', diseaseId: 'leaf_curl_virus' },
      { match: /^mite disease$/i, cropId: 'papaya', diseaseId: 'spider_mite_damage' },
      { match: /^ring spot$/i, cropId: 'papaya', diseaseId: 'ringspot_virus' },
    ],
  },
  {
    group: 'potato',
    repo: 'Project-AgML/potato_leaf_disease_classification',
    subdir: 'data',
    preferredShards: [0],
    perClassCap: 32,
    rules: [
      { match: /^healthy$/i, cropId: 'potato', diseaseId: 'healthy' },
      { match: /^phytopthora$/i, cropId: 'potato', diseaseId: 'late_blight' },
      { match: /^virus$/i, cropId: 'potato', diseaseId: 'mosaic_virus' },
      { match: /^fungi$/i, cropId: 'potato', diseaseId: 'early_blight' },
    ],
  },
  {
    group: 'pumpkin',
    repo: 'InriaXagriscienceFM/pumpkin_squash_pumkindiseases_classification',
    subdir: 'data',
    rules: [
      { match: /bacterial leaf spot/i, cropId: 'pumpkin', diseaseId: 'bacterial_leaf_spot' },
      { match: /downy mildew/i, cropId: 'pumpkin', diseaseId: 'downy_mildew' },
      { match: /healthy leaf/i, cropId: 'pumpkin', diseaseId: 'healthy' },
      { match: /mosaic disease/i, cropId: 'pumpkin', diseaseId: 'mosaic_virus' },
      { match: /powdery_mildew/i, cropId: 'pumpkin', diseaseId: 'powdery_mildew' },
    ],
  },
  {
    group: 'radish',
    repo: 'Project-AgML/radish_leaf_disease_classification',
    subdir: 'data',
    rules: [
      { match: /black leaf spot/i, cropId: 'radish', diseaseId: 'alternaria_leaf_spot' },
      { match: /downey mildew/i, cropId: 'radish', diseaseId: 'downy_mildew' },
      { match: /fresh leaf/i, cropId: 'radish', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'snake_gourd',
    repo: 'InriaXagriscienceFM/multifaceted_snake_gourd_leaf_disease_da_classification',
    subdir: 'data',
    rules: [
      { match: /^anthracnose$/i, cropId: 'snake_gourd', diseaseId: 'anthracnose' },
      { match: /^healthy$/i, cropId: 'snake_gourd', diseaseId: 'healthy' },
    ],
  },
  {
    group: 'non_leaf',
    repo: 'Project-AgML/AFruitDB_fruit_grade_classification',
    subdir: 'data',
    preferredShards: [0],
    rules: [{ match: /.*/, cropId: '_non_leaf', diseaseId: 'fruit_crops' }],
  },
];

// Strictly PlantVillage + PlantDoc TRAIN split ONLY (NEVER PlantDoc test!)
const GITHUB_FOLDER_JOBS = [
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Bacterial_spot', cropId: 'tomato', diseaseId: 'bacterial_spot', maxImages: 36 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Early_blight', cropId: 'tomato', diseaseId: 'early_blight', maxImages: 36 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Late_blight', cropId: 'tomato', diseaseId: 'late_blight', maxImages: 36 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Leaf_Mold', cropId: 'tomato', diseaseId: 'leaf_mold', maxImages: 38 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Septoria_leaf_spot', cropId: 'tomato', diseaseId: 'septoria_leaf_spot', maxImages: 38 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Spider_mites Two-spotted_spider_mite', cropId: 'tomato', diseaseId: 'spider_mites', maxImages: 40 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Target_Spot', cropId: 'tomato', diseaseId: 'target_spot', maxImages: 40 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus', cropId: 'tomato', diseaseId: 'yellow_leaf_curl_virus', maxImages: 38 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Tomato_mosaic_virus', cropId: 'tomato', diseaseId: 'mosaic_virus', maxImages: 36 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___healthy', cropId: 'tomato', diseaseId: 'healthy', maxImages: 36 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Potato___Early_blight', cropId: 'potato', diseaseId: 'early_blight', maxImages: 24 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Potato___Late_blight', cropId: 'potato', diseaseId: 'late_blight', maxImages: 24 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Potato___healthy', cropId: 'potato', diseaseId: 'healthy', maxImages: 24 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Pepper,_bell___Bacterial_spot', cropId: 'chili', diseaseId: 'bacterial_leaf_spot', maxImages: 36 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Pepper,_bell___healthy', cropId: 'chili', diseaseId: 'healthy', maxImages: 24 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Squash___Powdery_mildew', cropId: 'zucchini', diseaseId: 'powdery_mildew', maxImages: 38 },
  // PlantDoc TRAIN only (NEVER test/)
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato leaf', cropId: 'tomato', diseaseId: 'healthy', maxImages: 24 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato Early blight leaf', cropId: 'tomato', diseaseId: 'early_blight', maxImages: 24 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato leaf late blight', cropId: 'tomato', diseaseId: 'late_blight', maxImages: 24 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato Septoria leaf spot', cropId: 'tomato', diseaseId: 'septoria_leaf_spot', maxImages: 24 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato leaf yellow virus', cropId: 'tomato', diseaseId: 'yellow_leaf_curl_virus', maxImages: 22 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato mold leaf', cropId: 'tomato', diseaseId: 'leaf_mold', maxImages: 22 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato leaf bacterial spot', cropId: 'tomato', diseaseId: 'bacterial_spot', maxImages: 24 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato leaf mosaic virus', cropId: 'tomato', diseaseId: 'mosaic_virus', maxImages: 24 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Potato leaf early blight', cropId: 'potato', diseaseId: 'early_blight', maxImages: 26 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Potato leaf late blight', cropId: 'potato', diseaseId: 'late_blight', maxImages: 26 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Bell_pepper leaf', cropId: 'chili', diseaseId: 'healthy', maxImages: 26 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Bell_pepper leaf spot', cropId: 'chili', diseaseId: 'bacterial_leaf_spot', maxImages: 26 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Corn leaf blight', cropId: 'maize', diseaseId: 'northern_corn_leaf_blight', maxImages: 24 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Corn rust leaf', cropId: 'maize', diseaseId: 'common_rust', maxImages: 24 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Corn Gray leaf spot', cropId: 'maize', diseaseId: 'gray_leaf_spot', maxImages: 24 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Squash Powdery mildew leaf', cropId: 'zucchini', diseaseId: 'powdery_mildew', maxImages: 18 },
];

async function loadEvalBlocklist() {
  try {
    const files = await fs.readdir(EVAL_IMAGES_DIR);
    for (const f of files) {
      const buf = await fs.readFile(path.join(EVAL_IMAGES_DIR, f));
      const sha = crypto.createHash('sha256').update(buf).digest('hex');
      evalSha256Blocklist.add(sha);
      evalFilenameSlugs.add(f.toLowerCase());
    }
    const manifest = JSON.parse(await fs.readFile('/tmp/rigorous_eval/manifest.json', 'utf8')) as {
      samples?: Array<{ sourceUrl?: string; sha256?: string }>;
    };
    for (const s of manifest.samples || []) {
      if (s.sha256) evalSha256Blocklist.add(s.sha256);
      if (s.sourceUrl) {
        const slug = decodeURIComponent(s.sourceUrl.split('/').pop() || '')
          .replace(/^\d+px-/, '')
          .toLowerCase();
        if (slug.length > 6) evalFilenameSlugs.add(slug);
      }
    }
    console.log(`[ZERO-LEAKAGE] Loaded ${evalSha256Blocklist.size} eval SHA-256 hashes & ${evalFilenameSlugs.size} slugs to block.`);
  } catch (err) {
    console.warn('[WARN] Could not load eval blocklist:', err instanceof Error ? err.message : err);
  }
}

async function saveNormalizedImage(
  cropId: string,
  diseaseId: string,
  sourceTag: string,
  rawBuffer: Buffer
): Promise<boolean> {
  if (cropId !== '_non_leaf' && !VALID_TAXONOMY.has(`${cropId}::${diseaseId}`)) {
    return false;
  }
  if (isClassFull(cropId, diseaseId)) return false;
  if (!rawBuffer || rawBuffer.length < 1500) return false;

  const rawSha = crypto.createHash('sha256').update(rawBuffer).digest('hex');
  if (evalSha256Blocklist.has(rawSha) || seenSha256.has(rawSha)) return false;

  try {
    const img = sharp(rawBuffer).rotate();
    const meta = await img.metadata();
    if (!meta.width || !meta.height || Math.min(meta.width, meta.height) < 96) {
      return false;
    }

    if (cropId === '_non_leaf') {
      const { data } = await sharp(rawBuffer)
        .rotate()
        .resize(64, 64, { fit: 'fill' })
        .removeAlpha()
        .raw()
        .toBuffer({ resolveWithObject: true });
      let greenPx = 0;
      for (let i = 0; i < data.length; i += 3) {
        if (data[i + 1] > data[i] * 1.04 && data[i + 1] > data[i + 2] * 1.06 && data[i + 1] > 45) greenPx++;
      }
      if (greenPx / (64 * 64) > 0.12) return false;
    }

    const resized = await img
      .resize({ width: 512, height: 512, fit: 'inside', withoutEnlargement: true })
      .jpeg({ quality: 88 })
      .toBuffer();

    const resizedSha = crypto.createHash('sha256').update(resized).digest('hex');
    if (evalSha256Blocklist.has(resizedSha)) return false;

    const destDir = path.join(ROOT_DIR, cropId, diseaseId);
    await fs.mkdir(destDir, { recursive: true });
    const outPath = path.join(destDir, `${sourceTag}_${rawSha.slice(0, 12)}.jpg`);
    try {
      await fs.access(outPath);
      seenSha256.add(rawSha);
      return false;
    } catch {
      // new image
    }
    await fs.writeFile(outPath, resized);
    seenSha256.add(rawSha);
    if (cropId === '_non_leaf') nonLeafCount++;
    else classCounts.set(`${cropId}::${diseaseId}`, (classCounts.get(`${cropId}::${diseaseId}`) || 0) + 1);
    return true;
  } catch {
    return false;
  }
}

async function importHyparquet() {
  const modPath = '/tmp/hp/node_modules/hyparquet/src/node.js';
  return await import(modPath);
}

function mapLabelRow(job: HfDatasetJob, row: Record<string, unknown>, labelNames: string[]) {
  const rawIdx = row.label;
  const labelStr =
    typeof rawIdx === 'number' || typeof rawIdx === 'bigint'
      ? labelNames[Number(rawIdx)] ?? String(rawIdx)
      : String(rawIdx ?? '');
  if (job.mapRow) return job.mapRow(row, labelStr);
  if (job.rules) {
    for (const r of job.rules) {
      if (r.match.test(labelStr.trim())) return { cropId: r.cropId, diseaseId: r.diseaseId };
    }
  }
  return null;
}

async function processHfJobRange(job: HfDatasetJob) {
  if (FORBIDDEN_REPOS.has(job.repo)) {
    console.log(`  [FORBIDDEN SKIP] ${job.repo}`);
    return;
  }
  let added = 0;
  const perJobAdded = new Map<string, number>();
  const tag = job.repo.split('/')[1].replace(/[^a-zA-Z0-9]/g, '').slice(0, 14);
  try {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const hp = (await importHyparquet()) as any;
    const treeUrl = `https://huggingface.co/api/datasets/${job.repo}/tree/main/${job.subdir}`;
    const treeRes = await fetch(treeUrl, {
      headers: { 'User-Agent': 'LeafGridGatherer/2.1' },
      signal: AbortSignal.timeout(12000),
    });
    if (!treeRes.ok) {
      console.log(`  [HF SKIP] ${job.repo}/${job.subdir} HTTP ${treeRes.status}`);
      return;
    }
    const entries = (await treeRes.json()) as Array<{ path: string; size?: number }>;
    const shards = entries
      .filter((e) => e.path.endsWith('.parquet'))
      .sort((a, b) => a.path.localeCompare(b.path));
    if (shards.length === 0) {
      console.log(`  [HF SKIP] ${job.repo}/${job.subdir} no parquet shards`);
      return;
    }

    let chosenShards = shards;
    if (job.preferredShards && shards.length > 0) {
      chosenShards = job.preferredShards
        .filter((idx) => idx >= 0 && idx < shards.length)
        .map((idx) => shards[idx]);
    } else if (shards.length > 2) {
      chosenShards = [shards[0], shards[Math.floor(shards.length / 2)], shards[shards.length - 1]];
    }

    for (const shard of chosenShards) {
      const url = `https://huggingface.co/datasets/${job.repo}/resolve/main/${shard.path}`;
      const headRes = await fetch(url, {
        method: 'HEAD',
        headers: { 'User-Agent': 'LeafGridGatherer/2.1' },
        signal: AbortSignal.timeout(12000),
      });
      if (!headRes.ok) continue;
      const byteLength = Number(headRes.headers.get('content-length') || 0);
      if (!byteLength) continue;

      const rawBuf = {
        byteLength,
        slice: async (start: number, end?: number) => {
          const e = end !== undefined ? end - 1 : byteLength - 1;
          const rr = await fetch(url, {
            headers: { 'User-Agent': 'LeafGridGatherer/2.1', Range: `bytes=${start}-${e}` },
            signal: AbortSignal.timeout(75000),
          });
          if (!rr.ok && rr.status !== 206) throw new Error(`HTTP ${rr.status}`);
          return await rr.arrayBuffer();
        },
      };
      const file = hp.cachedAsyncBuffer ? hp.cachedAsyncBuffer(rawBuf) : rawBuf;
      const meta = await hp.parquetMetadataAsync(file);
      const hfMeta = (meta.key_value_metadata || []).find((k: { key?: string }) => k.key === 'huggingface');
      const feats = hfMeta ? JSON.parse(hfMeta.value)?.info?.features : {};
      const labelNames: string[] = feats?.label?.names || job.fallbackLabelNames || [];
      const schemaNames = new Set<string>((meta.schema || []).map((s: { name?: string }) => s.name || ''));
      const lightCols = ['label', job.cropTypeField, job.plantPartField].filter(
        (c): c is string => Boolean(c) && schemaNames.has(c!)
      );
      if (lightCols.length === 0) continue;

      const lightRows: Record<string, unknown>[] = [];
      await hp.parquetRead({
        file,
        columns: lightCols,
        rowFormat: 'object',
        onComplete: (rows: unknown[]) => lightRows.push(...(rows as Record<string, unknown>[])),
      });

      const wantedByClass = new Map<string, number[]>();
      for (let i = 0; i < lightRows.length; i++) {
        const mapped = mapLabelRow(job, lightRows[i], labelNames);
        if (!mapped || isClassFull(mapped.cropId, mapped.diseaseId)) continue;
        if (mapped.cropId !== '_non_leaf' && !VALID_TAXONOMY.has(`${mapped.cropId}::${mapped.diseaseId}`)) continue;
        const k = `${mapped.cropId}::${mapped.diseaseId}`;
        if (job.perClassCap && (perJobAdded.get(k) || 0) >= job.perClassCap) continue;
        const list = wantedByClass.get(k) || [];
        list.push(i);
        wantedByClass.set(k, list);
      }
      if (wantedByClass.size === 0) continue;

      const rowToMapped = new Map<number, { cropId: string; diseaseId: string }>();
      for (const [key, indices] of wantedByClass.entries()) {
        const [cropId, diseaseId] = key.split('::');
        const cap = job.perClassCap ? job.perClassCap - (perJobAdded.get(key) || 0) : maxForClass(cropId, diseaseId);
        const need =
          cropId === '_non_leaf'
            ? Math.min(40, MAX_NON_LEAF - nonLeafCount)
            : Math.min(cap, Math.max(0, maxForClass(cropId, diseaseId) - getClassCount(cropId, diseaseId) + 2));
        if (need <= 0) continue;
        const step = Math.max(1, Math.floor(indices.length / need));
        let picked = 0;
        for (let i = 0; i < indices.length && picked < need; i += step) {
          rowToMapped.set(indices[i], { cropId, diseaseId });
          picked++;
        }
      }

      let rgOffset = 0;
      for (const rg of meta.row_groups) {
        const rgCount = Number(rg.num_rows || 0);
        const rgStart = rgOffset;
        const rgEnd = rgOffset + rgCount;
        rgOffset = rgEnd;

        const needed = Array.from(rowToMapped.keys()).filter((idx) => idx >= rgStart && idx < rgEnd);
        if (needed.length === 0) continue;

        const chunkRows: Array<{ image?: { bytes?: Uint8Array | Buffer } }> = [];
        await hp.parquetRead({
          file,
          columns: ['image'],
          rowStart: rgStart,
          rowEnd: rgEnd,
          rowFormat: 'object',
          utf8: false,
          onComplete: (rows: unknown[]) =>
            chunkRows.push(...(rows as Array<{ image?: { bytes?: Uint8Array | Buffer } }>)),
        });

        for (const rIdx of needed) {
          const mapped = rowToMapped.get(rIdx);
          if (!mapped || isClassFull(mapped.cropId, mapped.diseaseId)) continue;
          const k = `${mapped.cropId}::${mapped.diseaseId}`;
          if (job.perClassCap && (perJobAdded.get(k) || 0) >= job.perClassCap) continue;
          const bytes = chunkRows[rIdx - rgStart]?.image?.bytes;
          if (!bytes || typeof bytes === 'string') continue;
          const buf = Buffer.isBuffer(bytes) ? bytes : Buffer.from(bytes);
          if (await saveNormalizedImage(mapped.cropId, mapped.diseaseId, tag, buf)) {
            added++;
            perJobAdded.set(k, (perJobAdded.get(k) || 0) + 1);
          }
        }
      }
    }
  } catch (err) {
    console.warn(`  [HF WARN] ${job.repo}:`, err instanceof Error ? err.message : err);
  }
  console.log(`  [HF] ${job.repo} -> +${added}`);
}

async function resolveGitHubSubtreeSha(repo: string, treeSha: string, name: string): Promise<string | null> {
  const res = await fetch(`https://api.github.com/repos/${repo}/git/trees/${treeSha}`, {
    headers: { 'User-Agent': 'LeafGridGatherer/2.1' },
    signal: AbortSignal.timeout(15000),
  });
  if (!res.ok) return null;
  const json = (await res.json()) as { tree?: Array<{ path?: string; type?: string; sha?: string }> };
  return json.tree?.find((n) => n.type === 'tree' && n.path === name)?.sha || null;
}

async function processGitHubTrees() {
  const byRepo = new Map<string, typeof GITHUB_FOLDER_JOBS>();
  for (const job of GITHUB_FOLDER_JOBS) {
    const arr = byRepo.get(job.repo) || [];
    arr.push(job);
    byRepo.set(job.repo, arr);
  }
  for (const [repo, jobs] of byRepo.entries()) {
    try {
      const tasks: Array<{ cropId: string; diseaseId: string; tag: string; url: string }> = [];
      const tag = repo.includes('PlantDoc') ? 'plantdoc' : 'plantvillage';
      if (repo.includes('PlantVillage-Dataset')) {
        const rawSha = await resolveGitHubSubtreeSha(repo, 'master', 'raw');
        const colorSha = rawSha ? await resolveGitHubSubtreeSha(repo, rawSha, 'color') : null;
        if (!colorSha) continue;
        const colorRes = await fetch(`https://api.github.com/repos/${repo}/git/trees/${colorSha}`, {
          headers: { 'User-Agent': 'LeafGridGatherer/2.1' },
          signal: AbortSignal.timeout(15000),
        });
        if (!colorRes.ok) continue;
        const colorJson = (await colorRes.json()) as { tree?: Array<{ path?: string; type?: string; sha?: string }> };
        const folderShaMap = new Map(
          (colorJson.tree || [])
            .filter((n) => n.type === 'tree' && n.path && n.sha)
            .map((n) => [`raw/color/${n.path!}`, n.sha!])
        );
        for (const job of jobs) {
          if (isClassFull(job.cropId, job.diseaseId)) continue;
          const folderSha = folderShaMap.get(job.folder);
          if (!folderSha) continue;
          const fRes = await fetch(`https://api.github.com/repos/${repo}/git/trees/${folderSha}`, {
            headers: { 'User-Agent': 'LeafGridGatherer/2.1' },
            signal: AbortSignal.timeout(15000),
          });
          if (!fRes.ok) continue;
          const fJson = (await fRes.json()) as { tree?: Array<{ path?: string; type?: string }> };
          const matches = (fJson.tree || [])
            .filter((n) => n.type === 'blob' && n.path && /\.(jpe?g|png)$/i.test(n.path))
            .map((n) => `${job.folder}/${n.path!}`);
          const stride = Math.max(1, Math.floor(matches.length / job.maxImages));
          let picked = 0;
          for (let i = 0; i < matches.length && picked < job.maxImages; i += stride) {
            const encodedPath = matches[i].split('/').map(encodeURIComponent).join('/');
            tasks.push({
              cropId: job.cropId,
              diseaseId: job.diseaseId,
              tag,
              url: `https://raw.githubusercontent.com/${repo}/${job.branch}/${encodedPath}`,
            });
            picked++;
          }
        }
      } else {
        const treeRes = await fetch(`https://api.github.com/repos/${repo}/git/trees/master?recursive=1`, {
          headers: { 'User-Agent': 'LeafGridGatherer/2.1' },
          signal: AbortSignal.timeout(20000),
        });
        if (!treeRes.ok) continue;
        const treeJson = (await treeRes.json()) as { tree?: Array<{ path?: string; type?: string }> };
        const allPaths = (treeJson.tree || [])
          .filter((n) => n.type === 'blob' && n.path && /\.(jpe?g|png)$/i.test(n.path))
          .map((n) => n.path!);
        for (const job of jobs) {
          if (job.folder.startsWith('test/')) continue; // hard safety guard!
          if (isClassFull(job.cropId, job.diseaseId)) continue;
          const prefix = `${job.folder}/`;
          const matches = allPaths.filter((p) => p.startsWith(prefix));
          const stride = Math.max(1, Math.floor(matches.length / job.maxImages));
          let picked = 0;
          for (let i = 0; i < matches.length && picked < job.maxImages; i += stride) {
            const encodedPath = matches[i].split('/').map(encodeURIComponent).join('/');
            tasks.push({
              cropId: job.cropId,
              diseaseId: job.diseaseId,
              tag,
              url: `https://raw.githubusercontent.com/${repo}/${job.branch}/${encodedPath}`,
            });
            picked++;
          }
        }
      }
      let cursor = 0;
      let added = 0;
      await Promise.all(
        Array.from({ length: 12 }, async () => {
          while (true) {
            const idx = cursor++;
            if (idx >= tasks.length) break;
            const item = tasks[idx];
            if (isClassFull(item.cropId, item.diseaseId)) continue;
            try {
              const ir = await fetch(item.url, { signal: AbortSignal.timeout(12000) });
              if (!ir.ok) continue;
              const buf = Buffer.from(await ir.arrayBuffer());
              if (await saveNormalizedImage(item.cropId, item.diseaseId, item.tag, buf)) added++;
            } catch {
              // ignore timeout
            }
          }
        })
      );
      console.log(`  [GH] ${repo} -> +${added}`);
    } catch (err) {
      console.warn(`  [GH ERR] ${repo}:`, err instanceof Error ? err.message : err);
    }
  }
}

async function fetchWikimediaBatch() {
  const queries: Array<{ cropId: string; diseaseId: string; query: string; limit: number }> = [
    // Missing/thin taxonomy classes (zero eval URL overlap enforced!)
    { cropId: 'wheat', diseaseId: 'yellow_stripe_rust', query: 'Puccinia striiformis wheat leaf', limit: 22 },
    { cropId: 'wheat', diseaseId: 'brown_rust', query: 'Puccinia triticina wheat leaf rust', limit: 22 },
    { cropId: 'wheat', diseaseId: 'stem_rust', query: 'Puccinia graminis wheat stem rust', limit: 20 },
    { cropId: 'wheat', diseaseId: 'septoria_tritici_blotch', query: 'Zymoseptoria tritici wheat leaf blotch', limit: 20 },
    { cropId: 'wheat', diseaseId: 'powdery_mildew', query: 'Blumeria graminis wheat leaf', limit: 18 },
    { cropId: 'wheat', diseaseId: 'healthy', query: 'Triticum aestivum green leaves field', limit: 20 },
    { cropId: 'mustard', diseaseId: 'healthy', query: 'Brassica juncea leaf', limit: 24 },
    { cropId: 'mustard', diseaseId: 'alternaria_blight', query: 'Alternaria brassicae leaf', limit: 20 },
    { cropId: 'mustard', diseaseId: 'white_rust', query: 'Albugo candida Brassica leaf', limit: 18 },
    { cropId: 'litchi', diseaseId: 'healthy', query: 'Litchi chinensis leaves', limit: 26 },
    { cropId: 'litchi', diseaseId: 'anthracnose', query: 'Litchi chinensis foliage', limit: 20 },
    { cropId: 'bitter_gourd', diseaseId: 'healthy', query: 'Momordica charantia leaf', limit: 26 },
    { cropId: 'bitter_gourd', diseaseId: 'downy_mildew', query: 'Momordica charantia vine leaves', limit: 18 },
    { cropId: 'cabbage', diseaseId: 'healthy', query: 'Brassica oleracea capitata leaf', limit: 24 },
    { cropId: 'cabbage', diseaseId: 'black_rot', query: 'Xanthomonas campestris cabbage leaf', limit: 20 },
    { cropId: 'radish', diseaseId: 'healthy', query: 'Raphanus sativus leaves', limit: 20 },
    { cropId: 'radish', diseaseId: 'black_rot', query: 'Xanthomonas campestris radish', limit: 16 },
    { cropId: 'turnip', diseaseId: 'healthy', query: 'Brassica rapa leaf', limit: 22 },
    { cropId: 'banana', diseaseId: 'black_sigatoka', query: 'Mycosphaerella fijiensis banana leaf', limit: 20 },
    { cropId: 'banana', diseaseId: 'yellow_sigatoka', query: 'Mycosphaerella musicola banana leaf', limit: 18 },
    { cropId: 'potato', diseaseId: 'late_blight', query: 'Phytophthora infestans potato leaf', limit: 20 },
    { cropId: 'potato', diseaseId: 'healthy', query: 'Solanum tuberosum leaf', limit: 20 },
    { cropId: 'potato', diseaseId: 'leafroll_virus', query: 'Potato leafroll virus', limit: 18 },
    { cropId: 'cucumber', diseaseId: 'powdery_mildew', query: 'powdery mildew cucumber leaf', limit: 20 },
    { cropId: 'cucumber', diseaseId: 'angular_leaf_spot', query: 'Pseudomonas syringae lachrymans cucumber', limit: 16 },
    { cropId: 'pumpkin', diseaseId: 'powdery_mildew', query: 'powdery mildew Cucurbita leaf', limit: 20 },
    { cropId: 'papaya', diseaseId: 'healthy', query: 'Carica papaya leaves', limit: 22 },
    { cropId: 'okra', diseaseId: 'healthy', query: 'Abelmoschus esculentus leaf', limit: 22 },
    { cropId: 'zucchini', diseaseId: 'healthy', query: 'Cucurbita pepo leaf', limit: 22 },
    { cropId: 'bean', diseaseId: 'bean_rust', query: 'Uromyces appendiculatus bean leaf', limit: 18 },
    { cropId: 'cotton', diseaseId: 'powdery_mildew', query: 'Ramularia areola cotton leaf', limit: 18 },
    { cropId: 'sugarcane', diseaseId: 'smut', query: 'Sporisorium scitamineum sugarcane', limit: 16 },
    { cropId: 'chili', diseaseId: 'anthracnose', query: 'Colletotrichum capsici leaf', limit: 18 },
    { cropId: 'chili', diseaseId: 'leaf_curl_virus', query: 'Chili leaf curl virus', limit: 18 },
    { cropId: 'rice', diseaseId: 'bacterial_leaf_blight', query: 'Xanthomonas oryzae rice leaf', limit: 20 },
    { cropId: 'rice', diseaseId: 'blast', query: 'Magnaporthe oryzae rice blast leaf', limit: 20 },
    { cropId: 'rice', diseaseId: 'brown_spot', query: 'Bipolaris oryzae rice brown spot', limit: 18 },
  ];

  // Everyday non-leaf queries for rock-solid gate head
  const nonLeafQueries = [
    'red brick wall texture',
    'river pebbles stones',
    'human palm hand close up',
    'tree trunk bark close up',
    'dry cracked soil texture',
    'ceramic coffee mug table',
    'wooden planks texture',
    'asphalt road pavement',
    'sunflower blossom closeup',
    'hibiscus red flower closeup',
    'terracotta clay tile floor',
    'concrete cement sidewalk texture',
    'blue sky white clouds daylight',
    'apple banana mango market fruit pile',
    'empty clay plant pot soil',
    'laptop keyboard wooden desk',
  ];

  let added = 0;
  for (const job of queries) {
    if (!VALID_TAXONOMY.has(`${job.cropId}::${job.diseaseId}`)) continue;
    if (isClassFull(job.cropId, job.diseaseId)) continue;
    try {
      const api = `https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch=${encodeURIComponent(
        job.query
      )}&gsrlimit=${job.limit}&prop=imageinfo&iiprop=url|mime&iiurlwidth=512&format=json&origin=*`;
      const r = await fetch(api, { headers: { 'User-Agent': 'LeafGridGatherer/2.1 (https://leafgrid.app)' } });
      if (!r.ok) continue;
      const j = (await r.json()) as {
        query?: { pages?: Record<string, { title?: string; imageinfo?: Array<{ thumburl?: string; url?: string; mime?: string }> }> };
      };
      for (const p of Object.values(j.query?.pages || {})) {
        if (isClassFull(job.cropId, job.diseaseId)) break;
        const title = (p.title || '').replace(/^File:/, '').toLowerCase();
        if (/conidia|spore|microscop|diagram|illustration|drawing|sketch|chart|herbarium|seed|map|svg/i.test(title)) continue;
        const info = p.imageinfo?.[0];
        const imgUrl = info?.thumburl || info?.url;
        if (!imgUrl || !info?.mime?.startsWith('image/')) continue;
        const slug = decodeURIComponent(imgUrl.split('/').pop() || '').replace(/^\d+px-/, '').toLowerCase();
        if (
          BENCHMARK_EXCLUSION_SLUGS.has(slug) ||
          evalFilenameSlugs.has(slug) ||
          BENCHMARK_EXCLUSION_SLUGS.has(title.replace(/ /g, '_')) ||
          evalFilenameSlugs.has(title.replace(/ /g, '_'))
        ) {
          continue;
        }
        try {
          const ir = await fetch(imgUrl, {
            headers: { 'User-Agent': 'LeafGridGatherer/2.1 (https://leafgrid.app)' },
            signal: AbortSignal.timeout(10000),
          });
          if (!ir.ok) continue;
          const buf = Buffer.from(await ir.arrayBuffer());
          if (await saveNormalizedImage(job.cropId, job.diseaseId, 'wikifield', buf)) added++;
        } catch {
          // ignore
        }
      }
      await new Promise((res) => setTimeout(res, 100));
    } catch {
      // ignore
    }
  }

  let nlAdded = 0;
  for (const q of nonLeafQueries) {
    if (nonLeafCount >= MAX_NON_LEAF) break;
    try {
      const api = `https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch=${encodeURIComponent(
        q
      )}&gsrlimit=12&prop=imageinfo&iiprop=url|mime&iiurlwidth=512&format=json&origin=*`;
      const r = await fetch(api, { headers: { 'User-Agent': 'LeafGridGatherer/2.1 (https://leafgrid.app)' } });
      if (!r.ok) continue;
      const j = (await r.json()) as {
        query?: { pages?: Record<string, { imageinfo?: Array<{ thumburl?: string; url?: string; mime?: string }> }> };
      };
      for (const p of Object.values(j.query?.pages || {})) {
        if (nonLeafCount >= MAX_NON_LEAF) break;
        const info = p.imageinfo?.[0];
        const imgUrl = info?.thumburl || info?.url;
        if (!imgUrl || !info?.mime?.startsWith('image/')) continue;
        try {
          const ir = await fetch(imgUrl, {
            headers: { 'User-Agent': 'LeafGridGatherer/2.1 (https://leafgrid.app)' },
            signal: AbortSignal.timeout(10000),
          });
          if (!ir.ok) continue;
          const buf = Buffer.from(await ir.arrayBuffer());
          if (await saveNormalizedImage('_non_leaf', 'everyday_objects', 'wiki', buf)) nlAdded++;
        } catch {
          // ignore
        }
      }
      await new Promise((res) => setTimeout(res, 100));
    } catch {
      // ignore
    }
  }
  console.log(`  [WIKI] +${added} field crop images, +${nlAdded} non-leaf images`);
}

async function loadExistingCounts() {
  try {
    const crops = await fs.readdir(ROOT_DIR);
    for (const cropId of crops) {
      const cropPath = path.join(ROOT_DIR, cropId);
      if (!(await fs.stat(cropPath)).isDirectory()) continue;
      const diseases = await fs.readdir(cropPath);
      for (const diseaseId of diseases) {
        const dPath = path.join(cropPath, diseaseId);
        if (!(await fs.stat(dPath)).isDirectory()) continue;
        const files = (await fs.readdir(dPath)).filter((f) => f.endsWith('.jpg'));
        if (cropId === '_non_leaf') nonLeafCount += files.length;
        else classCounts.set(`${cropId}::${diseaseId}`, files.length);
      }
    }
    const total = Array.from(classCounts.values()).reduce((s, c) => s + c, 0) + nonLeafCount;
    console.log(`[RESUME] Found ${total} existing images across ${classCounts.size} leaf classes.`);
  } catch {
    // empty
  }
}

function isJobSatisfied(job: HfDatasetJob): boolean {
  if (job.repo.includes('bean_cowpea')) {
    return (
      isClassFull('bean', 'healthy') &&
      isClassFull('bean', 'bean_rust') &&
      isClassFull('bean', 'mosaic_virus') &&
      isClassFull('yardlong_bean', 'healthy') &&
      isClassFull('yardlong_bean', 'mosaic_virus') &&
      isClassFull('yardlong_bean', 'bean_rust')
    );
  }
  if (job.repo.includes('guava_disease')) {
    return (
      isClassFull('guava', 'anthracnose') &&
      isClassFull('guava', 'canker') &&
      isClassFull('guava', 'healthy') &&
      isClassFull('guava', 'red_rust')
    );
  }
  if (!job.rules) return false;
  return job.rules.every((r) => isClassFull(r.cropId, r.diseaseId));
}

async function processHfJobGentleApi(job: HfDatasetJob) {
  if (FORBIDDEN_REPOS.has(job.repo)) return;
  if (isJobSatisfied(job)) {
    console.log(`  [SKIP FULL] ${job.repo}`);
    return;
  }

  let cfg = 'default';
  let spl = 'train';
  try {
    const spRes = await fetch(
      `https://datasets-server.huggingface.co/splits?dataset=${encodeURIComponent(job.repo)}`,
      { headers: { 'User-Agent': 'LeafGridGatherer/2.1' }, signal: AbortSignal.timeout(10000) }
    );
    if (spRes.ok) {
      const spJson = (await spRes.json()) as { splits?: Array<{ config?: string; split?: string }> };
      const picked =
        spJson.splits?.find((s) => s.config === job.subdir && s.split === 'train') ||
        spJson.splits?.find((s) => s.split === 'train') ||
        spJson.splits?.[0];
      if (picked?.config && picked?.split) {
        cfg = picked.config;
        spl = picked.split;
      }
    }
  } catch {
    // default
  }

  const fetchWindow = async (offset: number, length: number) => {
    const u = `https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent(
      job.repo
    )}&config=${encodeURIComponent(cfg)}&split=${encodeURIComponent(spl)}&offset=${offset}&length=${length}`;
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const res = await fetch(u, {
          headers: { 'User-Agent': 'LeafGridGatherer/2.1' },
          signal: AbortSignal.timeout(15000),
        });
        if (res.ok) return res;
        if (res.status === 429) {
          await new Promise((r) => setTimeout(r, 8000 + attempt * 7000));
          continue;
        }
        if (res.status === 500 || res.status === 503) {
          await new Promise((r) => setTimeout(r, 1500));
          continue;
        }
        return res;
      } catch {
        await new Promise((r) => setTimeout(r, 1000));
      }
    }
    return null;
  };

  type RowsPayload = {
    features?: Array<{ name?: string; type?: { names?: string[] } }>;
    rows?: Array<{ row?: Record<string, unknown> & { image?: { src?: string } } }>;
    num_rows_total?: number;
  };

  const headRes = await fetchWindow(0, 100);
  if (!headRes || !headRes.ok) {
    console.log(`  [HF SKIP] ${job.repo} HTTP ${headRes?.status ?? 'timeout'}`);
    return;
  }
  let headJson: RowsPayload;
  try {
    headJson = (await headRes.json()) as RowsPayload;
  } catch {
    console.log(`  [HF SKIP] ${job.repo} JSON timeout`);
    return;
  }
  const totalRows = Math.max(headJson.num_rows_total || headJson.rows?.length || 0, 0);
  const labelFeat = headJson.features?.find((f) => f.name === 'label');
  const labelNames = labelFeat?.type?.names || job.fallbackLabelNames || [];

  const offsets = [0];
  if (totalRows > 100) {
    const numSlices = Math.min(8, Math.ceil((totalRows - 100) / 100));
    const maxStart = Math.max(100, totalRows - 100);
    for (let i = 1; i <= numSlices; i++) {
      offsets.push(Math.min(maxStart, Math.floor((i * maxStart) / numSlices)));
    }
  }

  const tag = job.repo.split('/')[1].replace(/[^a-zA-Z0-9]/g, '').slice(0, 14);
  const downloadTasks: Array<{ cropId: string; diseaseId: string; src: string }> = [];
  const collectFromRows = (rows: RowsPayload['rows']) => {
    for (const entry of rows || []) {
      const row = entry.row;
      if (!row) continue;
      const src = row.image?.src;
      if (!src || !src.startsWith('https://')) continue;
      const mapped = mapLabelRow(job, row, labelNames);
      if (!mapped || isClassFull(mapped.cropId, mapped.diseaseId)) continue;
      if (mapped.cropId !== '_non_leaf' && !VALID_TAXONOMY.has(`${mapped.cropId}::${mapped.diseaseId}`)) continue;
      downloadTasks.push({ cropId: mapped.cropId, diseaseId: mapped.diseaseId, src });
    }
  };
  collectFromRows(headJson.rows);

  for (let i = 1; i < offsets.length; i++) {
    if (isJobSatisfied(job)) break;
    await new Promise((r) => setTimeout(r, 420));
    const r = await fetchWindow(offsets[i], 100);
    if (r && r.ok) {
      try {
        const j = (await r.json()) as RowsPayload;
        collectFromRows(j.rows);
      } catch {
        // skip slow window
      }
    }
  }

  let added = 0;
  const perJobAdded = new Map<string, number>();
  let cursor = 0;
  await Promise.all(
    Array.from({ length: 12 }, async () => {
      while (true) {
        const idx = cursor++;
        if (idx >= downloadTasks.length) break;
        const item = downloadTasks[idx];
        if (isClassFull(item.cropId, item.diseaseId)) continue;
        const k = `${item.cropId}::${item.diseaseId}`;
        if (job.perClassCap && (perJobAdded.get(k) || 0) >= job.perClassCap) continue;
        try {
          const ir = await fetch(item.src, {
            headers: { 'User-Agent': 'LeafGridGatherer/2.1' },
            signal: AbortSignal.timeout(10000),
          });
          if (!ir.ok) continue;
          const buf = Buffer.from(await ir.arrayBuffer());
          if (await saveNormalizedImage(item.cropId, item.diseaseId, tag, buf)) {
            added++;
            perJobAdded.set(k, (perJobAdded.get(k) || 0) + 1);
          }
        } catch {
          // ignore timeout
        }
      }
    })
  );
  console.log(`  [HF] ${job.repo} (${totalRows} rows) -> +${added}`);
}

async function main() {
  const t0 = Date.now();
  const fresh = process.argv.includes('--fresh');
  const skipGh = process.argv.includes('--skip-gh');
  const skipWiki = process.argv.includes('--skip-wiki');
  console.log('=== LeafGrid v2.1 Balanced Cross-Dataset Assembler (Zero-Leakage) ===');
  if (fresh) await fs.rm(ROOT_DIR, { recursive: true, force: true });
  await fs.mkdir(ROOT_DIR, { recursive: true });
  await loadExistingCounts();
  await loadEvalBlocklist();

  if (!skipGh) {
    console.log('\n[1/3] GitHub Trees (PlantVillage + PlantDoc TRAIN split ONLY)...');
    await processGitHubTrees();
  }

  if (!skipWiki) {
    console.log('\n[2/3] Wikimedia Commons (missing classes + diverse field & non-leaf)...');
    await fetchWikimediaBatch();
  }

  const skipGroupsArg = process.argv.find((a) => a.startsWith('--skip-groups='))?.split('=')[1] || '';
  const skipGroups = new Set(skipGroupsArg.split(',').map((s) => s.trim()).filter(Boolean));
  console.log('\n[3/3] HuggingFace Datasets Server API (polite slices + parallel CDN downloads)...');
  for (const job of HF_JOBS) {
    if (skipGroups.has(job.group)) continue;
    try {
      await processHfJobGentleApi(job);
    } catch (err) {
      console.warn(`  [HF ERR] ${job.repo}:`, err instanceof Error ? err.message : err);
    }
    await new Promise((r) => setTimeout(r, 350));
  }

  // Remove tiny noise classes (< 4 images) so classifier heads stay rock-solid
  let pruned = 0;
  for (const [k, count] of Array.from(classCounts.entries())) {
    if (count < 4) {
      const [cropId, diseaseId] = k.split('::');
      await fs.rm(path.join(ROOT_DIR, cropId, diseaseId), { recursive: true, force: true });
      classCounts.delete(k);
      pruned++;
    }
  }

  const rows = Array.from(classCounts.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  const cropsSet = new Set(rows.map(([k]) => k.split('::')[0]));
  const totalLeaf = rows.reduce((s, [, c]) => s + c, 0);
  console.log(`\n=== v2.1 Dataset Ready in ${((Date.now() - t0) / 1000).toFixed(1)}s ===`);
  console.log(`Crops: ${cropsSet.size}/37 | Classes: ${rows.length} (pruned ${pruned} <4-img classes) | Leaf imgs: ${totalLeaf} | Non-leaf: ${nonLeafCount} | Total: ${totalLeaf + nonLeafCount}`);
  await fs.writeFile(
    path.join(ROOT_DIR, 'inventory_v21.json'),
    JSON.stringify({ crops: Array.from(cropsSet).sort(), classCounts: Object.fromEntries(rows), nonLeafCount, totalLeaf }, null, 2),
    'utf8'
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
