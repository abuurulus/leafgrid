import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import sharp from 'sharp';

import { VERIFIED_WEB_BENCHMARK_CORPUS } from '../src/data/webBenchmarkCorpus';

const execFileAsync = promisify(execFile);

const ROOT_DIR = path.resolve(process.cwd(), '.training_data');
const MAX_PER_CLASS = 56;
const MAX_NON_LEAF = 320;
const seenSha256 = new Set<string>();
const BENCHMARK_EXCLUSION_SLUGS = new Set(
  VERIFIED_WEB_BENCHMARK_CORPUS.map((b) =>
    decodeURIComponent(b.imageUrl.split('/').pop() || '').replace(/^\d+px-/, '').toLowerCase()
  )
);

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
  mapRow?: (row: Record<string, unknown>, labelStr: string) => { cropId: string; diseaseId: string } | null;
  rules?: LabelMapRule[];
}

const HF_JOBS: HfDatasetJob[] = [
  // Rice + Banana + Black Gram
  {
    group: 'rice',
    repo: 'Project-AgML/rice_leaf_disease_classification',
    subdir: 'data',
    preferredShards: [0, 1],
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
    rules: [
      { match: /^healthy$/i, cropId: 'rice', diseaseId: 'healthy' },
      { match: /^rice blast$/i, cropId: 'rice', diseaseId: 'blast' },
      { match: /^rice tungro$/i, cropId: 'rice', diseaseId: 'tungro' },
      { match: /^insect$/i, cropId: 'rice', diseaseId: 'hispa' },
    ],
  },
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

  // Bean + Bottle Gourd + Cauliflower + Chili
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
      { match: /bacterial wilt/i, cropId: 'bean', diseaseId: 'common_bacterial_blight' },
    ],
  },
  {
    group: 'bottle_gourd',
    repo: 'InriaXagriscienceFM/bottle_gourd_cair_bgd_2025_annotated_for_bott_classification',
    subdir: 'data',
    preferredShards: [0],
    rules: [
      { match: /^anthracnose$/i, cropId: 'bottle_gourd', diseaseId: 'anthracnose' },
      { match: /^downy mildew$/i, cropId: 'bottle_gourd', diseaseId: 'downy_mildew' },
      { match: /^healthy leaf$/i, cropId: 'bottle_gourd', diseaseId: 'healthy' },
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
    group: 'rice',
    repo: 'Project-AgML/rice_leaf_disease_classification_bd',
    subdir: 'data',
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
    rules: [
      { match: /^(Brown Spot|Browon Spot)$/i, cropId: 'rice', diseaseId: 'brown_spot' },
      { match: /^Rice Blast$/i, cropId: 'rice', diseaseId: 'blast' },
      { match: /^(Rice Tungro|Rice Turgro)$/i, cropId: 'rice', diseaseId: 'tungro' },
      { match: /^(Sheath Blight|Shath Blight)$/i, cropId: 'rice', diseaseId: 'sheath_blight' },
    ],
  },
  {
    group: 'rice',
    repo: 'InriaXagriscienceFM/riceleafdiseases_classification',
    subdir: 'data',
    rules: [
      { match: /^Bacterialblight$/i, cropId: 'rice', diseaseId: 'bacterial_leaf_blight' },
      { match: /^Brownspot$/i, cropId: 'rice', diseaseId: 'brown_spot' },
      { match: /^Leafsmut$/i, cropId: 'rice', diseaseId: 'leaf_smut' },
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

  // Cotton + Cucumber + Eggplant + Groundnut
  {
    group: 'cotton',
    repo: 'Project-AgML/cotton_leaf_disease_classification_bangladesh_2',
    subdir: 'raw',
    rules: [
      { match: /bacterial blight/i, cropId: 'cotton', diseaseId: 'bacterial_blight' },
      { match: /healthy leaf/i, cropId: 'cotton', diseaseId: 'healthy' },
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
    group: 'eggplant',
    repo: 'Project-AgML/eggplant_leaf_disease_classification',
    subdir: 'raw',
    rules: [
      { match: /^cercospora leaf spot$/i, cropId: 'eggplant', diseaseId: 'cercospora_leaf_spot' },
      { match: /^fresh eggplant leaf$/i, cropId: 'eggplant', diseaseId: 'healthy' },
      { match: /^(aphids|flea beetles)$/i, cropId: 'eggplant', diseaseId: 'insect_pest_damage' },
      { match: /^tobacco mosaic virus$/i, cropId: 'eggplant', diseaseId: 'mosaic_virus' },
      { match: /^leaf wilt$/i, cropId: 'eggplant', diseaseId: 'verticillium_wilt' },
      { match: /^(fresh eggplant|defect eggplant)$/i, cropId: '_non_leaf', diseaseId: 'eggplant_fruit' },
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

  // Guava + Jackfruit + Jute + Lemon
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

  // Maize + Malabar Spinach + Mango + Moringa
  {
    group: 'maize',
    repo: 'Project-AgML/corn_maize_leaf_disease',
    subdir: 'data',
    fallbackLabelNames: ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy'],
    rules: [
      { match: /^blight$/i, cropId: 'maize', diseaseId: 'northern_corn_leaf_blight' },
      { match: /^common_rust$/i, cropId: 'maize', diseaseId: 'common_rust' },
      { match: /^gray_leaf_spot$/i, cropId: 'maize', diseaseId: 'gray_leaf_spot' },
      { match: /^healthy$/i, cropId: 'maize', diseaseId: 'healthy' },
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

  // Okra + Papaya + Potato + Pumpkin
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
    group: 'maize',
    repo: 'InriaXagriscienceFM/maize_corn_consolidated_corn_classification',
    subdir: 'data',
    rules: [
      { match: /^Common Rust$/i, cropId: 'maize', diseaseId: 'common_rust' },
      { match: /^Gray Leaf Spot$/i, cropId: 'maize', diseaseId: 'gray_leaf_spot' },
      { match: /^Healthy$/i, cropId: 'maize', diseaseId: 'healthy' },
      { match: /^Northern Leaf Blight$/i, cropId: 'maize', diseaseId: 'northern_corn_leaf_blight' },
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

  // Radish + Ridge Gourd + Snake Gourd + Sugarcane + Wheat + Fruits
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
    group: 'sugarcane',
    repo: 'Project-AgML/sugarcane_leaf_disease_classification',
    subdir: 'data',
    preferredShards: [0],
    rules: [
      { match: /^brownrust$/i, cropId: 'sugarcane', diseaseId: 'brown_rust' },
      { match: /^healthy$/i, cropId: 'sugarcane', diseaseId: 'healthy' },
      { match: /^smut$/i, cropId: 'sugarcane', diseaseId: 'smut' },
      { match: /^viral disease$/i, cropId: 'sugarcane', diseaseId: 'mosaic_virus' },
      { match: /^yellow leaf$/i, cropId: 'sugarcane', diseaseId: 'yellow_leaf_disease' },
    ],
  },
  {
    group: 'sugarcane',
    repo: 'InriaXagriscienceFM/sugarcane_leaf_classification',
    subdir: 'data',
    rules: [
      { match: /^BrownRust$/i, cropId: 'sugarcane', diseaseId: 'brown_rust' },
      { match: /^Healthy Leaves$/i, cropId: 'sugarcane', diseaseId: 'healthy' },
      { match: /^smut$/i, cropId: 'sugarcane', diseaseId: 'smut' },
      { match: /^Viral Disease$/i, cropId: 'sugarcane', diseaseId: 'mosaic_virus' },
      { match: /^Yellow Leaf$/i, cropId: 'sugarcane', diseaseId: 'yellow_leaf_disease' },
    ],
  },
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
    group: 'non_leaf',
    repo: 'Project-AgML/AFruitDB_fruit_grade_classification',
    subdir: 'data',
    preferredShards: [0],
    rules: [{ match: /.*/, cropId: '_non_leaf', diseaseId: 'fruit_crops' }],
  },
];

const GITHUB_FOLDER_JOBS = [
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Bacterial_spot', cropId: 'tomato', diseaseId: 'bacterial_spot', maxImages: 34 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Early_blight', cropId: 'tomato', diseaseId: 'early_blight', maxImages: 34 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Late_blight', cropId: 'tomato', diseaseId: 'late_blight', maxImages: 34 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Leaf_Mold', cropId: 'tomato', diseaseId: 'leaf_mold', maxImages: 38 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Septoria_leaf_spot', cropId: 'tomato', diseaseId: 'septoria_leaf_spot', maxImages: 38 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Spider_mites Two-spotted_spider_mite', cropId: 'tomato', diseaseId: 'spider_mites', maxImages: 42 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Target_Spot', cropId: 'tomato', diseaseId: 'target_spot', maxImages: 42 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus', cropId: 'tomato', diseaseId: 'yellow_leaf_curl_virus', maxImages: 38 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___Tomato_mosaic_virus', cropId: 'tomato', diseaseId: 'mosaic_virus', maxImages: 34 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Tomato___healthy', cropId: 'tomato', diseaseId: 'healthy', maxImages: 34 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Potato___Early_blight', cropId: 'potato', diseaseId: 'early_blight', maxImages: 24 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Potato___Late_blight', cropId: 'potato', diseaseId: 'late_blight', maxImages: 24 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Potato___healthy', cropId: 'potato', diseaseId: 'healthy', maxImages: 24 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Pepper,_bell___Bacterial_spot', cropId: 'chili', diseaseId: 'bacterial_leaf_spot', maxImages: 36 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Pepper,_bell___healthy', cropId: 'chili', diseaseId: 'healthy', maxImages: 24 },
  { repo: 'spMohanty/PlantVillage-Dataset', branch: 'master', folder: 'raw/color/Squash___Powdery_mildew', cropId: 'zucchini', diseaseId: 'powdery_mildew', maxImages: 42 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato leaf', cropId: 'tomato', diseaseId: 'healthy', maxImages: 16 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato Early blight leaf', cropId: 'tomato', diseaseId: 'early_blight', maxImages: 16 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato leaf late blight', cropId: 'tomato', diseaseId: 'late_blight', maxImages: 16 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato Septoria leaf spot', cropId: 'tomato', diseaseId: 'septoria_leaf_spot', maxImages: 14 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato leaf yellow virus', cropId: 'tomato', diseaseId: 'yellow_leaf_curl_virus', maxImages: 14 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato mold leaf', cropId: 'tomato', diseaseId: 'leaf_mold', maxImages: 14 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato leaf bacterial spot', cropId: 'tomato', diseaseId: 'bacterial_spot', maxImages: 16 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Tomato leaf mosaic virus', cropId: 'tomato', diseaseId: 'mosaic_virus', maxImages: 16 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Potato leaf early blight', cropId: 'potato', diseaseId: 'early_blight', maxImages: 18 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Potato leaf late blight', cropId: 'potato', diseaseId: 'late_blight', maxImages: 18 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Bell_pepper leaf', cropId: 'chili', diseaseId: 'healthy', maxImages: 18 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Bell_pepper leaf spot', cropId: 'chili', diseaseId: 'bacterial_leaf_spot', maxImages: 16 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Corn leaf blight', cropId: 'maize', diseaseId: 'northern_corn_leaf_blight', maxImages: 16 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Corn rust leaf', cropId: 'maize', diseaseId: 'common_rust', maxImages: 16 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Corn Gray leaf spot', cropId: 'maize', diseaseId: 'gray_leaf_spot', maxImages: 16 },
  { repo: 'pratikkayal/PlantDoc-Dataset', branch: 'master', folder: 'train/Squash Powdery mildew leaf', cropId: 'zucchini', diseaseId: 'powdery_mildew', maxImages: 12 },
];

const classCounts = new Map<string, number>();
let nonLeafCount = 0;

function getClassCount(cropId: string, diseaseId: string): number {
  if (cropId === '_non_leaf') return nonLeafCount;
  return classCounts.get(`${cropId}::${diseaseId}`) || 0;
}

function isClassFull(cropId: string, diseaseId: string): boolean {
  if (cropId === '_non_leaf') return nonLeafCount >= MAX_NON_LEAF;
  return getClassCount(cropId, diseaseId) >= MAX_PER_CLASS;
}

function isJobFullySatisfied(job: HfDatasetJob): boolean {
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

function mapLabelRow(job: HfDatasetJob, row: Record<string, unknown>, labelNames: string[]) {
  const rawIdx = row.label;
  const labelStr =
    typeof rawIdx === 'number' || typeof rawIdx === 'bigint'
      ? labelNames[Number(rawIdx)] ?? String(rawIdx)
      : String(rawIdx ?? '');

  if (job.mapRow) return job.mapRow(row, labelStr);
  if (job.rules) {
    for (const r of job.rules) {
      if (r.match.test(labelStr.trim())) {
        return { cropId: r.cropId, diseaseId: r.diseaseId };
      }
    }
  }
  return null;
}

async function saveNormalizedImage(
  cropId: string,
  diseaseId: string,
  sourceTag: string,
  rawBuffer: Buffer
): Promise<boolean> {
  if (isClassFull(cropId, diseaseId)) return false;
  if (!rawBuffer || rawBuffer.length < 1500) return false;

  const sha = crypto.createHash('sha256').update(rawBuffer).digest('hex');
  if (seenSha256.has(sha)) return false;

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
        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];
        if (g > r * 1.04 && g > b * 1.06 && g > 45) greenPx++;
      }
      if (greenPx / (64 * 64) > 0.12) return false;
    }

    const resized = await img
      .resize({ width: 512, height: 512, fit: 'inside', withoutEnlargement: true })
      .jpeg({ quality: 88 })
      .toBuffer();

    const destDir =
      cropId === '_non_leaf'
        ? path.join(ROOT_DIR, '_non_leaf', diseaseId)
        : path.join(ROOT_DIR, cropId, diseaseId);
    await fs.mkdir(destDir, { recursive: true });
    const outPath = path.join(destDir, `${sourceTag}_${sha.slice(0, 12)}.jpg`);
    try {
      await fs.access(outPath);
      seenSha256.add(sha);
      return false;
    } catch {
      // new image
    }
    await fs.writeFile(outPath, resized);

    seenSha256.add(sha);
    if (cropId === '_non_leaf') {
      nonLeafCount += 1;
    } else {
      const k = `${cropId}::${diseaseId}`;
      classCounts.set(k, (classCounts.get(k) || 0) + 1);
    }
    return true;
  } catch {
    return false;
  }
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
        if (cropId === '_non_leaf') {
          nonLeafCount += files.length;
        } else {
          classCounts.set(`${cropId}::${diseaseId}`, files.length);
        }
      }
    }
  } catch {
    // Directory empty
  }
}

async function processHfJob(job: HfDatasetJob, shardArg?: number[]) {
  if (isJobFullySatisfied(job)) {
    console.log(`  [SKIP FULL] ${job.repo}`);
    return;
  }

  let added = 0;
  const tag = job.repo.split('/')[1].slice(0, 14);
  const tmpFile = `/tmp/lg_${tag}_${Date.now()}.parquet`;

  try {
    const treeUrl = `https://huggingface.co/api/datasets/${job.repo}/tree/main/${job.subdir}`;
    const treeRes = await fetch(treeUrl, { headers: { 'User-Agent': 'LeafGridGatherer/1.0' } });
    if (!treeRes.ok) {
      console.log(`  [SKIP] ${job.repo}/${job.subdir} HTTP ${treeRes.status}`);
      return;
    }
    const entries = (await treeRes.json()) as Array<{ path: string; size?: number }>;
    const shards = entries
      .filter((e) => e.path.endsWith('.parquet'))
      .sort((a, b) => a.path.localeCompare(b.path));

    let chosenShards = shards;
    const targetShards = shardArg && shardArg.length > 0 ? shardArg : job.preferredShards;
    if (targetShards && shards.length > 0) {
      chosenShards = targetShards
        .filter((idx) => idx >= 0 && idx < shards.length)
        .map((idx) => shards[idx]);
    } else if (shards.length > 2) {
      chosenShards = [shards[0], shards[shards.length - 1]];
    }

    for (const shard of chosenShards) {
      if (isJobFullySatisfied(job)) break;
      const url = `https://huggingface.co/datasets/${job.repo}/resolve/main/${shard.path}`;
      const mb = Math.round((shard.size || 0) / 1048576);
      console.log(`  [DL] ${job.repo} -> ${path.basename(shard.path)} (${mb} MB)...`);

      try {
        await execFileAsync('curl', ['-fsSL', '--max-time', '220', '-o', tmpFile, url], {
          maxBuffer: 1024 * 1024,
        });
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const { asyncBufferFromFile, parquetMetadataAsync, parquetRead } = (await importHyparquet()) as any;
        const file = await asyncBufferFromFile(tmpFile);
        const meta = await parquetMetadataAsync(file);
        const hfMeta = (meta.key_value_metadata || []).find((k: { key?: string }) => k.key === 'huggingface');
        const feats = hfMeta ? JSON.parse(hfMeta.value)?.info?.features : {};
        const labelNames: string[] = feats?.label?.names || job.fallbackLabelNames || [];

        const schemaNames = new Set<string>((meta.schema || []).map((s: { name?: string }) => s.name || ''));
        const lightCols = ['label', job.cropTypeField, job.plantPartField].filter(
          (c): c is string => Boolean(c) && schemaNames.has(c!)
        );

        const wantedByClass = new Map<string, number[]>();
        const lightRows: Record<string, unknown>[] = [];
        if (lightCols.length > 0) {
          await parquetRead({
            file,
            columns: lightCols,
            rowFormat: 'object',
            onComplete: (rows: unknown[]) => lightRows.push(...(rows as Record<string, unknown>[])),
          });

          for (let i = 0; i < lightRows.length; i++) {
            const mapped = mapLabelRow(job, lightRows[i], labelNames);
            if (!mapped || isClassFull(mapped.cropId, mapped.diseaseId)) continue;
            const k = `${mapped.cropId}::${mapped.diseaseId}`;
            const list = wantedByClass.get(k) || [];
            list.push(i);
            wantedByClass.set(k, list);
          }
        }

        if (wantedByClass.size === 0) continue;

        const rowToMapped = new Map<number, { cropId: string; diseaseId: string }>();
        for (const [key, indices] of wantedByClass.entries()) {
          const [cropId, diseaseId] = key.split('::');
          const need =
            cropId === '_non_leaf'
              ? Math.min(45, MAX_NON_LEAF - nonLeafCount)
              : Math.max(0, MAX_PER_CLASS - getClassCount(cropId, diseaseId) + 3);
          if (need <= 0) continue;
          const step = Math.max(1, Math.floor(indices.length / need));
          let picked = 0;
          for (let i = 0; i < indices.length && picked < need; i += step) {
            rowToMapped.set(indices[i], { cropId, diseaseId });
            picked++;
          }
        }

        if (rowToMapped.size === 0) continue;

        let rgOffset = 0;
        for (const rg of meta.row_groups) {
          const rgCount = Number(rg.num_rows || 0);
          const rgStart = rgOffset;
          const rgEnd = rgOffset + rgCount;
          rgOffset = rgEnd;

          const neededInGroup: number[] = [];
          for (const rIdx of rowToMapped.keys()) {
            if (rIdx >= rgStart && rIdx < rgEnd) neededInGroup.push(rIdx);
          }
          if (neededInGroup.length === 0) continue;

          const chunkRows: Array<{ image?: { bytes?: Uint8Array | Buffer } }> = [];
          await parquetRead({
            file,
            columns: ['image'],
            rowStart: rgStart,
            rowEnd: rgEnd,
            rowFormat: 'object',
            utf8: false,
            onComplete: (rows: unknown[]) =>
              chunkRows.push(...(rows as Array<{ image?: { bytes?: Uint8Array | Buffer } }>)),
          });

          for (const rIdx of neededInGroup) {
            const mapped = rowToMapped.get(rIdx);
            if (!mapped || isClassFull(mapped.cropId, mapped.diseaseId)) continue;
            const localIdx = rIdx - rgStart;
            const bytes = chunkRows[localIdx]?.image?.bytes;
            if (!bytes || typeof bytes === 'string') continue;
            const buf = Buffer.isBuffer(bytes) ? bytes : Buffer.from(bytes);
            if (await saveNormalizedImage(mapped.cropId, mapped.diseaseId, tag, buf)) {
              added++;
            }
          }
        }
      } finally {
        await fs.rm(tmpFile, { force: true }).catch(() => {});
      }
    }
  } catch (err) {
    console.warn(`  [WARN] ${job.repo}:`, err instanceof Error ? err.message : err);
  }

  console.log(`  [HF] ${job.repo} -> +${added} images saved`);
}

async function processGitHubFolders() {
  for (const job of GITHUB_FOLDER_JOBS) {
    if (isClassFull(job.cropId, job.diseaseId)) continue;
    const apiUrl = `https://api.github.com/repos/${job.repo}/contents/${encodeURIComponent(job.folder)}?ref=${job.branch}`;
    try {
      const listRes = await fetch(apiUrl, { headers: { 'User-Agent': 'LeafGridGatherer/1.0' } });
      if (!listRes.ok) {
        console.warn(`  [GH SKIP] ${job.repo}/${job.folder} HTTP ${listRes.status}`);
        continue;
      }
      const files = (await listRes.json()) as Array<{ name: string; download_url?: string }>;
      const imageFiles = files.filter((f) => f.download_url && /\.(jpe?g|png)$/i.test(f.name));
      const stride = Math.max(1, Math.floor(imageFiles.length / job.maxImages));
      const picked: Array<{ name: string; download_url?: string }> = [];
      for (let i = 0; i < imageFiles.length && picked.length < job.maxImages; i += stride) {
        picked.push(imageFiles[i]);
      }

      let added = 0;
      let cursor = 0;
      await Promise.all(
        Array.from({ length: 8 }, async () => {
          while (true) {
            const idx = cursor++;
            if (idx >= picked.length || isClassFull(job.cropId, job.diseaseId)) break;
            const item = picked[idx];
            try {
              const r = await fetch(item.download_url!, { signal: AbortSignal.timeout(12000) });
              if (!r.ok) continue;
              const buf = Buffer.from(await r.arrayBuffer());
              const tag = job.repo.includes('PlantDoc') ? 'plantdoc' : 'plantvillage';
              if (await saveNormalizedImage(job.cropId, job.diseaseId, tag, buf)) {
                added++;
              }
            } catch {
              // ignore timeout
            }
          }
        })
      );
      console.log(`  [GH] ${job.repo.split('/')[1]} / ${job.cropId}/${job.diseaseId} -> +${added}`);
    } catch (err) {
      console.warn(`  [GH ERR] ${job.folder}:`, err instanceof Error ? err.message : err);
    }
  }
}

async function fetchEverydayNonLeaf() {
  const queries = [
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
  for (const q of queries) {
    if (nonLeafCount >= MAX_NON_LEAF) break;
    try {
      const api = `https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch=${encodeURIComponent(
        q
      )}&gsrlimit=8&prop=imageinfo&iiprop=url|mime&iiurlwidth=512&format=json&origin=*`;
      const r = await fetch(api, { headers: { 'User-Agent': 'LeafGridGatherer/1.0 (https://leafgrid.app)' } });
      if (!r.ok) continue;
      const j = (await r.json()) as {
        query?: {
          pages?: Record<string, { imageinfo?: Array<{ thumburl?: string; url?: string; mime?: string }> }>;
        };
      };
      const pages = Object.values(j.query?.pages || {});
      for (const p of pages) {
        if (nonLeafCount >= MAX_NON_LEAF) break;
        const info = p.imageinfo?.[0];
        const imgUrl = info?.thumburl || info?.url;
        if (!imgUrl || !info?.mime?.startsWith('image/')) continue;
        try {
          const ir = await fetch(imgUrl, {
            headers: { 'User-Agent': 'LeafGridGatherer/1.0 (https://leafgrid.app)' },
            signal: AbortSignal.timeout(10000),
          });
          if (!ir.ok) continue;
          const buf = Buffer.from(await ir.arrayBuffer());
          if (await saveNormalizedImage('_non_leaf', 'everyday_objects', 'wiki', buf)) {
            added++;
          }
        } catch {
          // ignore single timeout
        }
      }
      await new Promise((res) => setTimeout(res, 150));
    } catch {
      // ignore query failure
    }
  }
  console.log(`  [WIKI] everyday _non_leaf objects -> +${added} images saved`);
}

async function importHyparquet() {
  try {
    const tmpHpMod = '/tmp/hp/node_modules/hyparquet/src/node.js';
    return await import(tmpHpMod);
  } catch {
    const hpMod = 'hyparquet';
    return await import(hpMod);
  }
}

async function processHfJobRange(job: HfDatasetJob) {
  if (isJobFullySatisfied(job)) {
    console.log(`  [SKIP FULL] ${job.repo}`);
    return;
  }

  let added = 0;
  const tag = job.repo.split('/')[1].slice(0, 14);
  try {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const hp = (await importHyparquet()) as any;
    const treeUrl = `https://huggingface.co/api/datasets/${job.repo}/tree/main/${job.subdir}`;
    const treeRes = await fetch(treeUrl, {
      headers: { 'User-Agent': 'LeafGridGatherer/1.0' },
      signal: AbortSignal.timeout(12000),
    });
    if (!treeRes.ok) {
      console.log(`  [SKIP] ${job.repo}/${job.subdir} HTTP ${treeRes.status}`);
      return;
    }
    const entries = (await treeRes.json()) as Array<{ path: string; size?: number }>;
    const shards = entries
      .filter((e) => e.path.endsWith('.parquet'))
      .sort((a, b) => a.path.localeCompare(b.path));

    let chosenShards = shards;
    if (job.preferredShards && shards.length > 0) {
      chosenShards = job.preferredShards
        .filter((idx) => idx >= 0 && idx < shards.length)
        .map((idx) => shards[idx]);
    } else if (shards.length > 2) {
      chosenShards = [shards[0], shards[Math.floor(shards.length / 2)], shards[shards.length - 1]];
    }

    for (const shard of chosenShards) {
      if (isJobFullySatisfied(job)) break;
      const url = `https://huggingface.co/datasets/${job.repo}/resolve/main/${shard.path}`;
      const headRes = await fetch(url, {
        method: 'HEAD',
        headers: { 'User-Agent': 'LeafGridGatherer/1.0' },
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
            headers: {
              'User-Agent': 'LeafGridGatherer/1.0',
              Range: `bytes=${start}-${e}`,
            },
            signal: AbortSignal.timeout(90000),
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
        const k = `${mapped.cropId}::${mapped.diseaseId}`;
        const list = wantedByClass.get(k) || [];
        list.push(i);
        wantedByClass.set(k, list);
      }
      if (wantedByClass.size === 0) continue;

      const rowToMapped = new Map<number, { cropId: string; diseaseId: string }>();
      for (const [key, indices] of wantedByClass.entries()) {
        const [cropId, diseaseId] = key.split('::');
        const need =
          cropId === '_non_leaf'
            ? Math.min(45, MAX_NON_LEAF - nonLeafCount)
            : Math.max(0, MAX_PER_CLASS - getClassCount(cropId, diseaseId) + 3);
        if (need <= 0) continue;
        const step = Math.max(1, Math.floor(indices.length / need));
        let picked = 0;
        for (let i = 0; i < indices.length && picked < need; i += step) {
          rowToMapped.set(indices[i], { cropId, diseaseId });
          picked++;
        }
      }

      let rgOffset = 0;
      const rgTasks: Array<{ rgStart: number; rgEnd: number; needed: number[] }> = [];
      for (const rg of meta.row_groups) {
        const rgCount = Number(rg.num_rows || 0);
        const rgStart = rgOffset;
        const rgEnd = rgOffset + rgCount;
        rgOffset = rgEnd;
        const needed: number[] = [];
        for (const rIdx of rowToMapped.keys()) {
          if (rIdx >= rgStart && rIdx < rgEnd) needed.push(rIdx);
        }
        if (needed.length > 0) {
          rgTasks.push({ rgStart, rgEnd, needed });
        }
      }

      // Prioritize row groups with most distinct wanted samples; cap groups/shard for speed on huge shards
      const maxRg = byteLength > 250 * 1048576 ? 2 : 3;
      rgTasks.sort((a, b) => b.needed.length - a.needed.length);
      for (const task of rgTasks.slice(0, maxRg)) {
        if (isJobFullySatisfied(job)) break;
        const stillNeeded = task.needed.filter((rIdx) => {
          const m = rowToMapped.get(rIdx);
          return m && !isClassFull(m.cropId, m.diseaseId);
        });
        if (stillNeeded.length === 0) continue;

        const chunkRows: Array<{ image?: { bytes?: Uint8Array | Buffer } }> = [];
        await hp.parquetRead({
          file,
          columns: ['image'],
          rowStart: task.rgStart,
          rowEnd: task.rgEnd,
          rowFormat: 'object',
          utf8: false,
          onComplete: (rows: unknown[]) =>
            chunkRows.push(...(rows as Array<{ image?: { bytes?: Uint8Array | Buffer } }>)),
        });

        for (const rIdx of stillNeeded) {
          const mapped = rowToMapped.get(rIdx);
          if (!mapped || isClassFull(mapped.cropId, mapped.diseaseId)) continue;
          const bytes = chunkRows[rIdx - task.rgStart]?.image?.bytes;
          if (!bytes || typeof bytes === 'string') continue;
          const buf = Buffer.isBuffer(bytes) ? bytes : Buffer.from(bytes);
          if (await saveNormalizedImage(mapped.cropId, mapped.diseaseId, tag, buf)) {
            added++;
          }
        }
      }
    }
  } catch (err) {
    console.warn(`  [HF-RANGE WARN] ${job.repo}:`, err instanceof Error ? err.message : err);
  }
  console.log(`  [HF-RANGE] ${job.repo} -> +${added} saved`);
}

async function processHfJobGentleApi(job: HfDatasetJob) {
  if (isJobFullySatisfied(job)) {
    console.log(`  [SKIP FULL] ${job.repo}`);
    return;
  }

  let cfg = 'default';
  let spl = 'train';
  try {
    const spRes = await fetch(
      `https://datasets-server.huggingface.co/splits?dataset=${encodeURIComponent(job.repo)}`,
      { headers: { 'User-Agent': 'LeafGridGatherer/1.0' }, signal: AbortSignal.timeout(10000) }
    );
    if (spRes.ok) {
      const spJson = (await spRes.json()) as { splits?: Array<{ config?: string; split?: string }> };
      const picked = spJson.splits?.find((s) => s.split === 'train') || spJson.splits?.[0];
      if (picked?.config && picked?.split) {
        cfg = picked.config;
        spl = picked.split;
      }
    }
  } catch {
    // fallback default/train
  }

  const fetchWindow = async (offset: number, length: number) => {
    const u = `https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent(
      job.repo
    )}&config=${encodeURIComponent(cfg)}&split=${encodeURIComponent(spl)}&offset=${offset}&length=${length}`;
    for (let attempt = 0; attempt < 3; attempt++) {
      const res = await fetch(u, {
        headers: { 'User-Agent': 'LeafGridGatherer/1.0' },
        signal: AbortSignal.timeout(15000),
      });
      if (res.ok) return res;
      if (res.status === 429) {
        await new Promise((r) => setTimeout(r, 12000 + attempt * 8000));
        continue;
      }
      if (res.status === 500 || res.status === 503) {
        await new Promise((r) => setTimeout(r, 1500));
        continue;
      }
      return res;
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
    console.log(`  [HF-GENTLE SKIP] ${job.repo} HTTP ${headRes?.status ?? 'timeout'}`);
    return;
  }
  const headJson = (await headRes.json()) as RowsPayload;
  const totalRows = Math.max(headJson.num_rows_total || headJson.rows?.length || 0, 0);
  const labelFeat = headJson.features?.find((f) => f.name === 'label');
  const labelNames = labelFeat?.type?.names || job.fallbackLabelNames || [];

  const offsets = [0];
  if (totalRows > 100) {
    const numSlices = Math.min(9, Math.ceil((totalRows - 100) / 100));
    const maxStart = Math.max(100, totalRows - 100);
    for (let i = 1; i <= numSlices; i++) {
      offsets.push(Math.min(maxStart, Math.floor((i * maxStart) / numSlices)));
    }
  }

  const tag = job.repo.split('/')[1].slice(0, 14);
  let added = 0;
  const downloadTasks: Array<{ cropId: string; diseaseId: string; src: string }> = [];
  const collectFromRows = (rows: RowsPayload['rows']) => {
    for (const entry of rows || []) {
      const row = entry.row;
      if (!row) continue;
      const src = row.image?.src;
      if (!src || !src.startsWith('https://')) continue;
      const mapped = mapLabelRow(job, row, labelNames);
      if (!mapped || isClassFull(mapped.cropId, mapped.diseaseId)) continue;
      downloadTasks.push({ cropId: mapped.cropId, diseaseId: mapped.diseaseId, src });
    }
  };
  collectFromRows(headJson.rows);

  for (let i = 1; i < offsets.length; i++) {
    if (isJobFullySatisfied(job)) break;
    await new Promise((r) => setTimeout(r, 650));
    const r = await fetchWindow(offsets[i], 100).catch(() => null);
    if (r && r.ok) {
      const j = (await r.json()) as RowsPayload;
      collectFromRows(j.rows);
    }
  }

  let cursor = 0;
  await Promise.all(
    Array.from({ length: 10 }, async () => {
      while (true) {
        const idx = cursor++;
        if (idx >= downloadTasks.length) break;
        const item = downloadTasks[idx];
        if (isClassFull(item.cropId, item.diseaseId)) continue;
        try {
          const ir = await fetch(item.src, {
            headers: { 'User-Agent': 'LeafGridGatherer/1.0' },
            signal: AbortSignal.timeout(12000),
          });
          if (!ir.ok) continue;
          const buf = Buffer.from(await ir.arrayBuffer());
          if (await saveNormalizedImage(item.cropId, item.diseaseId, tag, buf)) {
            added++;
          }
        } catch {
          // ignore timeout
        }
      }
    })
  );

  console.log(`  [HF-GENTLE] ${job.repo} (${totalRows} rows) -> +${added} saved`);
}

async function resolveGitHubSubtreeSha(repo: string, treeSha: string, name: string): Promise<string | null> {
  const res = await fetch(`https://api.github.com/repos/${repo}/git/trees/${treeSha}`, {
    headers: { 'User-Agent': 'LeafGridGatherer/1.0' },
    signal: AbortSignal.timeout(15000),
  });
  if (!res.ok) return null;
  const json = (await res.json()) as { tree?: Array<{ path?: string; type?: string; sha?: string }> };
  return json.tree?.find((n) => n.type === 'tree' && n.path === name)?.sha || null;
}

async function processGitHubTreesFast() {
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
        // Navigate master -> raw -> color without ?recursive=1 truncation!
        const rawSha = await resolveGitHubSubtreeSha(repo, 'master', 'raw');
        const colorSha = rawSha ? await resolveGitHubSubtreeSha(repo, rawSha, 'color') : null;
        if (!colorSha) {
          console.warn(`  [GH-TREE SKIP] ${repo} raw/color tree not found`);
          continue;
        }
        const colorRes = await fetch(`https://api.github.com/repos/${repo}/git/trees/${colorSha}`, {
          headers: { 'User-Agent': 'LeafGridGatherer/1.0' },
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
            headers: { 'User-Agent': 'LeafGridGatherer/1.0' },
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
        const treeUrl = `https://api.github.com/repos/${repo}/git/trees/master?recursive=1`;
        const treeRes = await fetch(treeUrl, {
          headers: { 'User-Agent': 'LeafGridGatherer/1.0' },
          signal: AbortSignal.timeout(20000),
        });
        if (!treeRes.ok) {
          console.warn(`  [GH-TREE SKIP] ${repo} HTTP ${treeRes.status}`);
          continue;
        }
        const treeJson = (await treeRes.json()) as { tree?: Array<{ path?: string; type?: string }> };
        const allPaths = (treeJson.tree || [])
          .filter((n) => n.type === 'blob' && n.path && /\.(jpe?g|png)$/i.test(n.path))
          .map((n) => n.path!);

        for (const job of jobs) {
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
              if (await saveNormalizedImage(item.cropId, item.diseaseId, item.tag, buf)) {
                added++;
              }
            } catch {
              // ignore timeout
            }
          }
        })
      );
      console.log(`  [GH-TREE] ${repo} -> +${added} saved`);
    } catch (err) {
      console.warn(`  [GH-TREE ERR] ${repo}:`, err instanceof Error ? err.message : err);
    }
  }
}

async function fetchWikimediaFieldCrops() {
  const queries: Array<{ cropId: string; diseaseId: string; query: string; limit: number }> = [
    // Fill weak classes so all 37 LeafGrid taxonomy crops have balanced real-world examples!
    { cropId: 'bitter_gourd', diseaseId: 'healthy', query: 'Momordica charantia leaf', limit: 24 },
    { cropId: 'bitter_gourd', diseaseId: 'healthy', query: 'Momordica charantia foliage', limit: 20 },
    { cropId: 'bitter_gourd', diseaseId: 'downy_mildew', query: 'Momordica charantia leaves vine', limit: 18 },
    { cropId: 'cabbage', diseaseId: 'healthy', query: 'Brassica oleracea capitata leaf', limit: 24 },
    { cropId: 'cabbage', diseaseId: 'black_rot', query: 'Xanthomonas campestris cabbage leaf', limit: 20 },
    { cropId: 'litchi', diseaseId: 'healthy', query: 'Litchi chinensis leaves', limit: 28 },
    { cropId: 'litchi', diseaseId: 'healthy', query: 'Litchi chinensis foliage', limit: 20 },
    { cropId: 'mustard', diseaseId: 'healthy', query: 'Brassica juncea leaf', limit: 24 },
    { cropId: 'mustard', diseaseId: 'healthy', query: 'Brassica juncea plant', limit: 16 },
    { cropId: 'mustard', diseaseId: 'alternaria_blight', query: 'Alternaria brassicae mustard leaf', limit: 18 },
    { cropId: 'sponge_gourd', diseaseId: 'healthy', query: 'Luffa aegyptiaca leaf', limit: 24 },
    { cropId: 'sponge_gourd', diseaseId: 'healthy', query: 'Luffa cylindrica leaves', limit: 24 },
    { cropId: 'sponge_gourd', diseaseId: 'healthy', query: 'Luffa aegyptiaca plant', limit: 18 },
    { cropId: 'turnip', diseaseId: 'healthy', query: 'Brassica rapa leaf', limit: 24 },
    { cropId: 'okra', diseaseId: 'healthy', query: 'Abelmoschus esculentus leaf', limit: 24 },
    { cropId: 'okra', diseaseId: 'cercospora_leaf_spot', query: 'okra plant leaves', limit: 18 },
    { cropId: 'papaya', diseaseId: 'healthy', query: 'Carica papaya leaves', limit: 24 },
    { cropId: 'zucchini', diseaseId: 'healthy', query: 'Cucurbita pepo leaf', limit: 24 },

    // High-value real field-background diversity for tricky crops (excluding exact benchmark test URLs!)
    { cropId: 'wheat', diseaseId: 'yellow_stripe_rust', query: 'Puccinia striiformis wheat leaf', limit: 18 },
    { cropId: 'wheat', diseaseId: 'healthy', query: 'Triticum aestivum green leaves', limit: 16 },
    { cropId: 'potato', diseaseId: 'late_blight', query: 'Phytophthora infestans potato foliage', limit: 18 },
    { cropId: 'potato', diseaseId: 'healthy', query: 'Solanum tuberosum leaf', limit: 16 },
    { cropId: 'pumpkin', diseaseId: 'powdery_mildew', query: 'powdery mildew Cucurbita pepo leaf', limit: 18 },
    { cropId: 'pumpkin', diseaseId: 'healthy', query: 'Cucurbita maxima leaf', limit: 16 },
    { cropId: 'bottle_gourd', diseaseId: 'healthy', query: 'Lagenaria siceraria leaf', limit: 20 },
    { cropId: 'eggplant', diseaseId: 'healthy', query: 'Solanum melongena leaves', limit: 18 },
    { cropId: 'bean', diseaseId: 'bean_rust', query: 'Uromyces appendiculatus bean leaf', limit: 18 },
    { cropId: 'bean', diseaseId: 'healthy', query: 'Phaseolus vulgaris leaf', limit: 16 },
    { cropId: 'radish', diseaseId: 'healthy', query: 'Raphanus sativus leaves', limit: 18 },
    { cropId: 'banana', diseaseId: 'black_sigatoka', query: 'Mycosphaerella fijiensis banana leaf', limit: 18 },
    { cropId: 'maize', diseaseId: 'common_rust', query: 'Puccinia sorghi corn leaf', limit: 18 },
    { cropId: 'papaya', diseaseId: 'ringspot_virus', query: 'Carica papaya leaf', limit: 16 },
    { cropId: 'rice', diseaseId: 'bacterial_leaf_blight', query: 'Xanthomonas oryzae rice leaf', limit: 18 },
  ];

  let totalAdded = 0;
  for (const job of queries) {
    if (isClassFull(job.cropId, job.diseaseId)) continue;
    try {
      const api = `https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch=${encodeURIComponent(
        job.query
      )}&gsrlimit=${job.limit}&prop=imageinfo&iiprop=url|mime&iiurlwidth=512&format=json&origin=*`;
      const r = await fetch(api, { headers: { 'User-Agent': 'LeafGridGatherer/1.0 (https://leafgrid.app)' } });
      if (!r.ok) continue;
      const j = (await r.json()) as {
        query?: {
          pages?: Record<
            string,
            { title?: string; imageinfo?: Array<{ thumburl?: string; url?: string; mime?: string }> }
          >;
        };
      };
      const pages = Object.values(j.query?.pages || {});
      let added = 0;
      for (const p of pages) {
        if (isClassFull(job.cropId, job.diseaseId)) break;
        const title = (p.title || '').replace(/^File:/, '').toLowerCase();
        if (
          /conidia|spore|microscop|diagram|illustration|drawing|sketch|chart|herbarium|seed|flower_cross/i.test(
            title
          )
        ) {
          continue;
        }
        const info = p.imageinfo?.[0];
        const imgUrl = info?.thumburl || info?.url;
        if (!imgUrl || !info?.mime?.startsWith('image/')) continue;
        const slug = decodeURIComponent(imgUrl.split('/').pop() || '')
          .replace(/^\d+px-/, '')
          .toLowerCase();
        if (BENCHMARK_EXCLUSION_SLUGS.has(slug) || BENCHMARK_EXCLUSION_SLUGS.has(title.replace(/ /g, '_'))) {
          continue;
        }
        try {
          const ir = await fetch(imgUrl, {
            headers: { 'User-Agent': 'LeafGridGatherer/1.0 (https://leafgrid.app)' },
            signal: AbortSignal.timeout(10000),
          });
          if (!ir.ok) continue;
          const buf = Buffer.from(await ir.arrayBuffer());
          if (await saveNormalizedImage(job.cropId, job.diseaseId, 'wikifield', buf)) {
            added++;
            totalAdded++;
          }
        } catch {
          // ignore timeout
        }
      }
      if (added > 0) {
        console.log(`  [WIKI-FIELD] ${job.cropId}/${job.diseaseId} -> +${added}`);
      }
      await new Promise((res) => setTimeout(res, 120));
    } catch {
      // ignore query failure
    }
  }
  console.log(`  [WIKI-FIELD TOTAL] +${totalAdded} real-world field images saved`);
}

async function main() {
  const args = process.argv.slice(2);
  const cropsArg = args.find((a) => a.startsWith('--crops='));
  const shardArgRaw = args.find((a) => a.startsWith('--shards='));
  const shardArg = shardArgRaw
    ? shardArgRaw.split('=')[1].split(',').map((n) => Number(n.trim())).filter((n) => !Number.isNaN(n))
    : undefined;
  const githubOnly = args.includes('--github');
  const everydayNonLeaf = args.includes('--nonleaf-everyday');
  const wikiCrops = args.includes('--wiki-crops');
  const fastAll = args.includes('--fast-all');
  const hfOnly = args.includes('--hf-only');
  const hfGentle = args.includes('--hf-gentle');
  const summaryOnly = args.includes('--summary');

  console.log('=== LeafGrid Safe Dataset Assembler ===');
  await fs.mkdir(ROOT_DIR, { recursive: true });
  await loadExistingCounts();

  const runHfAll = async () => {
    let hfCursor = 0;
    await Promise.all(
      Array.from({ length: 2 }, async () => {
        while (true) {
          const idx = hfCursor++;
          if (idx >= HF_JOBS.length) break;
          const job = HF_JOBS[idx];
          await Promise.race([
            processHfJobRange(job),
            new Promise<void>((res) =>
              setTimeout(() => {
                console.warn(`  [HF-TIMEOUT] ${job.repo} exceeded 180s cap, moving on`);
                res();
              }, 180000)
            ),
          ]);
        }
      })
    );
  };

  if (fastAll) {
    console.log('[1/4] Collecting real-world Wikimedia field crop & missing taxonomy photos...');
    await fetchWikimediaFieldCrops();
    console.log('[2/4] Collecting everyday _non_leaf objects...');
    await fetchEverydayNonLeaf();
    console.log('[3/4] Collecting PlantVillage & PlantDoc via non-truncated GitHub trees...');
    await processGitHubTreesFast();
    console.log('[4/4] Collecting stratified HF Project-AgML & Inria datasets via gentle Datasets Server API...');
    for (const job of HF_JOBS) {
      await processHfJobGentleApi(job);
      await new Promise((r) => setTimeout(r, 800));
    }
  } else if (hfGentle) {
    console.log('[HF-GENTLE] Collecting remaining HF datasets via rate-limited Datasets Server API...');
    for (const job of HF_JOBS) {
      await processHfJobGentleApi(job);
      await new Promise((r) => setTimeout(r, 800));
    }
  } else if (hfOnly) {
    console.log('[HF-ONLY] Collecting remaining stratified HF datasets via HTTP Range streaming...');
    await runHfAll();
  } else if (githubOnly) {
    await processGitHubFolders();
  } else if (wikiCrops) {
    await fetchWikimediaFieldCrops();
  } else if (everydayNonLeaf) {
    await fetchEverydayNonLeaf();
  } else if (cropsArg) {
    const wanted = new Set(cropsArg.split('=')[1].split(',').map((s) => s.trim().toLowerCase()));
    const selected = HF_JOBS.filter((j) => wanted.has(j.group.toLowerCase()));
    console.log(`Selected ${selected.length} HF datasets for groups: ${Array.from(wanted).join(', ')}`);
    const useRange = args.includes('--range');
    const useGentle = args.includes('--gentle');
    for (const job of selected) {
      if (useGentle) await processHfJobGentleApi(job);
      else if (useRange) await processHfJobRange(job);
      else await processHfJob(job, shardArg);
    }
  } else if (args.includes('--github-trees')) {
    await processGitHubTreesFast();
  } else if (!summaryOnly) {
    console.log('Usage: --fast-all | --hf-gentle | --hf-only | --wiki-crops | --github | --github-trees | --crops=rice,banana,... [--gentle|--range|--shards=0] | --nonleaf-everyday | --summary');
  }

  const summaryRows = Array.from(classCounts.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  const cropsSet = new Set(summaryRows.map(([k]) => k.split('::')[0]));
  const totalLeafImages = summaryRows.reduce((s, [, c]) => s + c, 0);

  console.log('\n=== Dataset Journal Folder Summary ===');
  for (const [k, count] of summaryRows) {
    console.log(`  ${k.padEnd(42)} : ${count}`);
  }
  console.log(`  ${'_non_leaf (fruits/flowers)'.padEnd(42)} : ${nonLeafCount}`);
  console.log(
    `\nCovered Crops: ${cropsSet.size} | Leaf Classes: ${summaryRows.length} | Total Images: ${totalLeafImages + nonLeafCount}`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
