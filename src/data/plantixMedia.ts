import tomatoLateBlightImg from '../assets/images/plantix_tomato_late_blight_1797616268138.jpg';
import riceBlastImg from '../assets/images/plantix_rice_blast_1797616266943.jpg';
import potatoLateBlightImg from '../assets/images/plantix_potato_late_blight_1797616266381.jpg';
import maizeCommonRustImg from '../assets/images/plantix_maize_common_rust_1797616266490.jpg';
import bananaBlackSigatokaImg from '../assets/images/plantix_banana_black_sigatoka_1797616266884.jpg';
import healthyRiceCropImg from '../assets/images/plantix_healthy_rice_crop_1797616268516.jpg';
import { LIBRARY_CROP_IDS, LIBRARY_EXACT_DISEASE_KEYS } from './libraryMediaManifest';

const CURATED_DISEASE_PHOTO_MAP: Record<string, string> = {
  'tomato:late_blight': tomatoLateBlightImg,
  'tomato:early_blight': tomatoLateBlightImg,
  'rice:blast': riceBlastImg,
  'rice:healthy': healthyRiceCropImg,
  'potato:late_blight': potatoLateBlightImg,
  'potato:early_blight': potatoLateBlightImg,
  'maize:common_rust': maizeCommonRustImg,
  'banana:black_sigatoka': bananaBlackSigatokaImg,
  'banana:yellow_sigatoka': bananaBlackSigatokaImg,
};

const CURATED_CROP_PHOTO_MAP: Record<string, string> = {
  rice: healthyRiceCropImg,
  tomato: tomatoLateBlightImg,
  potato: potatoLateBlightImg,
  maize: maizeCommonRustImg,
  banana: bananaBlackSigatokaImg,
};

export const HERO_CROP_IMAGES = {
  healthyRice: healthyRiceCropImg,
  tomatoLateBlight: tomatoLateBlightImg,
  riceBlast: riceBlastImg,
  potatoLateBlight: potatoLateBlightImg,
  maizeRust: maizeCommonRustImg,
  bananaSigatoka: bananaBlackSigatokaImg,
};

export function hasExactDiseasePhoto(cropId: string, diseaseId: string): boolean {
  const key = `${cropId}:${diseaseId}`;
  return Boolean(CURATED_DISEASE_PHOTO_MAP[key] || LIBRARY_EXACT_DISEASE_KEYS.has(key));
}

export function getDiseaseReferencePhoto(cropId: string, diseaseId: string): string | null {
  const key = `${cropId}:${diseaseId}`;
  if (CURATED_DISEASE_PHOTO_MAP[key]) return CURATED_DISEASE_PHOTO_MAP[key];
  if (LIBRARY_EXACT_DISEASE_KEYS.has(key)) return `/assets/library/diseases/${cropId}__${diseaseId}.jpg`;
  if (CURATED_CROP_PHOTO_MAP[cropId]) return CURATED_CROP_PHOTO_MAP[cropId];
  if (LIBRARY_CROP_IDS.has(cropId)) return `/assets/library/crops/${cropId}.jpg`;
  return null;
}

export function getCropHeroPhoto(cropId: string): string | null {
  if (CURATED_CROP_PHOTO_MAP[cropId]) return CURATED_CROP_PHOTO_MAP[cropId];
  if (LIBRARY_CROP_IDS.has(cropId)) return `/assets/library/crops/${cropId}.jpg`;
  return null;
}

export function getPathogenAccent(pathogenType: string): {
  label: string;
  bg: string;
  fg: string;
  tint: string;
} {
  switch (pathogenType) {
    case 'fungal':
      return { label: 'Fungus', bg: '#FDF2F2', fg: '#9B2C2C', tint: '#FDE8E8' };
    case 'bacterial':
      return { label: 'Bacteria', bg: '#FEF3C7', fg: '#92400E', tint: '#FDE68A' };
    case 'viral':
      return { label: 'Virus', bg: '#F3E8FF', fg: '#6B21A8', tint: '#E9D5FF' };
    case 'pest':
      return { label: 'Insect', bg: '#FFEDD5', fg: '#9A3412', tint: '#FED7AA' };
    case 'abiotic':
      return { label: 'Deficiency', bg: '#E6EEFB', fg: '#0158DA', tint: '#D1E1FA' };
    case 'healthy':
      return { label: 'Healthy', bg: '#E6F4F1', fg: '#006C61', tint: '#CCE9E3' };
    default:
      return { label: 'Other', bg: '#F3F4F6', fg: '#374151', tint: '#E5E7EB' };
  }
}

export function getCropEmoji(cropId: string): string {
  const map: Record<string, string> = {
    rice: '🌾',
    wheat: '🌾',
    maize: '🌽',
    tomato: '🍅',
    potato: '🥔',
    banana: '🍌',
    chili: '🌶️',
    eggplant: '🍆',
    cucumber: '🥒',
    zucchini: '🥒',
    pumpkin: '🎃',
    bitter_gourd: '🥒',
    bottle_gourd: '🍈',
    ridge_gourd: '🥒',
    snake_gourd: '🥒',
    sponge_gourd: '🥒',
    cauliflower: '🥦',
    cabbage: '🥬',
    mustard: '🌼',
    radish: '🥕',
    turnip: '🥔',
    bean: '🫘',
    yardlong_bean: '🫛',
    black_gram: '🫘',
    groundnut: '🥜',
    okra: '🫑',
    cotton: '☁️',
    jute: '🌿',
    sugarcane: '🎋',
    mango: '🥭',
    guava: '🍐',
    jackfruit: '🍈',
    lemon: '🍋',
    litchi: '🍒',
    papaya: '🍈',
    moringa: '🌿',
    malabar_spinach: '🥬',
  };
  return map[cropId] ?? '🌿';
}
