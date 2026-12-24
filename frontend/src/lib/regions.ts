import type { Region } from '@/api/types'

// Values the API accepts; labels use the exact jurisdiction names (core contribution 4).
export const REGIONS: { value: Region; label: string }[] = [
  { value: 'peninsular', label: 'Peninsular Malaysia and Labuan' },
  { value: 'sabah', label: 'Sabah' },
  { value: 'sarawak', label: 'Sarawak' },
]

// Words that name a territory, for the follow-up notice (plan 2026-11-30): a conversation keeps one
// region, so a follow-up about another territory is asked in a new conversation, never guessed.
const TERRITORY_WORDS: [Region, RegExp][] = [
  ['sabah', /\bsabah\b/i],
  ['sarawak', /\bsarawak\b/i],
  ['peninsular', /\b(?:peninsular|semenanjung|labuan|west malaysia)\b/i],
]

/** The first territory the text names that is not `region`, or null. */
export function otherRegionNamed(text: string, region: Region): Region | null {
  return TERRITORY_WORDS.find(([value, words]) => value !== region && words.test(text))?.[0] ?? null
}

export function regionLabel(region: Region): string {
  return REGIONS.find((r) => r.value === region)?.label ?? region
}
