import { otherRegionNamed } from './regions'

test('names another territory only when the text names one other than the conversation region', () => {
  expect(otherRegionNamed('What about in Sabah?', 'peninsular')).toBe('sabah')
  expect(otherRegionNamed('Is it the same in SARAWAK', 'sabah')).toBe('sarawak')
  expect(otherRegionNamed('and if I work in Labuan?', 'sarawak')).toBe('peninsular')
  expect(otherRegionNamed('What about in Sabah?', 'sabah')).toBeNull()
  expect(otherRegionNamed('What if I have worked 6 years?', 'peninsular')).toBeNull()
  expect(otherRegionNamed('Sabahan workers', 'peninsular')).toBeNull() // whole words only
})
