import { useMediaQuery } from '@/hooks/use-media-query'

const MOBILE_BREAKPOINT = 768

// The shadcn sidebar asks this whether the screen is phone-sized. It reuses useMediaQuery
// rather than keeping a second copy of the same matchMedia listener.
export function useIsMobile(): boolean {
  return useMediaQuery(`(max-width: ${MOBILE_BREAKPOINT - 1}px)`)
}
