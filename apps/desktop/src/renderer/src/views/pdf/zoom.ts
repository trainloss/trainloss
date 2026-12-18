/** Zoom steps for the buttons and Ctrl with the mouse wheel, in percent. */
export const ZOOM_STOPS = [
  25, 33, 50, 67, 75, 80, 90, 100, 110, 125, 150, 175, 200, 250, 300, 400, 500,
];

/** PDF sizes are in points; the screen draws 96 pixels per 72 points at 100%. */
export const CSS_UNITS = 96 / 72;
/** Space around a page when it is fitted to the view. */
const FIT_PAD = 24;

export type Zoom = 'fit-page' | 'fit-width' | number;

export interface PageSize {
  width: number;
  height: number;
}

/** The next zoom step above or below a percentage. */
export function nextZoom(percent: number, direction: 1 | -1): number {
  if (direction > 0) return ZOOM_STOPS.find((stop) => stop > percent + 0.5) ?? ZOOM_STOPS.at(-1)!;
  return [...ZOOM_STOPS].reverse().find((stop) => stop < percent - 0.5) ?? ZOOM_STOPS[0]!;
}

/** The scale that fits a page into a box, as a percentage of its size at 100%. */
export function fitPercent(
  page: PageSize,
  box: { width: number; height: number },
  mode: 'fit-page' | 'fit-width',
  rotation: number,
): number {
  const turned = rotation % 180 !== 0;
  const width = (turned ? page.height : page.width) * CSS_UNITS;
  const height = (turned ? page.width : page.height) * CSS_UNITS;
  const across = (box.width - FIT_PAD * 2) / width;
  const down = (box.height - FIT_PAD * 2) / height;
  const scale = mode === 'fit-width' ? across : Math.min(across, down);
  return Math.max(10, Math.min(500, Math.floor(scale * 100)));
}
