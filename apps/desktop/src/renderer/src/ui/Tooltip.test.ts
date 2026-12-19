import { describe, expect, it } from 'vitest';
import { placeTooltip, tip } from './Tooltip';

const VIEW = { width: 1000, height: 600 };
const SIZE = { width: 80, height: 24 };

describe('tooltip attributes', () => {
  it('writes the text, the keys, the side and overflow', () => {
    expect(tip('Next step', { keys: '→', side: 'top', overflow: true })).toEqual({
      'data-tooltip': 'Next step',
      'data-tooltip-keys': '→',
      'data-tooltip-side': 'top',
      'data-tooltip-overflow': '',
    });
  });

  it('gives nothing without text', () => {
    expect(tip(null)).toEqual({});
    expect(tip('')).toEqual({});
  });
});

describe('placing a tooltip', () => {
  it('goes below its element, centred on it', () => {
    const anchor = { left: 100, top: 100, width: 20, height: 20 };
    expect(placeTooltip(anchor, SIZE, 'bottom', VIEW)).toEqual({
      left: 70,
      top: 126,
      side: 'bottom',
    });
  });

  it('flips above an element at the bottom of the window', () => {
    const anchor = { left: 100, top: 570, width: 20, height: 20 };
    expect(placeTooltip(anchor, SIZE, 'bottom', VIEW)).toEqual({
      left: 70,
      top: 540,
      side: 'top',
    });
  });

  it('goes to the right of an element when asked, and flips at the edge', () => {
    const left = { left: 10, top: 200, width: 30, height: 30 };
    expect(placeTooltip(left, SIZE, 'right', VIEW)).toEqual({ left: 46, top: 203, side: 'right' });
    const right = { left: 960, top: 200, width: 30, height: 30 };
    expect(placeTooltip(right, SIZE, 'right', VIEW).side).toBe('left');
  });

  it('stays inside the window', () => {
    const anchor = { left: 0, top: 100, width: 10, height: 20 };
    expect(placeTooltip(anchor, SIZE, 'bottom', VIEW).left).toBe(8);
    const far = { left: 995, top: 100, width: 5, height: 20 };
    expect(placeTooltip(far, SIZE, 'bottom', VIEW).left).toBe(1000 - 8 - 80);
  });
});
