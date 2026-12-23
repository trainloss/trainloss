import { describe, expect, it } from 'vitest';
import { placeNames, type SceneName } from './names';

const ROOM = { left: 0, right: 400, top: 100, bottom: 300 };

/** A name 40 wide and 18 high in the middle of the view. */
const name = (top: number, more: Partial<SceneName> = {}): SceneName => ({
  left: 180,
  top,
  width: 40,
  height: 18,
  ...more,
});
/** The tokens of a text, each a little below the one before it. */
const column = (count: number, top: number, step = 5) =>
  Array.from({ length: count }, (_, token) => name(top + token * step, { token }));

/** Where the shown names end up, in the order they were given. */
function tops(names: SceneName[], room = ROOM) {
  return placeNames(names, room).map(({ y, hidden }, i) => (hidden ? null : names[i]!.top + y));
}

describe('placeNames', () => {
  it('leaves names alone that can be read where they are', () => {
    const names = [name(120), name(150), name(150, { left: 20 }), name(200, { layer: true })];
    expect(placeNames(names, ROOM)).toEqual(names.map(() => ({ x: 0, y: 0, hidden: false })));
  });

  it('moves names apart that would cover each other', () => {
    expect(tops(column(4, 120))).toEqual([120, 139, 158, 177]);
  });

  it('keeps tokens in the order of their text when its rows run into each other', () => {
    // The second row starts between the names of the first one.
    const first = column(3, 120, 20);
    const second = [name(130, { token: 3 }), name(150, { token: 4 })];
    expect(tops([...first, ...second])).toEqual([120, 140, 160, 179, 198]);
  });

  it('moves a column up where it would run out of the view', () => {
    const places = tops(column(6, 230)) as number[];
    expect(places.at(-1)).toBe(ROOM.bottom - 18);
    expect(places).toEqual([...places].sort((a, b) => a - b));
    for (let i = 1; i < places.length; i += 1) {
      expect(places[i]! - places[i - 1]!).toBeGreaterThanOrEqual(18);
    }
  });

  it('keeps the end of a text that has no room for all of its names', () => {
    const places = tops(column(20, 200));
    const shown = places.filter((top) => top !== null);
    expect(shown).toHaveLength(10);
    expect(places.slice(-10)).toEqual(shown);
    expect(Math.min(...shown)).toBeGreaterThanOrEqual(ROOM.top);
    expect(Math.max(...shown) + 18).toBeLessThanOrEqual(ROOM.bottom);
  });

  it('puts tokens around the other names, which stay where they are', () => {
    const [embedding, ...tokens] = tops([name(150), ...column(4, 130, 4)]);
    expect(embedding).toBe(150);
    for (const top of tokens) expect(Math.abs(top! - 150)).toBeGreaterThanOrEqual(18);
  });

  it('moves a name sideways where the edge of the view would cut it', () => {
    const [left, right] = placeNames([name(120, { left: -10 }), name(120, { left: 370 })], ROOM);
    expect(left).toEqual({ x: 10, y: 0, hidden: false });
    expect(right).toEqual({ x: -10, y: 0, hidden: false });
  });

  it('hides a name together with what it names', () => {
    const outside = [name(120, { left: -30 }), name(120, { left: 390 }), name(300)];
    expect(tops(outside)).toEqual([null, null, null]);
    // One that is above the free part of its own accord is not in the way of anything.
    expect(tops([name(60)])).toEqual([60]);
  });

  it('hides a layer name rather than move it by more than its height', () => {
    const layer = (top: number) => name(top, { layer: true });
    expect(tops([name(120), layer(125)])).toEqual([120, 139]);
    expect(tops([name(120), name(139), layer(125)])).toEqual([120, 139, null]);
    // A hidden one leaves its place to the next.
    expect(tops([name(120), name(139), layer(125), layer(158)])).toEqual([120, 139, null, 158]);
  });
});
