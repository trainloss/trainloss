/** Pixels kept between names that were moved apart. */
const GAP = 1;

/** A name written in the scene, where the thing it names puts it, in pixels on the screen. */
export interface SceneName {
  left: number;
  top: number;
  width: number;
  height: number;
  /** For a token, its place in the text. */
  token?: number | null;
  /** Whether it names a layer, which the layer list names too. */
  layer?: boolean;
}

/** The part of the view that panels and notes leave free. */
export interface NameRoom {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

/** How far a name is moved to be readable, or that it is not shown. */
export interface NamePlace {
  x: number;
  y: number;
  hidden: boolean;
}

interface Box {
  index: number;
  left: number;
  right: number;
  /** Where the thing it names puts it, and where it goes. */
  own: number;
  top: number;
  height: number;
}

const covers = (a: Box, b: Box) =>
  a.left < b.right && b.left < a.right && a.top < b.top + b.height && b.top < a.top + a.height;

/** Moves a name down or up past the ones it would cover. */
function clear(box: Box, others: readonly Box[], way: 'down' | 'up'): void {
  for (;;) {
    const cover = others.find((other) => covers(box, other));
    if (!cover) return;
    box.top = way === 'down' ? cover.top + cover.height + GAP : cover.top - GAP - box.height;
  }
}

/**
 * Finds a place for every name where it can be read. Names that would cover each other move
 * down, and up again where that would take them out of the free part of the view, such as the
 * tokens of a text seen from the side. Tokens keep the order of their text and go around the
 * other names. When there is no room for all of them, the end of the text stays, since that
 * is what the next token follows. A layer's name moves at most its own height.
 *
 * A name whose own place is outside the free part is hidden together with what it names.
 */
export function placeNames(names: readonly SceneName[], room: NameRoom): NamePlace[] {
  const places: NamePlace[] = names.map(() => ({ x: 0, y: 0, hidden: true }));
  const others: Box[] = [];
  const tokens: Box[] = [];
  const layers: Box[] = [];
  names.forEach((name, index) => {
    const { top, width, height } = name;
    const middle = name.left + width / 2;
    if (middle <= room.left || middle >= room.right || top >= room.bottom) return;
    // The edge of the view would cut a name that reaches over it.
    const x = Math.round(
      Math.max(room.left - name.left, 0) + Math.min(room.right - name.left - width, 0),
    );
    places[index]!.x = x;
    const left = name.left + x;
    const box = { index, left, right: left + width, own: top, top, height };
    (name.layer ? layers : typeof name.token === 'number' ? tokens : others).push(box);
  });
  const byPlace = (a: Box, b: Box) => a.own - b.own;
  others.sort(byPlace);
  layers.sort(byPlace);
  tokens.sort((a, b) => names[a.index]!.token! - names[b.index]!.token!);

  const placed: Box[] = [];
  for (const group of [others, tokens, layers]) {
    const inReach = (box: Box) => group !== layers || Math.abs(box.top - box.own) <= box.height;
    const before = placed.length;
    for (const box of group) {
      clear(box, placed, 'down');
      if (inReach(box)) placed.push(box);
    }
    for (const box of placed.splice(before).sort((a, b) => b.top - a.top)) {
      box.top = Math.min(box.top, room.bottom - box.height);
      clear(box, placed, 'up');
      if (box.top < Math.min(room.top, box.own) || !inReach(box)) continue;
      placed.push(box);
      Object.assign(places[box.index]!, { y: Math.round(box.top - box.own), hidden: false });
    }
  }
  return places;
}
