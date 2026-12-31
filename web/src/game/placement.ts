// Where the ticket box goes: off the map until the player says otherwise, and never out of the
// window.

export interface Spot {
  x: number;
  y: number;
}

export interface Size {
  w: number;
  h: number;
}

/** A part of the window, as the browser measures one. */
export type Area = Pick<DOMRect, 'x' | 'y' | 'width' | 'height'>;

/** The gap the box keeps to the window's edges: the game screen's own padding. */
export const EDGE = 12;

/** The box's top left corner, as near to `at` as keeps all of the box in the window. A box too big
 * for the window keeps its header in sight. */
export function place(at: Spot, box: Size, room: Size): Spot {
  const fit = (start: number, size: number, space: number) => Math.max(EDGE, Math.min(start, space - size - EDGE));
  return { x: fit(at.x, box.w, room.w), y: fit(at.y, box.h, room.h) };
}

/** Where the box opens: in the corner of the window where it hides the least of the map. No other
 * spot hides less: slide the box along either axis, and it hides the least at one end or the other.
 * The bottom right corner goes first, and gives way only to one that hides a hundredth of the map
 * less. */
export function openAt(map: Area = { x: 0, y: 0, width: 0, height: 0 }, box: Size, room: Size): Spot {
  const shared = (a: number, aSize: number, b: number, bSize: number) =>
    Math.max(0, Math.min(a + aSize, b + bSize) - Math.max(a, b));
  const hidden = (at: Spot) => shared(at.x, box.w, map.x, map.width) * shared(at.y, box.h, map.y, map.height);
  return [
    { x: room.w, y: room.h },
    { x: 0, y: room.h },
    { x: room.w, y: 0 },
    { x: 0, y: 0 },
  ]
    .map((corner) => place(corner, box, room))
    .reduce((best, at) => (hidden(best) - hidden(at) > 0.01 * map.width * map.height ? at : best));
}

const key = (game: string) => `ttr.offer.${game}`;

/** Where the player put the box in this game. It outlives a reload, and goes with the tab. */
export function storedSpot(game: string): Spot | null {
  try {
    const raw = sessionStorage.getItem(key(game));
    return raw ? (JSON.parse(raw) as Spot) : null;
  } catch {
    return null;
  }
}

export function rememberSpot(game: string, spot: Spot) {
  try {
    sessionStorage.setItem(key(game), JSON.stringify(spot));
  } catch {
    // No storage: this offer only.
  }
}
