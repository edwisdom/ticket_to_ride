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

/** The gap the box keeps to the window's edges: the game screen's own padding. */
export const EDGE = 12;

/** The box's top left corner. `put` is where the player dragged it, null until they do: then it
 * opens in the bottom right corner, over the log. All of the box stays in the window, as near to
 * `put` as that allows; a box too big for the window keeps its header in sight. */
export function place(put: Spot | null, box: Size, room: Size): Spot {
  const fit = (at: number, size: number, room: number) => Math.max(EDGE, Math.min(at, room - size - EDGE));
  return { x: fit(put?.x ?? Infinity, box.w, room.w), y: fit(put?.y ?? Infinity, box.h, room.h) };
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
