import { afterEach, describe, expect, it, vi } from 'vitest';
import { type Area, EDGE, openAt, place, rememberSpot, type Size, type Spot, storedSpot } from './placement';

const box = { w: 360, h: 300 };
const pane = { w: 930, h: 800 };
const corner = { x: 930 - 360 - EDGE, y: 800 - 300 - EDGE };

describe('place', () => {
  it('leaves the box where the player put it', () => {
    expect(place({ x: 40, y: 200 }, box, pane)).toEqual({ x: 40, y: 200 });
  });

  it('stops the box at every edge', () => {
    expect(place({ x: -500, y: 200 }, box, pane)).toEqual({ x: EDGE, y: 200 });
    expect(place({ x: 40, y: -500 }, box, pane)).toEqual({ x: 40, y: EDGE });
    expect(place({ x: 5000, y: 5000 }, box, pane)).toEqual(corner);
  });

  it('brings the box along when the window shrinks, and back when it grows', () => {
    const put = { x: 1100, y: 560 };
    expect(place(put, box, { w: 1500, h: 900 })).toEqual(put);
    expect(place(put, box, pane)).toEqual(corner);
    expect(place(put, box, { w: 1500, h: 900 })).toEqual(put);
  });

  it('keeps all of the box in any window it fits', () => {
    for (const w of [384, 768, 930, 1500]) {
      for (const h of [324, 600, 1024]) {
        for (const put of [{ x: -1e4, y: 1e4 }, { x: 1e4, y: -1e4 }, { x: w / 2, y: h / 2 }]) {
          const { x, y } = place(put, box, { w, h });
          expect(Math.min(x, y, w - x - box.w, h - y - box.h)).toBeGreaterThanOrEqual(EDGE);
        }
      }
    }
  });

  it('keeps the header in sight when the window is smaller than the box', () => {
    expect(place({ x: 900, y: 900 }, box, { w: 200, h: 100 })).toEqual({ x: EDGE, y: EDGE });
  });
});

describe('openAt', () => {
  const area = (x: number, y: number, width: number, height: number): Area => ({ x, y, width, height });
  const hidden = (at: Spot, map: Area, box: Size) =>
    Math.max(0, Math.min(at.x + box.w, map.x + map.width) - Math.max(at.x, map.x)) *
    Math.max(0, Math.min(at.y + box.h, map.y + map.height) - Math.max(at.y, map.y));

  it('opens clear of the map, whichever side of the window that is on', () => {
    const [left, right, top, bottom] = [area(12, 260, 536, 363), area(382, 260, 536, 363), area(12, 60, 906, 420), area(12, 368, 906, 420)];
    expect(openAt(left, box, pane)).toEqual(corner);
    expect(openAt(right, box, pane)).toEqual({ x: EDGE, y: corner.y });
    expect(openAt(top, box, pane)).toEqual(corner);
    expect(openAt(bottom, box, pane)).toEqual({ x: corner.x, y: EDGE });
    for (const map of [left, right, top, bottom]) expect(hidden(openAt(map, box, pane), map, box)).toBe(0);
  });

  it('does not leave the bottom right corner for a sliver of the map', () => {
    expect(openAt(area(20, 60, 540, 720), box, pane)).toEqual(corner);
  });

  it('opens in the bottom right corner while there is no map to measure', () => {
    expect(openAt(undefined, box, pane)).toEqual(corner);
  });

  it('hides no more of the map than any other spot would, give or take a hundredth of it', () => {
    for (const x of [0, 150, 400, 600]) {
      for (const y of [44, 200, 450]) {
        for (const [width, height] of [[250, 170], [500, 340], [900, 610]] as const) {
          const map = area(x, y, width, height);
          let least = Infinity;
          for (let i = EDGE; i <= corner.x; i += 6) for (let j = EDGE; j <= corner.y; j += 7) least = Math.min(least, hidden({ x: i, y: j }, map, box));
          expect(hidden(openAt(map, box, pane), map, box)).toBeLessThanOrEqual(least + 0.01 * width * height);
        }
      }
    }
  });
});

describe('the stored spot', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('is kept for its own game', () => {
    const kept = new Map<string, string>();
    vi.stubGlobal('sessionStorage', {
      getItem: (k: string) => kept.get(k) ?? null,
      setItem: (k: string, v: string) => kept.set(k, v),
    });
    rememberSpot('one', { x: 40, y: 200 });
    expect(storedSpot('one')).toEqual({ x: 40, y: 200 });
    expect(storedSpot('two')).toBeNull();
  });

  it('is none without storage', () => {
    vi.stubGlobal('sessionStorage', undefined);
    rememberSpot('one', { x: 40, y: 200 });
    expect(storedSpot('one')).toBeNull();
  });
});
