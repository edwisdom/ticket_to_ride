import { afterEach, describe, expect, it, vi } from 'vitest';
import { EDGE, place, rememberSpot, storedSpot } from './placement';

const box = { w: 360, h: 300 };
const pane = { w: 930, h: 800 };

describe('place', () => {
  it('opens in the bottom right corner', () => {
    expect(place(null, box, pane)).toEqual({ x: 930 - 360 - EDGE, y: 800 - 300 - EDGE });
  });

  it('leaves the box where the player put it', () => {
    expect(place({ x: 40, y: 200 }, box, pane)).toEqual({ x: 40, y: 200 });
  });

  it('stops the box at every edge', () => {
    expect(place({ x: -500, y: 200 }, box, pane)).toEqual({ x: EDGE, y: 200 });
    expect(place({ x: 40, y: -500 }, box, pane)).toEqual({ x: 40, y: EDGE });
    expect(place({ x: 5000, y: 5000 }, box, pane)).toEqual(place(null, box, pane));
  });

  it('brings the box along when the window shrinks, and back when it grows', () => {
    const put = { x: 1100, y: 560 };
    expect(place(put, box, { w: 1500, h: 900 })).toEqual(put);
    expect(place(put, box, pane)).toEqual(place(null, box, pane));
    expect(place(put, box, { w: 1500, h: 900 })).toEqual(put);
  });

  it('keeps all of the box in any window it fits', () => {
    for (const w of [384, 768, 930, 1500]) {
      for (const h of [324, 600, 1024]) {
        for (const put of [null, { x: -1e4, y: 1e4 }, { x: 1e4, y: -1e4 }, { x: w / 2, y: h / 2 }]) {
          const { x, y } = place(put, box, { w, h });
          expect(Math.min(x, y, w - x - box.w, h - y - box.h)).toBeGreaterThanOrEqual(EDGE);
        }
      }
    }
  });

  it('keeps the header in sight when the window is smaller than the box', () => {
    expect(place(null, box, { w: 200, h: 100 })).toEqual({ x: EDGE, y: EDGE });
    expect(place({ x: 900, y: 900 }, box, { w: 200, h: 100 })).toEqual({ x: EDGE, y: EDGE });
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
