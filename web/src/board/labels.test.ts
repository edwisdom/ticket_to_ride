import { describe, expect, it } from 'vitest';
import mini from '../../../ticket_to_ride/data/layout/mini.json';
import usa from '../../../ticket_to_ride/data/layout/usa.json';
import { legendBox, type Box } from './geometry';
import { covered, placeLabels, spaces } from './labels';
import type { Layout } from './layout';

const layouts = { usa, mini } as unknown as Record<string, Layout>;
/** About what the plaque face is, letter spacing included. */
const place = (layout: Layout, size: number) => placeLabels(layout, size, (line) => 0.56 * line.length * size);
const meet = (a: Box, b: Box) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

describe('covered', () => {
  const square: [number, number][] = [[0, 0], [10, 0], [10, 10], [0, 10]];

  it('is the part of the polygon inside the box', () => {
    expect(covered(square, { x: -5, y: -5, w: 20, h: 20 })).toBeCloseTo(100);
    expect(covered(square, { x: 5, y: -5, w: 20, h: 20 })).toBeCloseTo(50);
    expect(covered(square, { x: 2, y: 3, w: 4, h: 5 })).toBeCloseTo(20);
    expect(covered(square, { x: 11, y: 0, w: 4, h: 4 })).toBe(0);
  });

  it('cuts across a slanted one', () => {
    expect(covered([[0, -10], [10, 0], [0, 10], [-10, 0]], { x: 0, y: -20, w: 20, h: 40 })).toBeCloseTo(100);
  });
});

// From the layout's own lettering, on a board drawn in full, to twice that, on the smallest.
describe.each(['usa', 'mini'])('the names on %s', (map) => {
  const layout = layouts[map]!;
  const [W, H] = layout.size;

  it.each([1, 1.25, 1.5, 1.75, 2])('fit at %s times the lettering of the layout', (times) => {
    const labels = place(layout, times * layout.label_size);
    expect([...labels.keys()].sort()).toEqual(layout.cities.map((c) => c.name).sort());
    const all = [...labels.entries()];
    for (const [name, label] of all) {
      expect(label.lines.join(' ')).toBe(name);
      expect(Math.min(label.x, label.y)).toBeGreaterThan(layout.square);
      expect(label.x + label.w).toBeLessThan(W - layout.square);
      expect(label.y + label.h).toBeLessThan(H - layout.square);
      expect(meet(label, legendBox(layout)!)).toBe(false);
      // The middle of every dot shows; the layout lets a name of its own touch the rim.
      const r = layout.city_radius / 2;
      for (const c of layout.cities) {
        expect(meet(label, { x: c.x - r, y: c.y - r, w: 2 * r, h: 2 * r }), `${name} on ${c.name}`).toBe(false);
      }
      for (const [other, b] of all) if (other !== name) expect(meet(label, b), `${name} on ${other}`).toBe(false);
    }
  });

  it('never hide a car space whole: a route is counted by them', () => {
    for (const times of [1, 1.25, 1.5, 1.75, 2]) {
      const labels = [...place(layout, times * layout.label_size).values()];
      for (const { poly } of spaces(layout)) {
        const area = covered(poly, { x: 0, y: 0, w: W, h: H });
        const hidden = labels.reduce((sum, b) => sum + covered(poly, b), 0) / area;
        expect(hidden).toBeLessThan(0.7);
      }
    }
  });

  it('keep the places the layout chose where its own lettering is drawn', () => {
    const labels = place(layout, layout.label_size);
    const kept = layout.cities.filter((c) => {
      const b = labels.get(c.name)!;
      const [x, y, left, above] = c.label;
      return Math.hypot(b.x + left * b.w - x, b.y + above * b.h - y) < 0.01;
    });
    expect(kept.length).toBeGreaterThan(0.9 * layout.cities.length);
  });
});
