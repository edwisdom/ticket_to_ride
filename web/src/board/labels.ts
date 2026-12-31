// Where the city names go.
//
// The layout places each name for its own small lettering, clear of every track. On a small
// board that lettering is too small to read, and lettering that can be read no longer fits
// those places. So the names are placed again for the size they are drawn at: each tries the
// layout's place and a ring of others around its dot, on one line or two, and they settle where
// together they hide the least of the tracks. Never over another name, a dot, the legend or the
// frame, as far as the names fit at all.
import { legendBox, type Box } from './geometry';
import type { Layout, LayoutCity } from './layout';

/** A name on its plaque. */
export interface Label extends Box {
  lines: string[];
  /** The side the lines are set against: the dot's. */
  align: 'start' | 'middle' | 'end';
}

/** The plaque's measures in ems. The face is capitals and small capitals, so a line needs no
 * room for descenders. */
export const PLAQUE = { cap: 0.65, line: 0.84, padX: 0.32, padY: 0.23 };

const TURNS = 32; // places tried around a dot
const GAPS = [0, 0.35, 0.8, 1.4]; // and how far off it, in ems
const ROOM = 3; // between two names, and between a name and a dot
const NEVER = 1000;

type Point = [number, number];

/** The area of a convex polygon inside a box. */
export function covered(poly: Point[], b: Box): number {
  const insides: ((p: Point) => number)[] = [
    (p) => p[0] - b.x,
    (p) => b.x + b.w - p[0],
    (p) => p[1] - b.y,
    (p) => b.y + b.h - p[1],
  ];
  let ring = poly;
  for (const inside of insides) {
    const out: Point[] = [];
    ring.forEach((q, i) => {
      const p = ring.at(i - 1)!;
      const [a, b] = [inside(p), inside(q)];
      const cut = a / (a - b);
      if (a >= 0 !== b >= 0) out.push([p[0] + (q[0] - p[0]) * cut, p[1] + (q[1] - p[1]) * cut]);
      if (b >= 0) out.push(q);
    });
    ring = out;
  }
  const twice = ring.reduce((sum, q, i) => sum + ring.at(i - 1)![0] * q[1] - q[0] * ring.at(i - 1)![1], 0);
  return Math.abs(twice) / 2;
}

/** The corners of a track's car spaces. */
export function spaces(layout: Layout): { length: number; poly: Point[] }[] {
  const w = layout.car_width / 2;
  return layout.segments.flatMap((s) =>
    s.cars.map(([x, y, deg]) => {
      const [cos, sin] = [Math.cos((deg * Math.PI) / 180), Math.sin((deg * Math.PI) / 180)];
      const l = s.length / 2;
      const corners: Point[] = [[-l, -w], [l, -w], [l, w], [-l, w]];
      return { length: s.cars.length, poly: corners.map(([u, v]): Point => [x + cos * u - sin * v, y + sin * u + cos * v]) };
    }),
  );
}

/** From a point to a box; zero inside it. */
const away = (b: Box, p: { x: number; y: number }) =>
  Math.hypot(Math.max(b.x - p.x, p.x - b.x - b.w, 0), Math.max(b.y - p.y, p.y - b.y - b.h, 0));

const touching = (a: Box, b: Box) =>
  a.x < b.x + b.w + ROOM && b.x < a.x + a.w + ROOM && a.y < b.y + b.h + ROOM && b.y < a.y + a.h + ROOM;

/** A name on one line, and broken at each of its spaces. */
const breaks = (name: string): string[][] => [
  [name],
  ...[...name.matchAll(/ /g)].map(({ index }) => [name.slice(0, index), name.slice(index + 1)]),
];

/** Places every name at a lettering size, given how wide a line is at that size. */
export function placeLabels(layout: Layout, size: number, width: (line: string) => number): Map<string, Label> {
  const { cities, square, city_radius: radius } = layout;
  const [W, H] = layout.size;
  const legend = legendBox(layout);
  const tracks = spaces(layout).map(({ length, poly }) => {
    const [xs, ys] = [poly.map((p) => p[0]), poly.map((p) => p[1])];
    const [x, y] = [Math.min(...xs), Math.min(...ys)];
    return { length, poly, area: covered(poly, { x: 0, y: 0, w: W, h: H }), x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
  });

  /** What a place costs, other names aside. */
  function cost(city: LayoutCity, box: Box): number {
    let sum = 0;
    for (const t of tracks) {
      if (!touching(box, t)) continue;
      // A route's length is read by counting its spaces, so one hidden whole costs far more than
      // two half hidden, and most on a short route.
      const hidden = covered(t.poly, box) / t.area;
      sum += (4 * hidden + 40 * hidden ** 4) * (1 + 1 / t.length);
    }
    for (const other of cities) {
      if (other === city) continue;
      const gap = away(box, other);
      if (gap < radius + ROOM) sum += NEVER;
      else if (gap < away(box, city) + 8) sum += 12; // it would read as that city's name
    }
    return legend && touching(box, legend) ? sum + NEVER : sum;
  }

  type Place = Label & { cost: number };
  function places(city: LayoutCity): Place[] {
    const out: Place[] = [];
    const add = (box: Box, lines: string[], align: Label['align'], extra: number) => {
      if (box.x < square + 2 || box.y < square + 2 || box.x + box.w > W - square - 2 || box.y + box.h > H - square - 2) return;
      out.push({ ...box, lines, align, cost: cost(city, box) + extra });
    };
    for (const lines of breaks(city.name)) {
      const w = Math.max(...lines.map(width)) + 2 * PLAQUE.padX * size;
      const h = (PLAQUE.cap + (lines.length - 1) * PLAQUE.line + 2 * PLAQUE.padY) * size;
      if (lines.length === 1) {
        const [x, y, left, above] = city.label;
        add({ x: x - left * w, y: y - above * h, w, h }, lines, 'middle', -1);
      }
      for (const gap of GAPS) {
        const reach = radius + 2 + gap * size;
        for (let i = 0; i < TURNS; i++) {
          const [dx, dy] = [Math.cos((i * 2 * Math.PI) / TURNS), Math.sin((i * 2 * Math.PI) / TURNS)];
          // As near as it can be in that direction and stay clear of the dot.
          const t = Math.min((w / 2 + reach) / Math.abs(dx), (h / 2 + reach) / Math.abs(dy));
          const align = t * dx > w / 2 ? 'start' : t * dx < -w / 2 ? 'end' : 'middle';
          add({ x: city.x + t * dx - w / 2, y: city.y + t * dy - h / 2, w, h }, lines, align, 3 * gap + (lines.length - 1) / 2);
        }
      }
    }
    return out.sort((a, b) => a.cost - b.cost);
  }

  // Each name in turn takes its best place given the others, until none wants to move.
  const options = cities.map(places);
  const chosen = options.map((o) => o[0]!);
  for (let round = 0, moved = true; moved && round < 30; round++) {
    moved = false;
    options.forEach((all, i) => {
      const total = (p: Place) => chosen.reduce((sum, q, j) => (j !== i && touching(p, q) ? sum + NEVER : sum), p.cost);
      let least = total(chosen[i]!);
      for (const p of all) {
        if (p.cost >= least) break;
        const c = total(p);
        if (c < least) [chosen[i], least, moved] = [p, c, true];
      }
    });
  }
  return new Map(cities.map((c, i) => [c.name, chosen[i]!]));
}
