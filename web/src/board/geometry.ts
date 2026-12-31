import type { Car, Layout } from './layout';

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** The two ends of a car space's long axis. */
export function carEnds([x, y, deg]: Car, length: number): [[number, number], [number, number]] {
  const r = (deg * Math.PI) / 180;
  const dx = (Math.cos(r) * length) / 2;
  const dy = (Math.sin(r) * length) / 2;
  return [
    [x - dx, y - dy],
    [x + dx, y + dy],
  ];
}

/** Couplings between consecutive cars of a train: the closest pair of ends of each two. */
export function couplings(cars: Car[], length: number): [number, number, number, number][] {
  const out: [number, number, number, number][] = [];
  for (let i = 0; i + 1 < cars.length; i++) {
    const a = carEnds(cars[i]!, length);
    const b = carEnds(cars[i + 1]!, length);
    let best: [number, number, number, number] = [...a[0], ...b[0]];
    let bestD = Infinity;
    for (const p of a) {
      for (const q of b) {
        const d = Math.hypot(p[0] - q[0], p[1] - q[1]);
        if (d < bestD) {
          bestD = d;
          best = [p[0], p[1], q[0], q[1]];
        }
      }
    }
    out.push(best);
  }
  return out;
}

/** The route-points table in its own units: a title, then a row for each length of route. */
export const LEGEND = { w: 176, title: 32, row: 17, foot: 10 };

/** Where the table goes on the board. The layout's own is too small to read on a small board,
 * so it is drawn larger, away from the corner of the map it sits in. */
export function legendBox(layout: Layout): (Box & { scale: number }) | null {
  if (!layout.decor.legend) return null;
  const [x, y, k] = layout.decor.legend;
  const rows = Math.max(...layout.segments.map((s) => s.cars.length));
  const tall = LEGEND.title + rows * LEGEND.row + LEGEND.foot;
  const scale = 1.35 * k;
  const [w, h] = [LEGEND.w * scale, tall * scale];
  const [W, H] = layout.size;
  return {
    x: x < W / 2 ? x : x + LEGEND.w * k - w,
    y: y < H / 2 ? y : y + tall * k - h,
    w,
    h,
    scale,
  };
}

/** Markers on the score track: seats sharing a square fan out instead of hiding each other. */
export function scoreMarkers(
  scores: number[],
  track: [number, number][],
  square: number,
): { seat: number; x: number; y: number }[] {
  const bySquare = new Map<number, number[]>();
  scores.forEach((score, seat) => {
    const sq = ((score % track.length) + track.length) % track.length;
    bySquare.set(sq, [...(bySquare.get(sq) ?? []), seat]);
  });
  const out: { seat: number; x: number; y: number }[] = [];
  for (const [sq, seats] of bySquare) {
    const [x, y] = track[sq]!;
    seats.forEach((seat, k) => {
      const spread = (k - (seats.length - 1) / 2) * (square * 0.24);
      out.push({ seat, x: x + square / 2 + spread, y: y + square / 2 - spread * 0.4 });
    });
  }
  return out.sort((a, b) => a.seat - b.seat);
}
