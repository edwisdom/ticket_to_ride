<!--
  The small map on a ticket: the board's land, the two cities and the line between them.
-->
<script lang="ts">
  import type { Layout } from '../board/layout';

  interface Props {
    layout: Layout;
    a: string;
    b: string;
    width: number;
    /** Its place inside another drawing. */
    x?: number;
    y?: number;
  }
  let { layout, a, b, width, x, y }: Props = $props();

  const uid = `ticket-${Math.random().toString(36).slice(2, 8)}`;
  const [W, H] = $derived(layout.size);
  const s = $derived(layout.square);
  // It shows the board's map area, fitted into this window.
  const win = { w: 104, h: 70 };
  const k = $derived(Math.min(win.w / (W - 2 * s), win.h / (H - 2 * s)));
  const ox = $derived((win.w - (W - 2 * s) * k) / 2 - s * k);
  const oy = $derived((win.h - (H - 2 * s) * k) / 2 - s * k);
  const city = (name: string) => {
    const c = layout.cities.find((c) => c.name === name);
    return c ? { x: ox + c.x * k, y: oy + c.y * k } : { x: 0, y: 0 };
  };
  /** The cities and the line keep their size when the map is drawn smaller than on a full ticket. */
  const mark = $derived(win.w / width);
  const pa = $derived(city(a));
  const pb = $derived(city(b));
  // A gentle arc between the two, as a hand-drawn line would be.
  const bow = $derived.by(() => {
    const mx = (pa.x + pb.x) / 2;
    const my = (pa.y + pb.y) / 2;
    const dx = pb.x - pa.x;
    const dy = pb.y - pa.y;
    return { x: mx - dy * 0.18, y: my + dx * 0.18 };
  });
</script>

<svg viewBox="0 0 {win.w} {win.h}" {x} {y} {width} height={(width * win.h) / win.w} aria-hidden="true">
  <defs>
    <clipPath id="{uid}-win"><rect width={win.w} height={win.h} rx="3" /></clipPath>
  </defs>
  <g clip-path="url(#{uid}-win)">
    <rect width={win.w} height={win.h} fill="#a9c6d3" />
    <path d={layout.basemap.thumb} transform="translate({ox} {oy}) scale({k})" fill="#e7d4a4" stroke="#7c8d93" stroke-width={0.8 / k} />
    <path d="M{pa.x} {pa.y}Q{bow.x} {bow.y} {pb.x} {pb.y}" fill="none" stroke="#8e2f22" stroke-width={1.6 * mark} stroke-dasharray="{3 * mark} {2 * mark}" />
    {#each [pa, pb] as p, i (i)}
      <circle cx={p.x} cy={p.y} r={3.2 * mark} fill="#b8432c" stroke="#3a2214" stroke-width={mark} />
    {/each}
  </g>
  <rect width={win.w} height={win.h} rx="3" fill="none" stroke="#4a3220" stroke-width="1" />
</svg>

<style>
  /* Half of the frame's line lies outside the window it is drawn around. */
  svg {
    overflow: visible;
  }
</style>
