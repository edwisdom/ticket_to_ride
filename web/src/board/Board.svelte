<!--
  The board: the static background, then routes, trains, cities and score markers on top.

  Everything game-specific comes in as props, indexed by the engine's segment and seat
  numbers; the board knows no rules. A segment is drawn as its car spaces in the card colour,
  dimmed when closed (the other half of a double, in a 2-3 player game), and covered by trains
  in the owner's colour when claimed: raised, shadowed and coupled, so a claimed route never
  reads as unclaimed spaces of the same colour.
-->
<script lang="ts">
  import { onMount } from 'svelte';
  import { fade, type TransitionConfig } from 'svelte/transition';
  import BoardBackground from './BoardBackground.svelte';
  import type { BoardModel, LayoutCity, Segment } from './layout';
  import { couplings, scoreMarkers } from './geometry';
  import { PLAQUE, placeLabels } from './labels';
  import { RAYS, SEAT_COLORS, SWATCH, SYMBOL, seatColor, type Light } from './palette';
  import { textWidth } from './measure';
  import { plural } from '../format';

  interface Props {
    model: BoardModel;
    /** Per segment, the seat that claimed it. */
    owner?: (number | null)[];
    /** Per segment, whether it is a closed half of a double. */
    closed?: boolean[];
    /** Per seat, the score on the track. */
    scores?: number[];
    /** Cities to keep lit: the ends of the tickets held. */
    lit?: Map<string, Light>;
    /** Cities to point out, e.g. a hovered ticket's: lit more than any. */
    highlight?: string[];
    /** Segments that can be clicked; none when absent. */
    selectable?: Set<number> | null;
    /** The segment the last move claimed: its train is pointed out. */
    recent?: number | null;
    onselect?: (segment: number) => void;
    onhover?: (segment: number | null) => void;
  }

  let {
    model,
    owner = [],
    closed = [],
    scores = [],
    lit = new Map(),
    highlight = [],
    selectable = null,
    recent = null,
    onselect,
    onhover,
  }: Props = $props();

  const layout = $derived(model.layout);
  const [W, H] = $derived(layout.size);
  const CW = $derived(layout.car_width);
  // Ids inside an inline SVG are document-wide, so each board gets its own.
  const id = `fg-${Math.random().toString(36).slice(2, 8)}`;

  /** The board's width on screen, and how many board units make a pixel there. */
  let shown = $state(0);
  const px = $derived(shown ? W / shown : 1);

  // City names are drawn at a size that can be read, whatever the board's: the smaller it is, the
  // larger they are in board units, up to where the tracks would vanish under them.
  const FACE = '700 100px "Alegreya SC"';
  const lettering = $derived(Math.min(Math.max(Math.round(12.5 * px), layout.label_size), 2 * layout.label_size));
  let fontsLoaded = $state(false);
  onMount(() => {
    document.fonts.load(FACE).then(() => (fontsLoaded = true));
  });
  /** How far a light reaches: as far as the lettering is large, and well clear of the dot. */
  const beam = $derived(Math.max(lettering, 1.8 * layout.city_radius));
  const labels = $derived.by(() => {
    void fontsLoaded;
    return placeLabels(layout, lettering, (line) => (textWidth(line, FACE) / 100 + line.length * layout.label_tracking) * lettering);
  });

  let hovered = $state<number | null>(null);
  const hot = $derived(layout.cities.filter((c) => highlight.includes(c.name)));
  const hoveredSeg = $derived(hovered === null ? null : model.segments[hovered]);

  /** A train car lands on its space: dropped in, one car after another. */
  function drop(_node: Element, { delay = 0 }: { delay?: number }): TransitionConfig {
    return { delay, duration: 380, css: (t) => `opacity: ${t}; transform: translateY(${(1 - t) * -14}px)` };
  }

  function hover(seg: number | null) {
    hovered = seg;
    onhover?.(seg);
  }

  const claimed = $derived(model.segments.filter((s) => owner[s.index] != null));
  const markers = $derived(scoreMarkers(scores, layout.track, layout.square));

  /** A route's tooltip, drawn in pixels: its size on screen does not follow the board's. */
  function tip(seg: Segment) {
    const mid = seg.cars[Math.floor(seg.cars.length / 2)]!;
    const points = model.routePoints[seg.length - 1] ?? 0;
    const text = `${seg.a} – ${seg.b}`;
    const sub = `${seg.length} ${SWATCH[seg.color].label.toLowerCase()} · ${plural(points, 'point')}`;
    const w = Math.max(textWidth(text, '700 15px "Alegreya Sans"'), textWidth(sub, '500 14px "Alegreya Sans"')) + 20;
    const x = Math.min(Math.max(mid[0] - (w / 2) * px, layout.square + 4), W - layout.square - w * px - 4);
    const y = mid[1] > H / 2 ? mid[1] - 18 - 46 * px : mid[1] + 18;
    return { x, y, w, text, sub };
  }
</script>

<div class="board" style="aspect-ratio: {W} / {H}" bind:clientWidth={shown}>
  <BoardBackground {layout} routePoints={model.routePoints} />
  <svg class="layer" viewBox="0 0 {W} {H}" role="group" aria-label="{layout.map} board">
    <defs>
      {#each SEAT_COLORS as c, seat (seat)}
        <linearGradient id="{id}-train-{seat}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color={c.light} />
          <stop offset="0.45" stop-color={c.fill} />
          <stop offset="1" stop-color={c.dark} />
        </linearGradient>
      {/each}
      <filter id="{id}-shadow" x="-30%" y="-60%" width="160%" height="220%">
        <feGaussianBlur stdDeviation="1.6" />
      </filter>
      <filter id="{id}-glow" x="-60%" y="-60%" width="220%" height="220%">
        <feDropShadow dx="0" dy="0" stdDeviation={beam * 0.35} flood-color="#ffb52e" />
        <feDropShadow dx="0" dy="0" stdDeviation={beam * 0.15} flood-color="#ffb52e" />
      </filter>
    </defs>

    <!-- Unclaimed car spaces. -->
    {#each model.segments as seg (seg.index)}
      {@const sw = SWATCH[seg.color]}
      {@const isClosed = closed[seg.index] ?? false}
      {@const canPick = selectable?.has(seg.index) ?? false}
      <g
        class="segment"
        class:closed={isClosed}
        class:pickable={canPick}
        class:hovered={hovered === seg.index}
        role="button"
        tabindex={canPick ? 0 : -1}
        aria-disabled={!canPick}
        aria-label="{seg.a} to {seg.b}, {seg.length} {sw.label}"
        onmouseenter={() => hover(seg.index)}
        onmouseleave={() => hover(null)}
        onclick={() => canPick && onselect?.(seg.index)}
        onkeydown={(e) => canPick && (e.key === 'Enter' || e.key === ' ') && onselect?.(seg.index)}
      >
        <!-- A route is one thing to point at and click, the gaps between its spaces included. -->
        <polyline class="gaps" points={seg.cars.map(([x, y]) => `${x},${y}`).join(' ')} stroke-width={CW} />
        {#each seg.cars as [x, y, deg], k (k)}
          {@const L = seg.carLength}
          <g transform="translate({x} {y}) rotate({deg})">
            <rect class="space" x={-L / 2} y={-CW / 2} width={L} height={CW} rx="2.2" fill={sw.fill} stroke={sw.dark} />
            <rect class="inset" x={-L / 2 + 1.6} y={-CW / 2 + 1.6} width={L - 3.2} height={CW - 3.2} rx="1.2" />
            {#if seg.color !== 'gray'}
              <path d={SYMBOL[seg.color]} transform="rotate({-deg}) scale({CW * 0.27})" fill={sw.ink} fill-rule="evenodd" />
            {/if}
          </g>
        {/each}
      </g>
    {/each}

    <!-- Trains on claimed routes. -->
    {#each claimed as seg (seg.index)}
      {@const seat = owner[seg.index] ?? 0}
      {@const c = seatColor(seat)}
      {@const L = seg.carLength}
      <g class="train" class:recent={seg.index === recent} pointer-events="none">
        {#each seg.cars as [x, y, deg], k (k)}
          <rect
            transform="translate({x + 1.8} {y + 2.6}) rotate({deg})"
            x={-L / 2 - 1}
            y={-CW / 2 - 1.5}
            width={L + 2}
            height={CW + 3}
            rx="3"
            fill="#1d1208"
            opacity="0.55"
            filter="url(#{id}-shadow)"
            in:fade={{ delay: k * 70 + 200, duration: 200 }}
          />
        {/each}
        {#each couplings(seg.cars, L + 2) as [x1, y1, x2, y2], k (k)}
          <line {x1} {y1} {x2} {y2} stroke={c.dark} stroke-width="3" stroke-linecap="round" in:fade={{ delay: seg.cars.length * 70 + 150 }} />
        {/each}
        {#each seg.cars as [x, y, deg], k (k)}
          <!-- The outer group drops (a CSS transform would replace an SVG one); the inner places. -->
          <g in:drop={{ delay: k * 70 }}>
            <g transform="translate({x} {y}) rotate({deg})">
              <rect x={-L / 2 - 1} y={-CW / 2 - 1.5} width={L + 2} height={CW + 3} rx="3" fill="url(#{id}-train-{seat % SEAT_COLORS.length})" stroke={c.dark} stroke-width="1.3" />
              <rect x={-L / 2 + 2.5} y={-CW / 2 + 0.3} width={L - 5} height="2.2" rx="1.1" fill="#fff" opacity="0.38" />
              {#each [-0.25, 0, 0.25] as f (f)}
                <line x1={f * L} y1={-CW / 2 + 0.5} x2={f * L} y2={CW / 2 - 0.5} stroke={c.dark} stroke-width="0.7" opacity="0.55" />
              {/each}
            </g>
          </g>
        {/each}
      </g>
    {/each}

    {#snippet dot(c: LayoutCity, light: Light | 'hot' | undefined)}
      <g class="city {light}" transform="translate({c.x} {c.y})" filter={light === 'hot' ? `url(#${id}-glow)` : undefined} pointer-events="none">
        {#if light}<g transform="scale({beam})"><path class="rays" d={RAYS} /></g>{/if}
        <circle r={layout.city_radius} fill="#3a2214" />
        <circle r={layout.city_radius - 1.8} fill="#f2e3bf" />
        <circle class="core" r={layout.city_radius - 3.4} />
      </g>
    {/snippet}
    {#snippet plaque(c: LayoutCity, light: Light | 'hot' | undefined)}
      {@const p = labels.get(c.name)!}
      <!-- A plaque may lie over a track, which must still be there to click. -->
      <g class="plaque {light}" pointer-events="none" font-size={lettering} text-anchor={p.align}>
        <rect x={p.x} y={p.y} width={p.w} height={p.h} rx={lettering * 0.15} />
        {#each p.lines as line, i (i)}
          {@const inset = PLAQUE.padX * lettering}
          <text
            x={p.align === 'start' ? p.x + inset : p.align === 'end' ? p.x + p.w - inset : p.x + p.w / 2}
            y={p.y + (PLAQUE.padY + PLAQUE.cap + i * PLAQUE.line) * lettering}>{line}</text>
        {/each}
      </g>
    {/snippet}
    <!-- Cities, then their plaques, so a plaque is never under a dot. -->
    {#each layout.cities as c (c.name)}{@render dot(c, lit.get(c.name))}{/each}
    {#each layout.cities as c (c.name)}{@render plaque(c, lit.get(c.name))}{/each}
    <!-- The pointed-out ones are drawn again, larger, over a map gone dim. -->
    {#if hot.length}
      <rect class="dusk" x={layout.square} y={layout.square} width={W - 2 * layout.square} height={H - 2 * layout.square} pointer-events="none" transition:fade={{ duration: 140 }} />
      {#each hot as c (c.name)}{@render dot(c, 'hot')}{/each}
      {#each hot as c (c.name)}{@render plaque(c, 'hot')}{/each}
    {/if}

    {#each markers as m (m.seat)}
      {@const c = seatColor(m.seat)}
      <g class="marker" transform="translate({m.x} {m.y})">
        <ellipse cx="1.5" cy="3" rx="13" ry="11" fill="#000" opacity="0.35" filter="url(#{id}-shadow)" />
        <circle r="12" fill="url(#{id}-train-{m.seat % SEAT_COLORS.length})" stroke={c.dark} stroke-width="1.5" />
        <circle r="5" fill="#fff" opacity="0.25" cx="-3" cy="-4" />
      </g>
    {/each}

    {#if hoveredSeg}
      {@const t = tip(hoveredSeg)}
      <g class="tip" pointer-events="none" transform="translate({t.x} {t.y}) scale({px})">
        <rect width={t.w} height="46" rx="5" />
        <text class="tip-title" x="10" y="19">{t.text}</text>
        <text class="tip-sub" x="10" y="37">{t.sub}</text>
      </g>
    {/if}
  </svg>
</div>

<style>
  .board {
    position: relative;
    display: grid;
    width: 100%;
  }
  .board > :global(*) {
    grid-area: 1 / 1;
  }
  .layer {
    display: block;
    width: 100%;
    height: auto;
  }
  .gaps {
    fill: none;
    stroke: transparent;
  }
  .space {
    stroke-width: 1.2;
  }
  .inset {
    fill: none;
    stroke: #fff8e6;
    stroke-width: 0.8;
    opacity: 0.55;
  }
  .segment {
    transition: opacity 120ms;
  }
  .train.recent {
    animation: claimed 2.4s ease-out;
  }
  @keyframes claimed {
    0%,
    40% {
      filter: drop-shadow(0 0 6px #ffe08a) drop-shadow(0 0 3px #ffe08a);
    }
  }
  .segment.closed {
    opacity: 0.28;
    filter: saturate(0.3);
  }
  .segment.pickable {
    cursor: pointer;
  }
  .segment.pickable .space {
    stroke: #ffd76a;
    stroke-width: 2.2;
  }
  .segment.hovered .space {
    stroke: #fff4cf;
    stroke-width: 2.4;
  }
  .segment:focus {
    outline: none;
  }
  .segment:focus-visible .space {
    stroke: #fff4cf;
    stroke-width: 2.4;
  }
  .core {
    fill: #b8432c;
  }
  /* Lights: a star around the dot, a gilded plaque. Outlined, so they show on any track or train,
     and told from other cities, and from each other, by shape, size and frame as well as colour. */
  .dusk {
    fill: #1d1208;
    opacity: 0.32;
  }
  .rays {
    fill: #ffd23e;
    stroke: #2b1206;
    stroke-width: 1.6px;
    stroke-linejoin: round;
    vector-effect: non-scaling-stroke;
  }
  .bright .rays {
    transform: scale(1.15);
  }
  .quiet .rays {
    transform: scale(0.85);
    fill: #efdca0;
    stroke-width: 1.2px;
  }
  .hot .rays {
    fill: #ffe45c;
    stroke-width: 2px;
    transform: scale(1.7);
    animation: shine 1.2s ease-in-out infinite alternate;
  }
  @keyframes shine {
    from {
      transform: scale(1.45);
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .hot .rays {
      animation: none;
    }
  }
  .bright .core,
  .hot .core {
    fill: #fffbe8;
  }
  .plaque rect {
    fill: #f6ecd0;
    stroke: #4a3220;
    stroke-width: 0.9;
  }
  .plaque text {
    font-family: 'Alegreya SC', serif;
    font-weight: 700;
    letter-spacing: 0.03em;
    fill: #2e1d10;
  }
  .plaque.quiet rect,
  .plaque.bright rect,
  .plaque.hot rect {
    vector-effect: non-scaling-stroke;
  }
  .plaque.quiet rect {
    fill: #f3dc98;
    stroke-width: 1px;
  }
  .plaque.bright rect {
    fill: #ffd23e;
    stroke: #2b1206;
    stroke-width: 1.6px;
  }
  .plaque.hot {
    transform-box: fill-box;
    transform-origin: center;
    transform: scale(1.2);
  }
  .plaque.hot rect {
    fill: #fff3a6;
    stroke: #2b1206;
    stroke-width: 2.2px;
  }
  .tip rect {
    fill: #2b1a10;
    opacity: 0.92;
  }
  .tip-title {
    font-family: 'Alegreya Sans', sans-serif;
    font-weight: 700;
    font-size: 15px;
    fill: #fbf1d8;
  }
  .tip-sub {
    font-family: 'Alegreya Sans', sans-serif;
    font-weight: 500;
    font-size: 14px;
    fill: #e2cfa6;
  }
</style>
