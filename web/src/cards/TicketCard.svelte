<!--
  A destination ticket: a cream stub with a small map of the board, the two cities and the
  line between them, and the points. Hovering it asks the board to point out its cities.
-->
<script lang="ts">
  import type { Layout } from '../board/layout';
  import TicketMap from './TicketMap.svelte';

  interface Props {
    layout: Layout;
    a: string;
    b: string;
    points: number;
    width?: number;
    onhover?: (cities: [string, string] | null) => void;
  }
  let { layout, a, b, points, width = 180, onhover }: Props = $props();
</script>

<svg
  class="ticket"
  viewBox="0 0 170 112"
  {width}
  role="img"
  aria-label="{a} to {b}, {points} points"
  onmouseenter={() => onhover?.([a, b])}
  onmouseleave={() => onhover?.(null)}
>
  <path
    d="M6 1H164A5 5 0 0 1 169 6V44A6 6 0 0 0 169 56V106A5 5 0 0 1 164 111H6A5 5 0 0 1 1 106V56A6 6 0 0 0 1 44V6A5 5 0 0 1 6 1Z"
    fill="#f6ecd0"
    stroke="#4a3220"
    stroke-width="1.2"
  />
  <TicketMap {layout} {a} {b} x={8} y={8} width={104} />
  <g class="points">
    <circle cx="141" cy="31" r="18" fill="#5c1d16" stroke="#c9a35a" stroke-width="2" />
    <text x="141" y="38" text-anchor="middle">{points}</text>
  </g>
  <text class="kind" x="141" y="63" text-anchor="middle">points</text>
  <text class="cities" x="10" y="95">{a}</text>
  <text class="cities" x="10" y="107">{b}</text>
</svg>

<style>
  .ticket {
    display: block;
    height: auto;
    filter: drop-shadow(0 2px 3px rgb(0 0 0 / 0.3));
  }
  .points text {
    font-family: 'Alegreya Sans', sans-serif;
    font-weight: 700;
    font-size: 21px;
    fill: #f6ecd0;
  }
  .kind {
    font-family: 'Alegreya SC', serif;
    font-size: 10px;
    fill: #6a5039;
  }
  .cities {
    font-family: 'Alegreya SC', serif;
    font-weight: 700;
    font-size: 11.5px;
    fill: #2e1d10;
  }
</style>
