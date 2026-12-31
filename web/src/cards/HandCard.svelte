<!--
  The cards of one colour in a hand, as one small card: the colour's symbol, and how many. A
  hand can hold nine kinds, so the symbol and the number are large and the railcar is left to
  the face-up cards.
-->
<script lang="ts">
  import type { CardKind } from '../board/layout';
  import { CARD_COLORS, SWATCH, SYMBOL } from '../board/palette';

  let { kind, count }: { kind: CardKind; count: number } = $props();

  const uid = `hand-${Math.random().toString(36).slice(2, 8)}`;
  const sw = $derived(SWATCH[kind]);
  const loco = $derived(kind === 'locomotive');
</script>

<svg class="card" viewBox="0 0 60 80" role="img" aria-label="{count} {sw.label.toLowerCase()}">
  <title>{count} {sw.label.toLowerCase()}</title>
  <rect x="0.7" y="0.7" width="58.6" height="78.6" rx="6" fill="#f8efd6" stroke="#3b2a1a" stroke-width="1.4" />
  {#if loco}
    <clipPath id="{uid}-field"><rect x="5" y="5" width="50" height="42" rx="3" /></clipPath>
    <g clip-path="url(#{uid}-field)">
      {#each CARD_COLORS as c, i (c)}
        <path d="M{-14 + i * 10} 48L{2 + i * 10} 4H{12 + i * 10}L{-4 + i * 10} 48Z" fill={SWATCH[c].fill} />
      {/each}
    </g>
    <circle cx="30" cy="26" r="17" fill="#f8efd6" stroke="#3b2a1a" />
  {:else}
    <rect x="5" y="5" width="50" height="42" rx="3" fill={sw.fill} stroke={sw.dark} />
  {/if}
  <path d={SYMBOL[kind]} transform="translate(30 26) scale(14)" fill={loco ? '#3a2b18' : sw.ink} fill-rule="evenodd" />
  <text x="30" y="72" text-anchor="middle">{count}</text>
</svg>

<style>
  .card {
    display: block;
    width: 100%;
    height: auto;
    filter: drop-shadow(0 2px 3px rgb(0 0 0 / 0.3));
  }
  text {
    font: 700 28px 'Alegreya Sans', sans-serif;
    font-variant-numeric: lining-nums;
    fill: #2e1d10;
  }
</style>
