<!--
  A card type as a small disc in its colour with its symbol; the locomotive's is all colours.
-->
<script lang="ts">
  import type { CardKind } from '../board/layout';
  import { SWATCH, SYMBOL } from '../board/palette';

  let { kind }: { kind: CardKind } = $props();

  const uid = `icon-${Math.random().toString(36).slice(2, 8)}`;
  const sw = $derived(SWATCH[kind]);
</script>

<svg viewBox="-10 -10 20 20" width="16" height="16" aria-hidden="true">
  {#if kind === 'locomotive'}
    <defs>
      <linearGradient id="{uid}-rainbow" x1="0" y1="0" x2="1" y2="1">
        {#each ['#c83a30', '#e78a2c', '#f1cd3a', '#4e9a3c', '#2f6db3', '#b05aa6'] as c, i (c)}
          <stop offset={i / 5} stop-color={c} />
        {/each}
      </linearGradient>
    </defs>
    <circle r="9.5" fill="url(#{uid}-rainbow)" stroke="#3b2a1a" stroke-width="1" />
  {:else}
    <circle r="9.5" fill={sw.fill} stroke={sw.dark} stroke-width="1" />
  {/if}
  <path d={SYMBOL[kind]} transform="scale(5.2)" fill={kind === 'locomotive' ? '#2e1d10' : sw.ink} fill-rule="evenodd" />
</svg>

<style>
  svg {
    display: block;
  }
</style>
