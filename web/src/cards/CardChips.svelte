<!--
  Counts per card type as small chips in the card's colour, each with its symbol: a hand, a
  discard pile, what a seat cannot account for.
-->
<script lang="ts">
  import type { CardKind } from '../board/layout';
  import { SWATCH } from '../board/palette';
  import CardIcon from './CardIcon.svelte';

  interface Props {
    kinds: CardKind[];
    counts: number[];
    /** Leave out the types with none. */
    compact?: boolean;
  }
  let { kinds, counts, compact = true }: Props = $props();

  const shown = $derived(kinds.map((kind, i) => ({ kind, n: counts[i] ?? 0 })).filter((c) => !compact || c.n > 0));
</script>

<span class="chips">
  {#each shown as { kind, n } (kind)}
    <span class="chip" class:none={n === 0} title="{n} {SWATCH[kind].label.toLowerCase()}">
      <CardIcon {kind} />
      <span class="n">{n}</span>
    </span>
  {/each}
  {#if !shown.length}<span class="muted">none</span>{/if}
</span>

<style>
  .chips {
    display: inline-flex;
    flex-wrap: wrap;
    gap: 4px 8px;
    align-items: center;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
  }
  .chip.none {
    opacity: 0.35;
  }
  .n {
    min-width: 0.7em;
  }
</style>
