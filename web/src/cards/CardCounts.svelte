<!--
  Card counts as a table: a column per card type, so every row is even and two piles compare
  colour by colour.
-->
<script lang="ts">
  import type { CardKind } from '../board/layout';
  import { SWATCH } from '../board/palette';
  import CardIcon from './CardIcon.svelte';

  interface Props {
    kinds: CardKind[];
    rows: { name: string; title: string; counts: number[] }[];
  }
  let { kinds, rows }: Props = $props();
</script>

<table>
  <thead>
    <tr>
      <td></td>
      {#each kinds as kind (kind)}
        <th scope="col" title={SWATCH[kind].label} aria-label={SWATCH[kind].label}><CardIcon {kind} /></th>
      {/each}
    </tr>
  </thead>
  <tbody>
    {#each rows as row (row.name)}
      <tr title={row.title}>
        <th scope="row">{row.name}</th>
        {#each row.counts as n, i (i)}<td class:none={n === 0}>{n}</td>{/each}
      </tr>
    {/each}
  </tbody>
</table>

<style>
  table {
    width: 100%;
    height: 100%;
    table-layout: fixed;
    border-collapse: collapse;
    text-align: center;
    font: 600 14.5px/1.3 var(--sans);
    font-variant-numeric: lining-nums tabular-nums;
    cursor: help;
  }
  thead td {
    width: 60px;
  }
  thead th {
    padding: 0;
  }
  thead th > :global(svg) {
    margin: 0 auto;
  }
  tbody th {
    font: 600 13px var(--caps);
    color: var(--ink-soft);
    text-align: left;
  }
  .none {
    opacity: 0.4;
  }
</style>
