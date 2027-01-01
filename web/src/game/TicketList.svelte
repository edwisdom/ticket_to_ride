<!--
  Tickets, each with its small map: which two cities belong together, and how far apart they are, at
  a glance. Where the list takes its height from the big map, a line each instead.
  Pointing at one -- with the mouse, the keyboard or a tap -- asks the board to point out its two
  cities.
-->
<script lang="ts">
  import type { BoardModel } from '../board/layout';
  import TicketMap from '../cards/TicketMap.svelte';
  import type { TicketRow } from './tickets';

  interface Props {
    model: BoardModel;
    rows: TicketRow[];
    /** A line each, without the maps. */
    lines?: boolean;
    onpoint?: (cities: [string, string] | null) => void;
  }
  let { model, rows, lines = false, onpoint }: Props = $props();

  let pointed: number | null = null;
  /** The ticket with the focus stays pointed out when the mouse has moved on: a click or a tap
   * holds it. */
  let held: number | null = null;

  function point(ticket: number | null) {
    pointed = ticket;
    const t = ticket === null ? undefined : model.tickets[ticket];
    onpoint?.(t ? [t.a, t.b] : null);
  }
  /** Lets go of a ticket that is taken off the list while it is pointed out: no event says so. */
  function release(_: HTMLElement, ticket: number) {
    return {
      destroy() {
        if (held === ticket) held = null;
        if (pointed === ticket) point(held);
      },
    };
  }
</script>

<ul class:lines>
  {#each rows as row (row.ticket)}
    {@const ticket = model.tickets[row.ticket]}
    {#if ticket}
      <li>
        <button
          class={row.tone}
          aria-label="{ticket.a} to {ticket.b}, {ticket.points} points, {row.note}"
          use:release={row.ticket}
          onmouseenter={() => point(row.ticket)}
          onmouseleave={() => point(held)}
          onfocus={() => point((held = row.ticket))}
          onblur={() => point((held = null))}
          onclick={(e) => e.currentTarget.focus()}
        >
          {#if !lines}<TicketMap layout={model.layout} a={ticket.a} b={ticket.b} width={70} />{/if}
          <span class="worth"><b>{ticket.points}</b><span class="note">{row.note}</span></span>
          <span class="names"><span>{ticket.a}</span> <span>{ticket.b}</span></span>
        </button>
      </li>
    {/if}
  {/each}
</ul>

<style>
  /* Two to a row in a side column, so that the maps cost the panels below them little height; three
     only where three fit with their maps in full. */
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(clamp(138px, 35%, 150px), 1fr));
    gap: 2px 4px;
  }
  /* The map gives way to the names where there is no room for both in full. */
  button {
    width: 100%;
    display: grid;
    grid-template:
      'map worth' auto
      'map names' auto / minmax(0, 70px) auto;
    gap: 0 6px;
    place-content: center start;
    padding: 3px;
    border: 0;
    border-radius: 4px;
    background: none;
    color: var(--ink);
    font: 500 13px/1.15 var(--sans);
    text-align: left;
    white-space: nowrap;
    cursor: default;
  }
  button:hover:not(:disabled),
  button:focus {
    background: #ffe08a;
    filter: none;
  }
  button :global(svg) {
    grid-area: map;
    width: 100%;
    height: auto;
  }
  .worth {
    grid-area: worth;
    display: flex;
    gap: 6px;
  }
  /* The points, in the badge they have on a full ticket. */
  b {
    min-width: 20px;
    padding: 0 4px;
    border-radius: 9px;
    background: var(--oxblood);
    color: var(--cream);
    text-align: center;
    font-variant-numeric: lining-nums;
  }
  .names {
    grid-area: names;
  }
  .names span {
    display: block;
  }
  .note {
    color: var(--ink-soft);
    font-variant-numeric: lining-nums;
  }
  .good .note {
    color: var(--good);
    font-weight: 700;
  }
  .bad .note {
    color: var(--bad);
    font-weight: 700;
  }
  .lines {
    display: block;
  }
  .lines li + li {
    border-top: 1px dotted var(--paper-line);
  }
  .lines button {
    grid-template: 'points names note' / auto minmax(0, 1fr) auto;
    place-content: normal;
    align-items: baseline;
    padding: 2px 4px;
    font-size: 14px;
    white-space: normal;
  }
  .lines .worth {
    display: contents;
  }
  .lines .note {
    grid-area: note;
  }
  .lines .names span {
    display: inline;
  }
  .lines .names span + span::before {
    content: '– ';
  }
</style>
