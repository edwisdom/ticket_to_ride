<!--
  Tickets a seat holds, each with its small map: which two cities belong together, and how far apart
  they are, at a glance. Where the list takes its height from the big map, a line each instead.
  Pointing at one -- with the mouse, the keyboard or a tap -- asks the board to point out its two
  cities.
-->
<script lang="ts">
  import type { TicketProgress } from '../api/protocol';
  import type { BoardModel } from '../board/layout';
  import TicketMap from '../cards/TicketMap.svelte';

  interface Props {
    model: BoardModel;
    tickets: TicketProgress[];
    /** The game is over: what is not connected has failed. */
    over?: boolean;
    /** A line each, without the maps. */
    lines?: boolean;
    onpoint?: (cities: [string, string] | null) => void;
  }
  let { model, tickets, over = false, lines = false, onpoint }: Props = $props();

  /** The ticket with the focus stays pointed out when the mouse has moved on: a click or a tap
   * holds it. */
  let held: [string, string] | null = null;

  function state(t: TicketProgress): string {
    if (t.connected) return '✓ done';
    if (over) return '✗ failed';
    return t.remaining === null ? '✗ cut off' : `${t.remaining} to go`;
  }
</script>

<ul class:lines>
  {#each tickets as t (t.ticket)}
    {@const ticket = model.tickets[t.ticket]}
    {#if ticket}
      <li>
        <button
          class:done={t.connected}
          class:lost={!t.connected && (over || t.remaining === null)}
          aria-label="{ticket.a} to {ticket.b}, {ticket.points} points, {state(t)}"
          onmouseenter={() => onpoint?.([ticket.a, ticket.b])}
          onmouseleave={() => onpoint?.(held)}
          onfocus={() => onpoint?.((held = [ticket.a, ticket.b]))}
          onblur={() => onpoint?.((held = null))}
          onclick={(e) => e.currentTarget.focus()}
        >
          {#if !lines}<TicketMap layout={model.layout} a={ticket.a} b={ticket.b} width={70} />{/if}
          <span class="worth"><b>{ticket.points}</b><span class="state">{state(t)}</span></span>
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
  .state {
    color: var(--ink-soft);
    font-variant-numeric: lining-nums;
  }
  .done .state {
    color: var(--good);
    font-weight: 700;
  }
  .lost .state {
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
    grid-template: 'points names state' / auto minmax(0, 1fr) auto;
    place-content: normal;
    align-items: baseline;
    padding: 2px 4px;
    font-size: 14px;
    white-space: normal;
  }
  .lines .worth {
    display: contents;
  }
  .lines .state {
    grid-area: state;
  }
  .lines .names span {
    display: inline;
  }
  .lines .names span + span::before {
    content: '– ';
  }
</style>
