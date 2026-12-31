<!--
  Tickets a seat holds, a line each. Pointing at one -- with the mouse, the keyboard or a tap --
  asks the board to point out its two cities.
-->
<script lang="ts">
  import type { TicketProgress } from '../api/protocol';
  import type { BoardModel } from '../board/layout';

  interface Props {
    model: BoardModel;
    tickets: TicketProgress[];
    /** The game is over: what is not connected has failed. */
    over?: boolean;
    onpoint?: (cities: [string, string] | null) => void;
  }
  let { model, tickets, over = false, onpoint }: Props = $props();

  /** The ticket with the focus stays pointed out when the mouse has moved on: a click or a tap
   * holds it. */
  let held: [string, string] | null = null;

  function state(t: TicketProgress): string {
    if (t.connected) return '✓ done';
    if (over) return '✗ failed';
    return t.remaining === null ? '✗ cut off' : `${t.remaining} to go`;
  }
</script>

<ul>
  {#each tickets as t (t.ticket)}
    {@const ticket = model.tickets[t.ticket]}
    {#if ticket}
      <li>
        <button
          class:done={t.connected}
          class:lost={!t.connected && (over || t.remaining === null)}
          onmouseenter={() => onpoint?.([ticket.a, ticket.b])}
          onmouseleave={() => onpoint?.(held)}
          onfocus={() => onpoint?.((held = [ticket.a, ticket.b]))}
          onblur={() => onpoint?.((held = null))}
          onclick={(e) => e.currentTarget.focus()}
        >
          <span class="points">{ticket.points}</span>
          <span class="cities">{ticket.a} – {ticket.b}</span>
          <span class="state">{state(t)}</span>
        </button>
      </li>
    {/if}
  {/each}
</ul>

<style>
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  li + li {
    border-top: 1px dotted var(--paper-line);
  }
  button {
    width: 100%;
    display: grid;
    grid-template-columns: 1.6em minmax(0, 1fr) auto;
    gap: 8px;
    align-items: baseline;
    padding: 2px 4px;
    border: 0;
    border-radius: 4px;
    background: none;
    color: var(--ink);
    font: 500 14px var(--sans);
    text-align: left;
    cursor: default;
  }
  button:hover:not(:disabled),
  button:focus {
    background: #ffe08a;
    filter: none;
  }
  .points {
    text-align: right;
    font-weight: 700;
    font-variant-numeric: lining-nums tabular-nums;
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
</style>
