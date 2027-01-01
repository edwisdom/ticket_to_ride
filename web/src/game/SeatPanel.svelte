<!--
  One seat of a game that is watched or reviewed, all of it in the open: banked points, train
  pieces left, its longest trail, its hand and its tickets.
-->
<script lang="ts">
  import type { Player, Score, SeatView } from '../api/protocol';
  import type { BoardModel } from '../board/layout';
  import { seatColor } from '../board/palette';
  import CardChips from '../cards/CardChips.svelte';
  import Points from './Points.svelte';
  import TicketList from './TicketList.svelte';
  import { progress } from './tickets';

  interface Props {
    model: BoardModel;
    seat: SeatView;
    player: Player | undefined;
    /** Its turn. */
    current?: boolean;
    /** The viewer's own seat. */
    mine?: boolean;
    /** Its final score, once the game is over. */
    final?: Score;
    /** Its tickets are a line each: the panel lies under the big map, and every bit of height counts. */
    lines?: boolean;
    onhoverticket?: (cities: [string, string] | null) => void;
  }
  let { model, seat, player, current = false, mine = false, final, lines = false, onhoverticket }: Props = $props();

  const color = $derived(seatColor(seat.seat));
</script>

<section class="seat panel" class:current>
  <header style="--seat: {color.fill}">
    <h3>
      <span class="seat-dot" style="background: {color.fill}"></span>
      {player?.name ?? `Seat ${seat.seat + 1}`}{#if mine}<span class="you"> (you)</span>{/if}
    </h3>
    {#if current}<span class="turn">to move</span>{/if}
  </header>
  <div class="body">
    <Points {model} {seat} {final} />
    <dl class="stats">
      <div
        class="supply"
        class:low={seat.trains <= model.endTriggerTrains}
        title="Train pieces left, of {model.trainsPerPlayer}: the plastic trains placed on routes, one per space. Not cards."
      >
        <dt>Train pieces</dt><dd>{seat.trains}</dd>
      </div>
      <div title="Train cards in hand."><dt>Cards</dt><dd>{seat.hand_size}</dd></div>
      <div><dt>Tickets</dt><dd>{seat.ticket_count}</dd></div>
      <div><dt>Longest</dt><dd>{seat.longest_trail}</dd></div>
    </dl>
    {#if seat.hand && !mine}
      <div class="line"><span class="what">Hand</span><CardChips kinds={model.cardKinds} counts={seat.hand} /></div>
    {/if}
    {#if seat.tickets}
      <div class="tickets"><TicketList {model} rows={progress(seat.tickets)} {lines} onpoint={onhoverticket} /></div>
    {/if}
  </div>
</section>

<style>
  .seat > header {
    background: linear-gradient(color-mix(in srgb, var(--seat) 55%, #2a0f0b), color-mix(in srgb, var(--seat) 35%, #1a0806));
  }
  .seat.current {
    box-shadow:
      0 0 0 2px var(--gilt),
      0 6px 18px rgb(0 0 0 / 0.35);
  }
  h3 {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .you {
    font-weight: 400;
    opacity: 0.8;
  }
  .turn {
    font: 600 12px var(--sans);
    color: var(--gilt-soft);
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }
  .stats {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    margin: 0 0 2px;
    text-align: center;
  }
  dt {
    font: 600 11px var(--caps);
    color: var(--ink-soft);
  }
  dd {
    margin: 0;
    font: 700 18px var(--sans);
    font-variant-numeric: lining-nums tabular-nums;
  }
  .supply {
    cursor: help;
  }
  .supply.low dd {
    color: var(--bad);
  }
  .line {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 14px;
  }
  .what {
    font: 600 12px var(--caps);
    color: var(--ink-soft);
    width: 44px;
  }
  .tickets {
    margin-top: 4px;
    border-top: 1px dotted var(--paper-line);
  }
</style>
