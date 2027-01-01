<!--
  The seats side by side, as everyone sees them: train points, train pieces left, cards, tickets and
  longest trail. Under another player's numbers, the cards known to be in its hand (face-up takes
  not yet spent); at the end, when hands are laid open, all of it, and its tickets.
-->
<script lang="ts">
  import type { Score, SeatView } from '../api/protocol';
  import type { BoardModel } from '../board/layout';
  import { seatColor } from '../board/palette';
  import CardChips from '../cards/CardChips.svelte';
  import Points from './Points.svelte';
  import TicketList from './TicketList.svelte';
  import { progress } from './tickets';

  interface Props {
    model: BoardModel;
    seats: SeatView[];
    /** The viewer's own seat, listed last: its hand is below. */
    viewer: number | null;
    /** Whose turn it is; null when the game is over. */
    current: number | null;
    name: (seat: number) => string;
    /** The score sheet's lines, once the game is over. */
    finals?: Score[];
    onpoint?: (cities: [string, string] | null) => void;
  }
  let { model, seats, viewer, current, name, finals, onpoint }: Props = $props();

  const ordered = $derived([...seats.filter((s) => s.seat !== viewer), ...seats.filter((s) => s.seat === viewer)]);
  const sum = (counts: number[]) => counts.reduce((a, b) => a + b, 0);
</script>

<section class="panel seats" aria-label="Players">
  <table>
    <thead>
      <tr>
        <td></td>
        <th title="Points for the routes claimed. Tickets are not in here.">Train points</th>
        <th title="The plastic trains placed on routes, one per space. Not cards. Ending a turn with {model.endTriggerTrains} or fewer starts the final round.">Train pieces</th>
        <th title="Train cards in hand.">Cards</th>
        <th>Tickets</th>
        <th title="The longest unbroken trail of track.">Longest</th>
      </tr>
    </thead>
    {#each ordered as s (s.seat)}
      <tbody class:current={s.seat === current}>
        <tr>
          <th scope="row" title={name(s.seat)}>
            <span class="seat-dot" style="background: {seatColor(s.seat).fill}"></span> {name(s.seat)}
          </th>
          <td>{s.score}</td>
          <td class:low={s.trains <= model.endTriggerTrains}>{s.trains}</td>
          <td>{s.hand_size}</td>
          <td>{s.ticket_count}</td>
          <td>{s.longest_trail}</td>
        </tr>
        {#if s.tickets}
          <tr><td class="more" colspan="6"><Points {model} seat={s} final={finals?.[s.seat]} /></td></tr>
        {/if}
        {#if s.seat !== viewer}
          {@const seen = s.hand ?? s.known}
          {@const n = sum(seen)}
          <tr>
            <td class="more" colspan="6">
              <p title={s.hand ? undefined : 'Cards taken face up and not yet spent: everyone saw them.'}>
                <span class="what">{s.hand ? 'held' : 'holds'}</span>
                {#if n || s.hand}<CardChips kinds={model.cardKinds} counts={seen} />{/if}
                {#if !s.hand}<span class="muted">{n ? '+ ' : ''}{s.hand_size - n} unseen</span>{/if}
              </p>
              {#if s.tickets}<TicketList {model} rows={progress(s.tickets, true)} {onpoint} />{/if}
            </td>
          </tr>
        {/if}
      </tbody>
    {/each}
  </table>
</section>

<style>
  .seats {
    padding: 5px 10px 7px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    text-align: center;
  }
  thead th {
    font: 600 13px/1 var(--caps);
    color: var(--ink-soft);
    vertical-align: bottom;
    padding: 0 4px 2px;
  }
  thead th[title] {
    cursor: help;
  }
  /* The names take what the numbers leave, and a long one is cut short. */
  tbody th {
    width: 100%;
    max-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font: 700 15.5px var(--caps);
    text-align: left;
    padding-left: 6px;
  }
  tbody td {
    font: 700 18px/1.4 var(--sans);
    font-variant-numeric: lining-nums tabular-nums;
  }
  .current {
    background: rgb(201 163 90 / 0.38);
  }
  .low {
    color: var(--bad);
  }
  .more {
    font: 500 14px var(--sans);
    text-align: left;
    padding: 0 0 4px 6px;
  }
  p {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 2px 10px;
    margin: 0;
  }
  p[title] {
    cursor: help;
  }
  .what {
    font: 600 14px var(--caps);
    color: var(--ink-soft);
  }
</style>
