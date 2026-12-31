<!--
  A seat's points and what they are made of: its trains and the tickets it has completed. What its
  unfinished tickets would cost stands apart, because nothing comes off before the game ends. Then
  they and the longest-route bonus join the sum, and the total is the score sheet's.

  A seat whose tickets are hidden has no total to show, only its train points, and they say so: a
  player would otherwise compare them with their own total.
-->
<script lang="ts">
  import type { Score, SeatView } from '../api/protocol';
  import type { BoardModel } from '../board/layout';
  import { num } from './explain';
  import { pointsOf } from './points';

  interface Props {
    model: BoardModel;
    seat: SeatView;
    /** The seat's line of the score sheet, once the game is over. */
    final?: Score;
  }
  let { model, seat, final }: Props = $props();

  const p = $derived(pointsOf(seat, model, final));
</script>

<!-- One line of text, which breaks between terms where it does not fit. -->
<div class="points">
  {#if p}
    <span><b class="total">{num(p.total)}</b> points</span>
    <span>= trains <b>{p.trains}</b></span>
    <span>+ tickets <b>{p.tickets}</b></span>
    {#if final}
      {#if p.unfinished}<span class="cost">− unfinished <b>{p.unfinished}</b></span>{/if}
      {#if p.longest}<span>+ longest route <b>{p.longest}</b></span>{/if}
    {:else if p.unfinished}
      <span class="cost open" title="A ticket still unfinished when the game ends costs its points. Nothing comes off before then.">
        (unfinished would cost <b>{p.unfinished}</b>)
      </span>
    {/if}
  {:else}
    <span title="Its ticket points stay hidden until the game ends."><b class="total">{seat.score}</b> train points</span>
  {/if}
</div>

<style>
  .points {
    font-size: 14px;
    font-variant-numeric: lining-nums;
  }
  span {
    white-space: nowrap;
  }
  span[title] {
    cursor: help;
  }
  .total {
    font-size: 17px;
  }
  .cost b {
    color: var(--bad);
  }
  .open {
    color: var(--ink-soft);
  }
</style>
