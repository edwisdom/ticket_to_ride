<!--
  The face-up cards and the two draw piles. Each is a button only while the viewer holds a
  legal action for it, so the rules -- no face-up locomotive on a second draw, no tickets
  mid-turn -- stay the server's.
-->
<script lang="ts">
  import type { Action, DrawAction, DrawTicketsAction, LogEntry, View } from '../api/protocol';
  import type { BoardModel } from '../board/layout';
  import CardBack from '../cards/CardBack.svelte';
  import TrainCard from '../cards/TrainCard.svelte';

  interface Props {
    model: BoardModel;
    view: View;
    legal: Action[];
    last: LogEntry | null;
    onact: (action: Action) => void;
  }
  let { model, view, legal, last, onact }: Props = $props();

  const draws = $derived(legal.filter((a): a is DrawAction => a.kind === 'draw'));
  const fromSlot = (slot: number) => draws.find((a) => a.slot === slot);
  const fromDeck = $derived(draws.find((a) => a.slot === null));
  const tickets = $derived(legal.find((a): a is DrawTicketsAction => a.kind === 'draw_tickets'));
  // The slot the last move took from refills: let the new card arrive visibly.
  const refilled = $derived(last?.action.kind === 'draw' ? last.action.slot : null);
  const active = $derived(legal.length > 0);
</script>

<section class="panel market" aria-label="Cards to draw">
  <div class="faceup">
    {#each view.faceup as card, slot (slot)}
      {@const action = fromSlot(slot)}
      {#key `${view.ply}-${slot}-${card}`}
        <button
          class="slot"
          class:fresh={refilled === slot}
          disabled={!action}
          title={action?.label}
          onclick={() => action && onact(action)}
        >
          {#if card !== null}
            <TrainCard color={model.cardKinds[card]!} width="100%" muted={active && !action} />
          {:else}
            <span class="empty"></span>
          {/if}
        </button>
      {/key}
    {/each}
  </div>
  <div class="piles">
    <button class="pile" disabled={!fromDeck} title={fromDeck?.label} onclick={() => fromDeck && onact(fromDeck)}>
      <CardBack kind="train" width={26} />
      <span>Deck <b>{view.deck}</b></span>
    </button>
    <button class="pile" disabled={!tickets} title={tickets?.label} onclick={() => tickets && onact(tickets)}>
      <CardBack kind="ticket" width={54} />
      <span>Tickets <b>{view.ticket_deck}</b></span>
    </button>
  </div>
</section>

<style>
  .market {
    padding: 6px 10px;
  }
  .faceup {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(50px, 1fr));
    gap: 4px;
    max-width: 420px;
    margin: 0 auto;
  }
  .slot,
  .pile {
    background: none;
    border: 0;
    padding: 2px;
    border-radius: 7px;
    color: inherit;
  }
  .slot:not(:disabled):hover,
  .pile:not(:disabled):hover {
    background: rgb(201 163 90 / 0.35);
    filter: none;
    transform: translateY(-2px);
  }
  .slot:disabled,
  .pile:disabled {
    opacity: 1;
  }
  .slot.fresh {
    animation: deal 500ms ease-out;
  }
  @keyframes deal {
    from {
      transform: translateY(-14px) rotate(-6deg);
      opacity: 0;
    }
  }
  .empty {
    display: block;
    width: 100%;
    aspect-ratio: 100 / 140;
    border: 2px dashed var(--paper-line);
    border-radius: 6px;
  }
  .piles {
    display: flex;
    justify-content: space-evenly;
    margin-top: 4px;
  }
  .pile {
    gap: 8px;
    padding: 2px 8px;
    font: 600 14px var(--caps);
    color: var(--ink-soft);
  }
  .pile b {
    font: 700 17px var(--sans);
    font-variant-numeric: lining-nums;
    color: var(--ink);
  }
</style>
