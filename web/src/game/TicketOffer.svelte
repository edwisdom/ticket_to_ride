<!--
  A ticket keep: the offer, which to keep, and the legal keep that matches the choice. The
  server lists every subset it allows, so the minimum is its rule, not ours.

  Tickets are judged against the map, so the box opens where it hides the least of it, wherever
  the page has put the map. Its header drags it anywhere in the window.
-->
<script lang="ts">
  import { untrack } from 'svelte';
  import type { KeepAction } from '../api/protocol';
  import type { BoardModel } from '../board/layout';
  import TicketCard from '../cards/TicketCard.svelte';
  import { EDGE, openAt, place, rememberSpot, storedSpot } from './placement';

  interface Props {
    /** The game's id: where the player puts the box holds for the game's later offers. */
    game: string;
    /** The map on screen, for the box to keep off. */
    map: () => Element | null;
    model: BoardModel;
    offer: number[];
    keeps: KeepAction[];
    opening: boolean;
    onkeep: (action: KeepAction) => void;
    onhoverticket: (cities: [string, string] | null) => void;
  }
  let { game, map, model, offer, keeps, opening, onkeep, onhoverticket }: Props = $props();

  let chosen = $state<number[]>([]);
  const fewest = $derived(Math.min(...keeps.map((k) => k.count)));
  const key = (idxs: number[]) => [...idxs].sort((a, b) => a - b).join(',');
  const match = $derived(keeps.find((k) => key(k.offer_indices) === key(chosen)));

  const toggle = (i: number) => (chosen = chosen.includes(i) ? chosen.filter((c) => c !== i) : [...chosen, i]);

  /** Where the player dragged the box, if they have. */
  let put = $state(storedSpot(untrack(() => game)));
  const box = $state({ w: 0, h: 0 });
  const room = $state({ w: 0, h: 0 });
  /** Until they do, it keeps off the map, which is measured as the box opens and again whenever the
   * window or the box changes size. */
  const spot = $derived(put ? place(put, box, room) : openAt(map()?.getBoundingClientRect(), box, room));

  /** The pointer dragging the box, and where on the box it holds it. */
  let held: { id: number; x: number; y: number } | null = null;

  type HeaderEvent = PointerEvent & { currentTarget: HTMLElement };

  function grab(e: HeaderEvent) {
    // One pointer drags: not the right button, nor a second finger.
    if (!e.isPrimary || e.button !== 0) return;
    // A quick pull uncovers what the box lay on; over the top bar the browser would then drag
    // the link it finds there instead.
    e.preventDefault();
    held = { id: e.pointerId, x: e.clientX - spot.x, y: e.clientY - spot.y };
    e.currentTarget.setPointerCapture(e.pointerId);
  }

  function drag(e: HeaderEvent) {
    if (e.pointerId !== held?.id) return;
    // A context menu can swallow the release: let go once the pointer moves with nothing pressed.
    if (!e.buttons) return e.currentTarget.releasePointerCapture(e.pointerId);
    put = place({ x: e.clientX - held.x, y: e.clientY - held.y }, box, room);
  }

  function drop(e: PointerEvent) {
    if (e.pointerId !== held?.id) return;
    held = null;
    if (put) rememberSpot(game, put);
  }
</script>

<svelte:window bind:innerWidth={room.w} bind:innerHeight={room.h} />

<div
  class="offer panel"
  role="dialog"
  aria-label="Choose tickets to keep"
  style="left: {spot.x}px; top: {spot.y}px; --edge: {EDGE}px"
  bind:offsetWidth={box.w}
  bind:offsetHeight={box.h}
>
  <header
    role="presentation"
    title="Drag to move"
    onpointerdown={grab}
    onpointermove={drag}
    onlostpointercapture={drop}
  >
    <h3>{opening ? 'Your opening tickets' : 'New tickets'}</h3>
    <span>keep at least {fewest}</span>
  </header>
  <div class="body">
    {#each offer as id, i (id)}
      {@const t = model.tickets[id]}
      {#if t}
        <button class="pick" class:on={chosen.includes(i)} onclick={() => toggle(i)} aria-pressed={chosen.includes(i)}>
          <TicketCard layout={model.layout} a={t.a} b={t.b} points={t.points} onhover={onhoverticket} />
          <span class="tick">{chosen.includes(i) ? 'Keep' : 'Return'}</span>
        </button>
      {/if}
    {/each}
    <div class="actions">
      <button disabled={!match} onclick={() => match && onkeep(match)}>
        {match ? `Keep ${match.count}` : `Choose at least ${fewest}`}
      </button>
      <button class="quiet" onclick={() => (chosen = offer.map((_, i) => i))}>All</button>
    </div>
  </div>
</div>

<style>
  .offer {
    position: fixed;
    z-index: 5;
    display: flex;
    flex-direction: column;
    width: 360px;
    max-width: calc(100% - 2 * var(--edge));
    max-height: calc(100% - 2 * var(--edge));
    /* The ring marks it as the thing to answer. The shadow ends short of the map. */
    box-shadow:
      0 0 0 2px var(--gilt),
      0 3px 8px rgb(0 0 0 / 0.5);
  }
  .offer header {
    flex: none;
    cursor: grab;
    touch-action: none;
    -webkit-user-select: none;
    user-select: none;
  }
  .offer header:active {
    cursor: grabbing;
  }
  /* A grip: two columns of dots. */
  .offer h3::before {
    content: '';
    display: inline-block;
    width: 8px;
    height: 12px;
    margin-right: 8px;
    background: radial-gradient(circle, var(--gilt) 1.2px, transparent 1.6px) 0 0 / 4px 4px;
  }
  .offer header span {
    font-size: 13px;
    color: var(--paper-deep);
  }
  /* Two tickets to a row, the buttons in the place of a fourth. The tickets shrink with a narrow
     window, so that the box does not grow tall and reach the map; only a very narrow one gets a
     ticket to a row. What does not fit scrolls: nothing here is ever cut off. */
  .offer .body {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    justify-items: center;
    gap: 6px;
    padding: 8px;
    overflow-y: auto;
  }
  .pick {
    position: relative;
    width: 100%;
    max-width: 168px;
    padding: 4px;
    background: transparent;
    border: 2px solid transparent;
    color: var(--ink-soft);
  }
  .pick:hover {
    filter: none;
    background: rgb(201 163 90 / 0.2);
  }
  .pick.on {
    border-color: var(--good);
    background: rgb(47 122 58 / 0.12);
    color: var(--good);
  }
  .pick :global(.ticket) {
    width: 100%;
  }
  /* In the ticket's empty corner, under its points. */
  .tick {
    position: absolute;
    left: 81%;
    bottom: 19%;
    transform: translateX(-50%);
    font: 700 12.5px var(--caps);
  }
  .actions {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 8px;
  }
  /* After two tickets the buttons have a row to themselves. */
  .actions:nth-child(odd) {
    grid-column: 1 / -1;
  }
</style>
