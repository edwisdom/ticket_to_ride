<!--
  A game, played or watched. Everything on screen is the session's view of it; every move is
  one of the server's decoded legal actions, so the client knows no rules.
-->
<script lang="ts">
  import { onDestroy, untrack } from 'svelte';
  import { loadBoard } from '../api/boards';
  import { api } from '../api/http';
  import type { Action, ClaimAction, Glossary, KeepAction, PassAction } from '../api/protocol';
  import Board from '../board/Board.svelte';
  import type { BoardModel } from '../board/layout';
  import CardCounts from '../cards/CardCounts.svelte';
  import HandCard from '../cards/HandCard.svelte';
  import GameLog from '../game/GameLog.svelte';
  import { litCities } from '../game/lights';
  import Market from '../game/Market.svelte';
  import PaymentPicker from '../game/PaymentPicker.svelte';
  import Reasoning from '../game/Reasoning.svelte';
  import ScoreSheet from '../game/ScoreSheet.svelte';
  import SeatPanel from '../game/SeatPanel.svelte';
  import SeatTable from '../game/SeatTable.svelte';
  import { GameSession, SPEEDS, type Speed } from '../game/session.svelte';
  import TicketList from '../game/TicketList.svelte';
  import TicketOffer from '../game/TicketOffer.svelte';
  import { progress } from '../game/tickets';
  import { yourTurn } from '../game/turn';
  import { href } from '../router';

  let { id }: { id: string } = $props();

  // The app re-creates this screen for another game, so the id is read once.
  const session = new GameSession(untrack(() => id));
  // Development builds expose the session to the console, to drive a game from a script.
  if (import.meta.env.DEV) (globalThis as unknown as { session: GameSession }).session = session;
  onDestroy(() => session.close());

  let model = $state<BoardModel | null>(null);
  let failed = $state<string | null>(null);
  let glossary = $state<Glossary | null>(null);
  $effect(() => {
    const map = session.summary?.map;
    if (map && !model) loadBoard(map).then((m) => (model = m), (e: Error) => (failed = e.message));
  });
  $effect(() => {
    if (session.spectating && !glossary) api.glossary().then((g) => (glossary = g));
  });

  let picking = $state<number | null>(null);
  let pointing = $state<[string, string] | null>(null);
  let showOver = $state(true);

  const view = $derived(session.view);
  const summary = $derived(session.summary);
  const viewer = $derived(session.viewer);
  const legal = $derived(session.sent ? [] : session.legal);
  const claims = $derived(legal.filter((a): a is ClaimAction => a.kind === 'claim'));
  const keeps = $derived(legal.filter((a): a is KeepAction => a.kind === 'keep'));
  const pass = $derived(legal.find((a): a is PassAction => a.kind === 'pass'));
  const claimable = $derived(new Set(claims.map((a) => a.segment)));
  const closed = $derived(model && view ? model.segments.map((s) => view.closed.includes(s.index)) : []);
  const recent = $derived(session.last?.action.kind === 'claim' ? session.last.action.segment : null);
  const name = (seat: number) => summary?.seats.find((s) => s.seat === seat)?.player.name ?? `Seat ${seat + 1}`;
  const mine = $derived(view && viewer !== null ? view.seats[viewer] : undefined);

  // The viewer's own turn: the moves it allows and, when train pieces rule out every route, why.
  const own = $derived(
    view?.phase === 'main' && legal.length && model && mine ? yourTurn(legal, model, view, mine.trains) : null,
  );
  const prompt = $derived.by(() => {
    if (!view || session.over) return null;
    if (legal.length) {
      if (view.phase === 'initial_tickets') return 'Choose your opening tickets.';
      if (view.phase === 'ticket_keep') return 'Choose which tickets to keep.';
      if (view.phase === 'draw_second') return 'Draw one more card: from the deck, or a face-up card that is not a locomotive.';
      return own?.prompt ?? 'Your turn.';
    }
    if (session.sent) return 'Sending…';
    return `${name(view.current)} is ${view.phase === 'initial_tickets' || view.phase === 'ticket_keep' ? 'choosing tickets' : 'to move'}…`;
  });

  function act(action: Action) {
    picking = null;
    session.act(action);
  }

  function select(segment: number) {
    if (claimable.has(segment)) picking = segment;
  }

  const SPEED_LABELS: Record<Speed, string> = { slow: 'Slow', normal: 'Normal', fast: 'Fast', instant: 'Instant' };
</script>

{#if failed}
  <p class="notice error">{failed}</p>
{:else if !model || !view || !summary}
  <p class="notice">{session.error ?? 'Setting out…'}</p>
{:else}
  <div class="game" class:watching={session.spectating} style="--aspect: {model.layout.size[0] / model.layout.size[1]}">
    <div class="status">
      <div class="say">
        <span class="prompt" class:yours={legal.length > 0}>{prompt ?? 'Game over.'}</span>
        {#if own?.why}<span class="why">{own.why}</span>{/if}
      </div>
      {#if view.final_turns !== null && !session.over}
        <span class="final">Final round: {view.final_turns} turn{view.final_turns === 1 ? '' : 's'} left</span>
      {/if}
      {#if session.status !== 'open' && !session.over}
        <span class="conn">{session.status === 'reconnecting' ? 'Reconnecting…' : 'Connecting…'}</span>
      {/if}
      {#if session.error}<span class="error-chip">{session.error}</span>{/if}
      <span class="spacer"></span>
      {#if pass}<button onclick={() => act(pass)}>Pass</button>{/if}
      {#if session.spectating}
        <button class="ctl" onclick={() => session.togglePause()}>{session.paused ? 'Play' : 'Pause'}</button>
        <button class="ctl" onclick={() => session.step()} disabled={session.behind === 0}>Step</button>
      {/if}
      {#if session.behind > 0}<span class="behind">{session.behind} to show</span>{/if}
      <div class="choices speed" title="How fast the bots' moves are shown">
        {#each Object.keys(SPEEDS) as s (s)}
          <button class:on={session.speed === s} onclick={() => session.setSpeed(s as Speed)}>{SPEED_LABELS[s as Speed]}</button>
        {/each}
      </div>
    </div>
    <!-- It floats in the window, so the grid holds no place for it. -->
    {#if keeps.length && view.offer}
      {#key view.ply}
        <TicketOffer
          game={id}
          map={() => document.querySelector('.board-fit')}
          {model}
          offer={view.offer}
          {keeps}
          opening={view.phase === 'initial_tickets'}
          onkeep={act}
          onhoverticket={(c) => (pointing = c)}
        />
      {/key}
    {/if}

    <div class="board-area">
      <div class="board-fit">
        <Board
          {model}
          owner={view.owners}
          {closed}
          scores={view.seats.map((s) => s.score)}
          lit={litCities(view, viewer, model)}
          highlight={pointing ?? []}
          dim={!keeps.length}
          selectable={claimable.size ? claimable : null}
          {recent}
          onselect={select}
        />
      </div>
      {#if picking !== null && model.segments[picking]}
        <PaymentPicker
          {model}
          segment={model.segments[picking]!}
          options={claims.filter((c) => c.segment === picking)}
          trains={mine?.trains ?? 0}
          finalRound={view.final_turns !== null}
          onpick={act}
          onclose={() => (picking = null)}
        />
      {/if}
      {#if session.over && showOver}
        <div class="over panel">
          <header><h3>Final scores</h3><button class="quiet close" onclick={() => (showOver = false)}>Close</button></header>
          <div class="body">
            <ScoreSheet {model} scores={session.over.scores} seats={summary.seats} view={session.over.view} mine={viewer} />
            <div class="after">
              <a class="button" href={href.review(id)}>Review the game</a>
              <a class="button quiet" href={href.lobby()}>Back to the lobby</a>
              <span class="muted">Seed {session.over.seed}</span>
            </div>
          </div>
        </div>
      {/if}
    </div>

    {#if session.spectating}
      <div class="seats">
        {#each view.seats as seat (seat.seat)}
          <SeatPanel
            {model}
            {seat}
            player={summary.seats.find((s) => s.seat === seat.seat)?.player}
            current={view.current === seat.seat && !session.over}
            final={session.over?.scores[seat.seat]}
            lines
            onhoverticket={(c) => (pointing = c)}
          />
        {/each}
      </div>
    {/if}

    <aside class="side">
      <!-- Two columns where there is room for them; in one, the panels go in the order below. -->
      <div class="panels">
        <div class="column">
          {#if mine}
            <section class="panel mine" aria-label="Your hand and tickets">
              <div class="hand">
                {#each model.cardKinds as kind, type (kind)}
                  {#if mine.hand?.[type]}<HandCard {kind} count={mine.hand[type]} />{/if}
                {/each}
                {#if !mine.hand?.some((n) => n > 0)}<span class="muted">No cards yet.</span>{/if}
              </div>
              <TicketList {model} rows={progress(mine.tickets ?? [], session.over !== null)} onpoint={(c) => (pointing = c)} />
            </section>
          {/if}
          <section class="panel log" aria-label="Log"><GameLog log={session.log} /></section>
        </div>
        <div class="column">
          {#if mine}
            <SeatTable
              {model}
              seats={view.seats}
              {viewer}
              current={session.over ? null : view.current}
              {name}
              finals={session.over?.scores}
              onpoint={(c) => (pointing = c)}
            />
          {/if}
          <Market {model} {view} {legal} last={session.last} onact={act} />
          {#if session.spectating && session.explanation}
            <Reasoning
              explanation={session.explanation.explanation}
              entry={session.explanation.entry}
              thinkMs={session.explanation.thinkMs}
              {glossary}
              playerName={name(session.explanation.entry.seat)}
            />
          {/if}
          {#if view.unseen}
            <section class="panel counts" aria-label="On the table">
              <CardCounts
                kinds={model.cardKinds}
                rows={[
                  { name: 'Unseen', title: 'Cards you cannot account for: the deck, and what the others drew blind.', counts: view.unseen },
                  { name: 'Discards', title: 'Every card discarded so far: spent on routes.', counts: view.discard },
                ]}
              />
            </section>
          {/if}
        </div>
      </div>
    </aside>
  </div>
{/if}

<style>
  .notice {
    color: var(--paper);
    padding: 40px;
  }
  /* The map takes all it can. In a wide window its height is what runs out, so nothing but the
     status line shares that: every panel goes beside it, in the width its shape leaves over. */
  .game {
    --side: 360px;
    display: grid;
    grid-template-columns: minmax(0, calc((100vh - 108px) * var(--aspect))) minmax(var(--side), 1fr);
    grid-template-rows: auto minmax(0, 1fr);
    grid-template-areas:
      'status side'
      'board side';
    gap: 10px;
    padding: 10px 12px 12px;
    height: calc(100vh - 44px);
  }
  /* In a tall one its width runs out: it takes all of that, and the panels go under it. So they do
     in a narrow one, unless that is a good deal wider than tall: a phone on its side. */
  @media (max-aspect-ratio: 21/20), (max-width: 760px) and (max-aspect-ratio: 5/4) {
    .game:not(.watching) {
      grid-template-columns: minmax(0, 1fr);
      grid-template-rows: auto minmax(0, calc((100vw - 24px) / var(--aspect))) minmax(min(400px, 45vh), 1fr);
      grid-template-areas: 'status' 'board' 'side';
    }
  }
  /* There the status line would wrap into half the height beside the panels: it goes over them. */
  @media (max-width: 760px) and (min-aspect-ratio: 5/4) {
    .game {
      grid-template-areas:
        'status status'
        'board side';
    }
  }
  .game.watching {
    --side: 420px;
    grid-template-columns: minmax(0, 1fr) var(--side);
    grid-template-rows: auto minmax(0, 1fr) auto;
    grid-template-areas:
      'status side'
      'board side'
      'seats side';
  }
  .seats {
    grid-area: seats;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 10px;
    align-items: start;
  }
  .status {
    grid-area: status;
    display: flex;
    align-items: center;
    gap: 12px;
    color: var(--paper);
    min-height: 32px;
  }
  .say {
    display: flex;
    flex-direction: column;
  }
  .prompt {
    font: 600 16px var(--sans);
  }
  .prompt.yours {
    color: var(--gilt-soft);
  }
  .why {
    font-size: 13.5px;
    color: var(--paper-deep);
  }
  /* The chip and the controls keep their size; a long prompt wraps instead. */
  .final,
  .speed {
    flex: none;
  }
  .final {
    font: 700 13px var(--caps);
    color: #ffd27a;
    border: 1px solid #ffd27a;
    border-radius: 4px;
    padding: 1px 8px;
  }
  .conn,
  .behind {
    font-size: 13px;
    color: var(--paper-deep);
  }
  .error-chip {
    font-size: 13px;
    color: #ffb4a8;
  }
  .spacer {
    flex: 1;
  }
  .speed button,
  .ctl {
    font-size: 12.5px;
    padding: 3px 9px;
  }
  .board-area {
    grid-area: board;
    position: relative;
    container-type: size;
    display: grid;
    place-items: center;
    min-height: 0;
  }
  .board-fit {
    width: min(100cqw, calc(100cqh * var(--aspect)));
  }
  .side {
    grid-area: side;
    container-type: inline-size;
    min-height: 0;
  }
  .panels {
    display: flex;
    flex-direction: column;
    gap: 8px;
    height: 100%;
    overflow-y: auto;
  }
  .column {
    display: contents;
  }
  .panels :global(.panel) {
    flex: none;
  }
  .panels :global(.seats) {
    order: 1;
  }
  .panels .mine {
    order: 2;
    flex: 0 1 auto;
    min-height: 100px;
    padding: 8px 10px;
    overflow-y: auto;
  }
  /* On a phone the whole column scrolls, so there the hand and its tickets show in full. */
  @media (max-width: 760px) {
    .panels .mine {
      flex: none;
    }
  }
  .panels :global(.market) {
    order: 3;
  }
  .panels :global(.reasoning) {
    order: 4;
    flex: 1 1 260px;
  }
  .panels .counts {
    order: 5;
    padding: 6px 10px;
  }
  /* The log takes the room left over, however much there is of it to scroll through. */
  .panels .log {
    order: 6;
    flex: 1 0 74px;
    contain: size;
  }
  @container (min-width: 600px) {
    .panels {
      flex-direction: row;
    }
    .column {
      flex: 1 1 0;
      min-width: 0;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    /* Level with the log beside it, where that takes only a little stretching. */
    .panels .counts {
      flex: 1 0 auto;
      max-height: 130px;
    }
  }
  .hand {
    display: grid;
    grid-template-columns: repeat(9, minmax(0, 46px));
    gap: 5px;
    margin-bottom: 6px;
  }
  .hand .muted {
    grid-column: 1 / -1;
  }
  .over {
    position: absolute;
    z-index: 6;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    width: min(720px, 94%);
    max-height: 94%;
    overflow-y: auto;
  }
  .over .close {
    color: var(--cream);
    border-color: var(--gilt);
    padding: 2px 10px;
  }
  .after {
    display: flex;
    gap: 10px;
    align-items: center;
    margin-top: 12px;
  }
</style>
