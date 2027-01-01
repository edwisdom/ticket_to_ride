<!--
  What a bot took the other side's tickets to be: the likeliest with their chances, those really
  held marked, and every other one that was held with the chance it was given. Only for a finished
  game: a guess rules out the tickets the bot holds itself.
-->
<script lang="ts">
  import type { BoardModel } from '../board/layout';
  import { guessRows, type Guessed } from './guess';
  import TicketList from './TicketList.svelte';

  interface Props {
    model: BoardModel;
    guessed: Guessed;
    /** What a sentence calls a seat. */
    who: (seat: number) => string;
    onpoint?: (cities: [string, string] | null) => void;
  }
  let { model, guessed, who, onpoint }: Props = $props();

  const guess = $derived(guessed.guess);
</script>

<section class="guess panel">
  <header>
    <h3>What {who(guessed.by)} thought {who(guessed.of)} held</h3>
    <span class="when">at move {guessed.move}</span>
  </header>
  <div class="body">
    {#if guess.chances}
      <p>
        {#if guess.used}By now it was using this to look ahead.
        {:else}It wasn't using this yet: that starts once a side is down to {guess.from_trains} train pieces.{/if}
      </p>
      <TicketList {model} rows={guessRows(guess.chances, guessed.held)} {onpoint} />
    {:else}
      <p>It made no guess: {guessed.held.length} tickets are too many for it to work out.</p>
    {/if}
  </div>
</section>

<style>
  .when {
    flex: none;
    font-size: 12px;
    color: var(--paper-deep);
  }
  .body {
    padding: 6px 12px 8px;
  }
  p {
    margin: 0 0 4px;
    font-size: 13px;
    color: var(--ink-soft);
  }
</style>
