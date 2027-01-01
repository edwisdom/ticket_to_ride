// A bot's guess at the other side's tickets, in the review of a finished game: which one to show,
// and which tickets of it.
import type { ReviewPly, TicketGuess } from '../api/protocol';
import type { TicketRow } from './tickets';

/** A guess, when it was made and how things really stood. */
export interface Guessed {
  guess: TicketGuess;
  /** The bot's move that it was made at, the first being 1. */
  move: number;
  /** The seat that guessed, and the seat whose tickets it guessed at. */
  by: number;
  of: number;
  /** The tickets that seat held at the time: it may have drawn more since. */
  held: number[];
}

/** The last guess made in the first `at` moves, so that it stays between a bot's moves. None
 * before the other side has tickets to guess at. */
export function lastGuess(plies: ReviewPly[], at: number): Guessed | null {
  for (let move = at; move > 0; move--) {
    const { guess, entry, view } = plies[move - 1]!;
    if (!guess) continue;
    const other = view.seats.find((s) => s.seat !== entry.seat);
    if (!other?.tickets?.length) return null;
    return { guess, move, by: entry.seat, of: other.seat, held: other.tickets.map((t) => t.ticket) };
  }
  return null;
}

/** How many tickets are listed, unless nearly all of them would be held ones. */
const LISTED = 6;
const OTHERS = 3;

/** The likeliest tickets and every one really held, however unlikely, by the chance each was
 * given. Chances that read the same stay in the tickets' own order, so that a guess which hardly
 * changes looks it. */
export function guessRows(chances: number[], held: number[]): TicketRow[] {
  const whole = (ticket: number) => Math.round(100 * chances[ticket]!);
  const ranked = chances.map((_, ticket) => ticket).sort((a, b) => whole(b) - whole(a) || a - b);
  const others = ranked.filter((t) => !held.includes(t)).slice(0, Math.max(LISTED - held.length, OTHERS));
  return ranked
    .filter((t) => held.includes(t) || others.includes(t))
    .map((ticket) => {
      const chance = `${whole(ticket) || '<1'}%`;
      return held.includes(ticket) ? { ticket, note: `${chance} ✓ held`, tone: 'good' } : { ticket, note: chance };
    });
}
