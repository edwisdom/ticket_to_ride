import { describe, expect, it } from 'vitest';
import type { ReviewPly, TicketGuess } from '../api/protocol';
import { guessRows, lastGuess } from './guess';

const YOU = 0;
const BOT = 1;
const guess = (...chances: number[]): TicketGuess => ({ chances, used: false, from_trains: 30 });
const none: TicketGuess = { chances: null, used: false, from_trains: 30 };

/** A move after which you hold `tickets`: the bot's if it comes with a guess, else yours. */
const move = (tickets: number[], made: TicketGuess | null = null) =>
  ({
    entry: { seat: made ? BOT : YOU },
    view: {
      seats: [YOU, BOT].map((seat) => ({ seat, tickets: (seat === YOU ? tickets : [9]).map((ticket) => ({ ticket })) })),
    },
    guess: made,
  }) as ReviewPly;

describe('lastGuess', () => {
  it("follows the bot's moves and stays between them", () => {
    const [first, second] = [guess(0.5), guess(0.7)];
    const plies = [move([0]), move([0], first), move([0]), move([0]), move([0], second)];
    expect([0, 1].map((at) => lastGuess(plies, at))).toEqual([null, null]);
    expect([2, 3, 4, 5].map((at) => lastGuess(plies, at)?.move)).toEqual([2, 2, 2, 5]);
    expect(lastGuess(plies, 4)).toEqual({ guess: first, move: 2, by: BOT, of: YOU, held: [0] });
    expect(lastGuess(plies, 5)?.guess).toBe(second);
  });

  it('is held against the tickets of its own time, not those drawn since', () => {
    const plies = [move([3, 5]), move([3, 5], guess(0.5)), move([3, 5, 8])];
    expect(lastGuess(plies, 3)?.held).toEqual([3, 5]);
  });

  it('is none for a bot that does not guess, or before there are tickets to guess at', () => {
    expect(lastGuess([move([0]), move([0])], 2)).toBeNull();
    expect(lastGuess([move([], none), move([0])], 2)).toBeNull();
  });

  it('does not fall back on an old guess when the bot had none', () => {
    const plies = [move([0]), move([0], guess(0.5)), move([0, 1, 2, 3, 4, 5, 6]), move([0, 1, 2, 3, 4, 5, 6], none)];
    expect(lastGuess(plies, 4)?.guess.chances).toBeNull();
  });
});

describe('guessRows', () => {
  const notes = (chances: number[], held: number[]) => guessRows(chances, held).map((r) => [r.ticket, r.note]);

  it('lists six by their chances and marks those held', () => {
    expect(notes([0.1, 0.62, 0.05, 0.3, 0.2, 0.15, 0.25, 0.02], [1, 5])).toEqual([
      [1, '62% ✓ held'],
      [3, '30%'],
      [6, '25%'],
      [4, '20%'],
      [5, '15% ✓ held'],
      [0, '10%'],
    ]);
    expect(guessRows([0.6, 0.4], [1]).map((r) => r.tone)).toEqual([undefined, 'good']);
  });

  it('has every ticket held, however unlikely the bot thought it', () => {
    const rows = notes([0.5, 0.4, 0.3, 0.2, 0.1, 0.09, 0.08, 0.004], [7, 0]);
    expect(rows.map(([ticket]) => ticket)).toEqual([0, 1, 2, 3, 4, 7]);
    expect(rows.at(-1)).toEqual([7, '<1% ✓ held']);
    // And still some of the others when many are held.
    expect(notes([0.1, 0.1, 0.1, 0.1, 0.1, 0.5, 0.4, 0.3, 0.2], [0, 1, 2, 3, 4]).map(([ticket]) => ticket)).toEqual([
      5, 6, 7, 0, 1, 2, 3, 4,
    ]);
  });

  it('keeps chances that read the same in one order, whatever their decimals', () => {
    const before = notes([0.081, 0.082, 0.083], [2]);
    expect(before.map(([ticket]) => ticket)).toEqual([0, 1, 2]);
    expect(notes([0.083, 0.081, 0.082], [2])).toEqual(before);
  });
});
