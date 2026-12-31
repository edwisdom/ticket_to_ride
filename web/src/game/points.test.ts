import { describe, expect, it } from 'vitest';
import mini from '../../../ticket_to_ride/data/layout/mini.json';
import { fromServer } from '../api/boards';
import miniBoard from '../api/fixtures/board-mini.json';
import type { Board, Score, SeatView } from '../api/protocol';
import { pointsOf } from './points';

const model = fromServer({ ...(miniBoard as unknown as Board), layout: mini });

// mini's tickets 0, 1 and 5, by what they are worth.
const TICKETS = { 8: 0, 7: 1, 12: 5 };
type Worth = keyof typeof TICKETS;

/** A seat with 18 points for its trains, holding all three tickets, some of them completed. */
const seat = (...completed: Worth[]): SeatView => ({
  seat: 0,
  trains: 20,
  score: 18,
  hand_size: 4,
  known: [],
  ticket_count: 3,
  longest_trail: 9,
  hand: [],
  tickets: ([8, 7, 12] as const).map((worth) => {
    const connected = completed.includes(worth);
    return { ticket: TICKETS[worth], connected, remaining: connected ? 0 : 4 };
  }),
});

/** Its line of the score sheet, with 8 and 12 completed and 7 not. */
const sheet: Score = {
  seat: 0,
  routes: 18,
  tickets_made: 2,
  tickets_missed: 1,
  ticket_points: 13,
  longest_bonus: 10,
  longest_trail: 9,
  total: 41,
  rank: 1,
};

describe('pointsOf', () => {
  it('adds a ticket to the total once it is completed, and only then', () => {
    expect(pointsOf(seat(), model)).toEqual({ trains: 18, tickets: 0, unfinished: 27, longest: 0, total: 18 });
    expect(pointsOf(seat(12), model)).toEqual({ trains: 18, tickets: 12, unfinished: 15, longest: 0, total: 30 });
    expect(pointsOf(seat(12, 8), model)).toEqual({ trains: 18, tickets: 20, unfinished: 7, longest: 0, total: 38 });
  });

  it('settles to the total on the score sheet: less the unfinished tickets, plus the longest-route bonus', () => {
    const final = pointsOf(seat(12, 8), model, sheet);
    expect(final).toEqual({ trains: 18, tickets: 20, unfinished: 7, longest: 10, total: sheet.total });
    const missed = { ...sheet, tickets_made: 0, tickets_missed: 3, ticket_points: -27, longest_bonus: 0, total: -9 };
    expect(pointsOf(seat(), model, missed)?.total).toBe(missed.total);
  });

  it('has no total for a seat whose tickets are hidden', () => {
    expect(pointsOf({ ...seat(), hand: null, tickets: null }, model)).toBeNull();
  });
});
