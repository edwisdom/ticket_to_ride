import { describe, expect, it } from 'vitest';
import mini from '../../../ticket_to_ride/data/layout/mini.json';
import { fromServer } from '../api/boards';
import miniBoard from '../api/fixtures/board-mini.json';
import type { Board, SeatView, TicketProgress, View } from '../api/protocol';
import { litCities } from './lights';

const model = fromServer({ ...(miniBoard as unknown as Board), layout: mini });
/** Of each ticket, its two cities. */
const ends = (...tickets: number[]) => tickets.flatMap((t) => [model.tickets[t]!.a, model.tickets[t]!.b]);
const open = (ticket: number): TicketProgress => ({ ticket, connected: false, remaining: 4 });
const done = (ticket: number): TicketProgress => ({ ticket, connected: true, remaining: 0 });
const lost = (ticket: number): TicketProgress => ({ ticket, connected: false, remaining: null });
/** A view of two seats and the tickets each is seen to hold: null, as the server hides them. */
const view = (...seats: (TicketProgress[] | null)[]) => ({ seats: seats.map((tickets) => ({ tickets }) as SeatView) }) as View;

// Two tickets with no city in common, and one that shares a city with the first.
const [first, apart, shares] = (() => {
  const meet = (a: number, b: number) => ends(a).some((c) => ends(b).includes(c));
  const all = model.tickets.map((_, i) => i);
  return [0, all.find((t) => t && !meet(0, t))!, all.find((t) => t && meet(0, t))!];
})();

describe('litCities', () => {
  it('lights both ends of every ticket held', () => {
    const lit = litCities(view([open(first), open(apart)], null), 0, model);
    expect([...lit.keys()].sort()).toEqual([...new Set(ends(first, apart))].sort());
    expect(new Set(lit.values())).toEqual(new Set(['bright']));
  });

  it('keeps a finished ticket lit, and one cut off, but quietly', () => {
    for (const settled of [done, lost]) {
      const lit = litCities(view([open(first), settled(apart)], null), 0, model);
      expect(ends(first).map((c) => lit.get(c))).toEqual(['bright', 'bright']);
      expect(ends(apart).map((c) => lit.get(c))).toEqual(['quiet', 'quiet']);
    }
  });

  it('stays bright where another ticket is still open, whichever comes first', () => {
    const both = ends(first).find((c) => ends(shares).includes(c))!;
    expect(litCities(view([done(first), open(shares)], null), 0, model).get(both)).toBe('bright');
    expect(litCities(view([open(shares), done(first)], null), 0, model).get(both)).toBe('bright');
  });

  it("never lights the bot's, even when the end lays them open", () => {
    const lit = litCities(view([open(first)], [open(apart)]), 0, model);
    for (const city of ends(apart)) expect(lit.has(city)).toBe(false);
    expect(litCities(view(null, [open(apart)]), 0, model).size).toBe(0);
  });

  it('lights nothing for someone watching', () => {
    expect(litCities(view([open(first)], [open(apart)]), null, model).size).toBe(0);
  });
});
