// What a seat's points are made of. The engine says which tickets are connected and the server
// sends its answer with each ticket; only the adding up happens here.
import type { Score, SeatView } from '../api/protocol';
import type { BoardModel } from '../board/layout';

export interface Points {
  /** For the routes claimed. */
  trains: number;
  /** For the tickets completed. */
  tickets: number;
  /** What the other tickets cost if the game ends without them. */
  unfinished: number;
  /** The longest-route bonus: nothing until the game is over. */
  longest: number;
  total: number;
}

/** A seat's points; null when its tickets are hidden from the viewer, who then knows only its
 * train points. While the game runs the total is its trains and its completed tickets. Its
 * `final` score settles the rest: the unfinished tickets come off and the longest-route bonus
 * goes on, which makes the total the score sheet's. */
export function pointsOf(seat: SeatView, model: BoardModel, final?: Score): Points | null {
  if (!seat.tickets) return null;
  let tickets = 0;
  let unfinished = 0;
  for (const t of seat.tickets) {
    const { points } = model.tickets[t.ticket]!;
    if (t.connected) tickets += points;
    else unfinished += points;
  }
  const trains = seat.score;
  const longest = final?.longest_bonus ?? 0;
  return { trains, tickets, unfinished, longest, total: trains + tickets + (final ? longest - unfinished : 0) };
}
