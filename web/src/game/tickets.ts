// What a list of tickets says beside each: pure, so that it is tested and the list only draws.
import type { TicketProgress } from '../api/protocol';

/** A ticket in a list, with a few words about it. */
export interface TicketRow {
  ticket: number;
  note: string;
  tone?: 'good' | 'bad';
}

/** How a seat stands with each of its tickets. Once the game is over, what is not connected has
 * failed. */
export function progress(tickets: TicketProgress[], over = false): TicketRow[] {
  return tickets.map(({ ticket, connected, remaining }) => {
    if (connected) return { ticket, note: '✓ done', tone: 'good' };
    if (over) return { ticket, note: '✗ failed', tone: 'bad' };
    if (remaining === null) return { ticket, note: '✗ cut off', tone: 'bad' };
    return { ticket, note: `${remaining} to go` };
  });
}
