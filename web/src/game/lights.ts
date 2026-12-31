// Which cities are lit on the map: the two ends of every ticket the viewer holds.
import type { View } from '../api/protocol';
import type { BoardModel } from '../board/layout';
import type { Light } from '../board/palette';

/** Bright while a ticket there is still to be connected; quiet once every one of them is, or never
 * can be. Only ever the viewer's own tickets: at the end of a game the view holds the bot's too. */
export function litCities(view: View, viewer: number | null, model: BoardModel): Map<string, Light> {
  const lit = new Map<string, Light>();
  for (const t of (viewer !== null && view.seats[viewer]?.tickets) || []) {
    const ticket = model.tickets[t.ticket];
    if (!ticket) continue;
    const open = !t.connected && t.remaining !== null;
    for (const city of [ticket.a, ticket.b]) {
      if (open || !lit.has(city)) lit.set(city, open ? 'bright' : 'quiet');
    }
  }
  return lit;
}
