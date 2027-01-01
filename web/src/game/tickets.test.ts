import { describe, expect, it } from 'vitest';
import { progress } from './tickets';

describe('progress', () => {
  const [done, open, lost] = [
    { ticket: 4, connected: true, remaining: 0 },
    { ticket: 2, connected: false, remaining: 5 },
    { ticket: 7, connected: false, remaining: null },
  ];

  it('says how a seat stands with each ticket', () => {
    expect(progress([done, open, lost])).toEqual([
      { ticket: 4, note: '✓ done', tone: 'good' },
      { ticket: 2, note: '5 to go' },
      { ticket: 7, note: '✗ cut off', tone: 'bad' },
    ]);
  });

  it('calls what is not connected failed once the game is over', () => {
    expect(progress([done, open, lost], true).map((r) => r.note)).toEqual(['✓ done', '✗ failed', '✗ failed']);
  });
});
