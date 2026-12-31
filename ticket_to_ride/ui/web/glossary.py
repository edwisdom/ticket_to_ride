"""What every name in a bot's explanation means, served at `GET /api/glossary`.

The names are the scorer's own (`crates/ttr-core/src/heuristic/policy.rs` reports them
through its trace sink); a test plays every tier on both maps and fails on any name not
listed here, so the review screen never shows one it cannot explain.
"""

from __future__ import annotations

from ticket_to_ride.ui.web import protocol as p

#: Additive terms of a candidate's total, in points.
TERMS = {
    "route_points": "Points the route scores when claimed.",
    "train_cost": "What the train cars spent are worth elsewhere: every car costs a minimum "
    "number of points, so a claim must pay at least that per car.",
    "plan_value": "Progress toward held tickets: the cars this claim lays on the planned "
    "network, at what a car of the plan is worth.",
    "contest": "How much more the plan would cost if someone else took this segment.",
    "double_lockout": "Taking one track of a double route closes the other to everyone at "
    "two or three players, so a planned double is worth taking early.",
    "longest_chain": "Extends a network that already exists: a tiebreak toward the "
    "longest-route bonus.",
    "gray_cannibalization": "Paying a gray route with a colour a coloured planned route "
    "still needs.",
    "locomotive_thrift": "Spending locomotives where coloured cards would do.",
    "tickets_finished": "Its last turn: held tickets this claim completes, each swinging from "
    "minus its points to plus.",
    "endgame": "Late in the game a plan that can still be finished is urgent, and one that "
    "cannot is worth nothing.",
    "threat": "H4: denies an opponent the route that would join two of their networks.",
    "hoard": "H4: this planned segment is safe to leave for now while a contested one needs "
    "the cards.",
    "train_budget": "H4: the ticket points this off-plan claim costs by leaving fewer trains "
    "to finish the plan; little while trains are plentiful, a lot once they run short.",
    "plan_cards_spent": "H4: cards this off-plan claim spends that the plan would have used, "
    "each worth a car of progress.",
    "network_settlement": "H5: ticket points an offer is expected to settle for, each ticket "
    "it might deal priced by how far its cities are from this seat's network and plan.",
    "longest_race": "H5: what this claim does to the odds of ending with the longest route, "
    "against the longest rival trail: the bonus, plus the rival's loss of it.",
    "expected_card_value": "What a card from the deck is worth on average, over the cards "
    "this seat cannot account for.",
    "card_value": "What this face-up card is worth to the plan.",
    "needed_bonus": "A colour the plan is short of: a known card beats a blind one.",
    "expected_settlement": "Ticket points expected at the end: plus their value if "
    "completed, minus it if not, weighted by the odds the trains left can finish the plan.",
    "dead_tickets": "Tickets kept that can no longer be completed.",
    "added_track": "H2: train cars this keep adds to the plan; it keeps as little as it can.",
    "tickets_kept": "Fewer tickets kept ranks higher.",
    "priority": "H1's rule: a claim, then tickets, then a face-up locomotive, then the "
    "face-up colour it holds most of, then the deck.",
    "cards_held": "H1: cards of this colour already in hand.",
    "route_cars": "H1: train cars the kept tickets' routes need.",
    "policy": "A learned agent: the probability its policy gives this move. It plays the "
    "most probable one, unless it looks ahead.",
    "win_rate": "Look-ahead: the share of playouts won after this move, a draw counting half. "
    "A playout deals the hidden cards and tickets again and lets the network play both sides "
    "to the end. It is for comparing moves. As a chance of winning it is too high, because "
    "tickets dealt at random seldom fit the other side's track.",
}

#: Inputs behind the terms, each in its own unit.
FACTS = {
    "cars": "The route's length, in train cars.",
    "on_plan": "1 if the segment is on the planned network for the held tickets.",
    "detour": "Extra cars the plan would need if this segment were lost.",
    "needed_cards_spent": "Cards spent on this gray route of a colour the plan needs.",
    "locomotives": "Locomotives this payment uses.",
    "pending_detour": "H4: the largest detour among planned segments it cannot pay for yet.",
    "completion_odds_after": "H4: the odds the trains left can finish the plan after this "
    "off-plan claim.",
    "plan_cards_lost": "H4: cards the plan must draw again if this off-plan claim is made.",
    "pool_tickets": "H5: tickets this seat might be dealt: every ticket it does not hold.",
    "tickets_ready": "H5: of those, tickets its network already completes.",
    "offer_size": "H5: tickets an offer would deal.",
    "longest_after": "H5: this seat's longest continuous trail after the claim, in cars.",
    "rival_longest": "H5: the longest continuous trail any rival has, in cars.",
    "unseen_cards": "Cards this seat cannot account for: the deck and opponents' blind draws.",
    "plan_needs": "Cards of this colour the plan still needs beyond those in hand.",
    "plan_cost_after": "Train cars the plan would need after this.",
    "completion_odds": "The odds the trains left can finish the plan: even at the target "
    "share of trains, falling as the plan outgrows them.",
    "mean_ticket_points": "The average value of the tickets still in the deck.",
    "ticket_points": "Points riding on the tickets this keep holds.",
    "added_cars": "Train cars this keep adds to the plan.",
    "logit": "A learned agent: the policy's raw score for this move, before the softmax.",
    "policy": TERMS["policy"],
    "mean_margin": "Look-ahead: the average final score difference over the playouts, in "
    "points (positive: ahead). Too high in the same way as the win rate.",
}

#: Quantities of the whole decision.
CONTEXT = {
    "plan_cost": "Train cars still needed to connect every held ticket.",
    "plan_cars": "H6: train cars the network it plans needs, which can exceed the fewest "
    "because it prefers routes that score.",
    "plan_points": "Points riding on the held tickets still open and reachable.",
    "plan_segments": "Unclaimed segments on the planned network.",
    "unreachable_tickets": "Held tickets no route can complete any more.",
    "plan_car_value": "What a car of progress on the plan is worth, in points: more when "
    "the plan is nearly done.",
    "trains": "Train pieces this seat has left to place (the plastic trains, not cards).",
    "endgame": "1 once trains run low and play turns to finishing what can be finished.",
    "plan_completable": "1 if the trains left can still finish the plan.",
    "progress": "How far through the game it is, by the fastest seat's trains spent.",
    "final_turn": "1 once the final round has started: this is the seat's last turn, so a "
    "claim is worth only the points it scores now.",
    "tickets_done": "H5: every held ticket is done, so its trains are worth only the points "
    "they score and claims are not charged for them.",
    "win_probability": "A learned agent: its value head's estimate of its chance to win from here.",
    "expected_margin": "A learned agent: its margin head's estimate of the final score "
    "difference, in points (positive: ahead).",
    "playouts": "Look-ahead: how many times each move below was played out to the end, all of "
    "them on the same redeals.",
}

#: Rules that rank a candidate.
RULES = {
    "forced": "The only legal move.",
    "uniform": "H0 picks uniformly at random.",
    "claim_most_points": "H1: claim the affordable route worth the most points.",
    "draw_tickets": "H1: draw tickets while it holds few and has trains to spare.",
    "tickets_unwanted": "H1: enough tickets, or too few trains, to draw more.",
    "faceup_locomotive": "H1: take a face-up locomotive.",
    "faceup_most_held": "H1: take the face-up colour it holds most of.",
    "blind_draw": "H1: draw from the deck rather than start a colour it holds none of.",
    "faceup_unheld": "H1: a face-up colour it holds none of.",
    "pass": "No other move.",
    "keep_fewest_shortest": "H1: keep the fewest tickets allowed, the shortest routes.",
    "ticket_gate": "Too few trains left to take on new tickets.",
    "final_turn": "Its last turn: a card or ticket drawn now can never be used.",
    "look_ahead_agrees": "No move won clearly more playouts than the network's own choice, so "
    "it plays that.",
    "look_ahead_overrules": "This move won clearly more playouts than the network's own "
    "choice: at least 5 more in 100, and more than luck explains.",
}


def glossary() -> p.Glossary:
    return p.Glossary(terms=TERMS, facts=FACTS, context=CONTEXT, rules=RULES)
