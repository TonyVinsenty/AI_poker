from poker_engine.deck import Deck
from poker_engine.holdem import Action, HoldemHand, Player


def _mk_players(stacks: dict[int, int], names: dict[int, str] | None = None) -> list[Player]:
    names = names or {}
    return [Player(seat=s, name=names.get(s, f"P{s}"), stack=stacks[s]) for s in sorted(stacks.keys())]


def _run_to_hand_end_with_checks(hand: HoldemHand) -> None:
    """
    Advance streets by checking whenever possible for the acting player.
    """

    guard = 0
    while hand.street != "hand_end":
        guard += 1
        assert guard < 300, "hand didn't terminate"
        seat = hand.action_seat
        assert seat is not None
        legal = hand.legal_actions(seat)
        assert legal
        # prefer check; else call; else fold
        a = next((x for x in legal if x.type == "Check"), None)
        if a is None:
            a = next((x for x in legal if x.type == "Call"), None)
        if a is None:
            a = next((x for x in legal if x.type == "Fold"), None)
        assert a is not None
        hand.apply_action(seat, a)


def test_side_pots_all_in_and_play_continues():
    """
    Scenario:
    - 3 players, button=0, SB=1, BB=2
    - Seat0 all-in to 50, Seat1 calls to 50, Seat2 raises to 150, Seat1 calls all-in to 100
    - Postflop: only Seat2 can act, checks down

    Expected side pots (by contribution):
      Seat0: 50
      Seat1: 100
      Seat2: 150
    Pots: 150 (0/1/2), 100 (1/2), 50 (2 only)

    Cards chosen so Seat0 > Seat1 > Seat2, but Seat2 still wins the last side-pot (only eligible).
    """

    players = _mk_players({0: 50, 1: 100, 2: 200}, names={0: "A", 1: "B", 2: "C"})
    # Deal order for 3 players (button=0): seats [1,2,0] twice, then flop/turn/river
    deck = Deck.from_tokens(["Kc", "Qc", "Ac", "Kd", "Qd", "Ad", "2c", "7d", "9h", "3s", "5c"])
    hand = HoldemHand(players=players, sb=1, bb=2, ante=0, button_seat=0, deck=deck)
    hand.start()

    # Preflop action order starts at seat0
    assert hand.street == "preflop"
    assert hand.action_seat == 0
    hand.apply_action(0, Action("Raise", amount=50))  # all-in
    assert hand.action_seat == 1
    hand.apply_action(1, Action("Call", amount=49))  # call to 50 (SB posted 1)
    assert hand.action_seat == 2
    hand.apply_action(2, Action("Raise", amount=150))  # raise to 150
    assert hand.action_seat == 1
    hand.apply_action(1, Action("Call", amount=50))  # all-in call, ends at 100 total

    # Check down remaining streets (only seat2 can act)
    _run_to_hand_end_with_checks(hand)
    assert hand.street == "hand_end"

    # Final stacks should reflect: seat0 wins main (150), seat1 wins side1 (100), seat2 wins side2 (50).
    stacks = {p.seat: p.stack for p in hand.players}
    assert stacks == {0: 150, 1: 100, 2: 100}

    showdown = next(e for e in hand.events if e.type == "showdown")
    payouts = showdown.payload["payouts"]
    assert int(payouts[0]) == 150
    assert int(payouts[1]) == 100
    assert int(payouts[2]) == 50


def test_split_pot_with_odd_chip_goes_left_of_button_among_winners():
    """
    Tie on board straight, odd pot size => remainder chip goes to earliest position by our rule:
    "left of button" order (typical poker convention), among winners.

    Setup:
      - 3 players, button=0, SB=1, BB=2
      - Seat1 folds preflop, Seat0 calls, Seat2 checks
      => pot = SB(1 dead) + BB(2) + call(2) = 5 (odd)
      - Board is a straight for everyone; Seat0 and Seat2 tie and split 5 => 2+3
      - Left of button among winners is seat2, so seat2 should get 3.
    """

    players = _mk_players({0: 100, 1: 100, 2: 100}, names={0: "A", 1: "B", 2: "C"})
    # seat1 hole, seat2 hole, seat0 hole, then board straight: 2-3-4-5-6
    deck = Deck.from_tokens(["Ah", "Kh", "Qh", "Ad", "Kd", "Qd", "2c", "3d", "4h", "5s", "6c"])
    hand = HoldemHand(players=players, sb=1, bb=2, ante=0, button_seat=0, deck=deck)
    hand.start()

    # Preflop: seat0 acts first
    assert hand.action_seat == 0
    hand.apply_action(0, Action("Call", amount=2))  # call BB
    assert hand.action_seat == 1
    hand.apply_action(1, Action("Fold"))
    assert hand.action_seat == 2
    hand.apply_action(2, Action("Check"))

    # Check down streets
    _run_to_hand_end_with_checks(hand)
    showdown = next(e for e in hand.events if e.type == "showdown")
    payouts = showdown.payload["payouts"]
    assert int(payouts[0]) == 2
    assert int(payouts[2]) == 3


def test_min_raise_is_at_least_previous_raise_size():
    """
    Project rule: minimum raise-to is at least 2x current bet (and also >= previous raise size).

    Example:
      blinds 1/2
      open raise to 6 (raise by 4)
      next minimum raise-to is 12 (2x current bet)
    """

    players = _mk_players({0: 200, 1: 200, 2: 200}, names={0: "A", 1: "B", 2: "C"})
    deck = Deck.shuffled(seed=42)
    hand = HoldemHand(players=players, sb=1, bb=2, ante=0, button_seat=0, deck=deck)
    hand.start()

    # seat0 opens to 6
    assert hand.action_seat == 0
    hand.apply_action(0, Action("Raise", amount=6))

    # seat1 tries illegal min-raise to 9 (raise-by 3), should be rejected; legal min is 10.
    assert hand.action_seat == 1
    legal = hand.legal_actions(1)
    assert any(a.type == "Raise" and a.amount == 12 for a in legal)

    try:
        hand.apply_action(1, Action("Raise", amount=9))
        assert False, "expected illegal raise"
    except ValueError:
        pass


def test_short_all_in_raise_does_not_reopen_for_players_who_acted():
    """
    Rule: an all-in raise smaller than the minimum raise does NOT reopen raising
    for players who have already acted in this betting round, but players who
    haven't acted yet may still raise.

    Setup (3-handed, button=0):
      SB=seat1, BB=seat2, action starts seat0

      - seat0 raises to 6 (raise-by 4)
      - seat1 (SB) is all-in and raises to 8 (raise-by 2 < min), should NOT reopen for seat0
      - seat2 hasn't acted yet and MAY raise (min raise-to should be 16 under 2x rule)
      - seat2 calls; seat0 can only call/fold (no raise)
    """

    players = _mk_players({0: 200, 1: 8, 2: 200}, names={0: "A", 1: "B", 2: "C"})
    deck = Deck.shuffled(seed=7)
    hand = HoldemHand(players=players, sb=1, bb=2, ante=0, button_seat=0, deck=deck)
    hand.start()

    assert hand.action_seat == 0
    hand.apply_action(0, Action("Raise", amount=6))
    assert hand.action_seat == 1
    # SB posted 1, stack left 7 => all-in to 8 is allowed and is a short raise (< min raise-to 10)
    hand.apply_action(1, Action("Raise", amount=8))

    # Seat2 has not acted yet; should be able to raise to at least 16.
    assert hand.action_seat == 2
    legal2 = hand.legal_actions(2)
    assert any(a.type == "Raise" and a.amount == 16 for a in legal2), legal2

    # Seat2 calls to 8
    hand.apply_action(2, Action("Call", amount=6))

    # Seat0 acted already; raising should NOT be available now.
    assert hand.action_seat == 0
    legal0 = hand.legal_actions(0)
    assert not any(a.type == "Raise" for a in legal0), legal0


def test_all_in_runout_deals_board_to_river_without_actions():
    """
    If all remaining players are all-in, the engine should automatically run out
    flop/turn/river and finish at hand_end (no betting actions possible).
    """

    players = _mk_players({0: 50, 1: 50}, names={0: "A", 1: "B"})
    # Heads-up deal order is [button, other] twice.
    # Board tokens provided for 5 cards.
    deck = Deck.from_tokens(["Ah", "Kh", "Ad", "Kd", "2c", "3d", "4h", "5s", "6c"])
    hand = HoldemHand(players=players, sb=1, bb=2, ante=0, button_seat=0, deck=deck)
    hand.start()

    # HU: button (seat0) acts first preflop.
    assert hand.action_seat == 0
    hand.apply_action(0, Action("Raise", amount=50))  # all-in
    assert hand.action_seat == 1
    hand.apply_action(1, Action("Call", amount=49))  # all-in call (SB posted 1 in HU)

    # Should have run out board and finished.
    assert hand.street == "hand_end"
    assert len(hand.board) == 5
    assert any(e.type == "showdown" for e in hand.events)


def test_main_pot_winner_differs_from_side_pot_winner():
    """
    Scenario:
      A all-in short stack wins the main pot with a full house.
      Side pot is contested by B/C, and C wins it.
    """

    players = _mk_players({0: 50, 1: 200, 2: 200}, names={0: "A", 1: "B", 2: "C"})
    # Deal order 3-handed (button=0): seats [1,2,0] twice
    # B: Qs Qd, C: As Ad, A: 2d 2h
    # Board: 2c Kc Kd 3d 9h => A full house 2s full of Ks, C beats B in side pot with AA.
    deck = Deck.from_tokens(["Qs", "As", "2d", "Qd", "Ad", "2h", "2c", "Kc", "Kd", "3d", "9h"])
    hand = HoldemHand(players=players, sb=1, bb=2, ante=0, button_seat=0, deck=deck)
    hand.start()

    # seat0 acts first: all-in 50
    assert hand.action_seat == 0
    hand.apply_action(0, Action("Raise", amount=50))
    assert hand.action_seat == 1
    hand.apply_action(1, Action("Call", amount=49))  # call to 50
    assert hand.action_seat == 2
    hand.apply_action(2, Action("Raise", amount=150))  # raise to 150
    assert hand.action_seat == 1
    hand.apply_action(1, Action("Call", amount=100))  # call to 150

    # Runout happens automatically (A all-in, B/C can still act? both have chips, so check down)
    _run_to_hand_end_with_checks(hand)
    assert hand.street == "hand_end"

    stacks = {p.seat: p.stack for p in hand.players}
    assert stacks == {0: 150, 1: 50, 2: 250}
