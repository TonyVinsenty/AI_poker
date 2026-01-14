from poker_engine.deck import Deck
from poker_engine.hand_history_pokerstars import HandHistoryMeta, render_pokerstars_like
from poker_engine.holdem import Action, HoldemHand, Player


def test_pokerstars_like_hh_contains_expected_sections():
    players = [
        Player(seat=0, name="ChatGPT", stack=100),
        Player(seat=1, name="Villain", stack=100),
    ]
    hand = HoldemHand(players=players, sb=1, bb=2, ante=0, button_seat=0, deck=Deck.shuffled(seed=1))
    hand.start()

    # SB folds immediately.
    assert hand.action_seat == 0
    hand.apply_action(0, Action("Fold"))

    hh = render_pokerstars_like(hand, HandHistoryMeta(hand_id=1, hero_name="ChatGPT"))
    assert "PokerStars Hand #1:" in hh
    assert "*** HOLE CARDS ***" in hh
    assert "Dealt to ChatGPT [" in hh
    assert "posts small blind" in hh
    assert "posts big blind" in hh
    assert "ChatGPT: folds" in hh
    assert "collected $3 from pot" in hh
    assert "*** SUMMARY ***" in hh

