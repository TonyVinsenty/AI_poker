from poker_engine.deck import Deck
from poker_engine.holdem import HoldemHand, Player


def test_heads_up_button_posts_small_blind():
    # Seats: 0 (button), 1 (other)
    players = [Player(seat=0, name="A", stack=1000), Player(seat=1, name="B", stack=1000)]
    deck = Deck.shuffled(seed=123)
    hand = HoldemHand(players=players, sb=5, bb=10, ante=0, button_seat=0, deck=deck)
    hand.start()
    assert hand.sb_seat == 0
    assert hand.bb_seat == 1
    # preflop action should start from SB/button in HU (seat 0)
    assert hand.action_seat == 0

