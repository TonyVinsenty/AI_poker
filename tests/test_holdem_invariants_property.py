import random

from hypothesis import given
from hypothesis import strategies as st

from poker_engine.deck import Deck
from poker_engine.holdem import Action, HoldemHand, Player


def _simulate_random_hand(hand: HoldemHand, *, seed: int) -> None:
    rng = random.Random(seed)
    hand.start()

    steps = 0
    while hand.street != "hand_end":
        steps += 1
        if steps > 500:
            raise AssertionError("Hand did not terminate in 500 actions (possible state machine bug).")
        seat = hand.action_seat
        assert seat is not None
        legal = hand.legal_actions(seat)
        assert legal, f"No legal actions for seat {seat} on street {hand.street}"

        # Prefer non-crazy lines for stability, but keep raises possible.
        checks = [a for a in legal if a.type == "Check"]
        calls = [a for a in legal if a.type == "Call"]
        folds = [a for a in legal if a.type == "Fold"]
        bets = [a for a in legal if a.type == "Bet"]
        raises = [a for a in legal if a.type == "Raise"]

        roll = rng.random()
        if checks and roll < 0.55:
            choice = rng.choice(checks)
        elif calls and roll < 0.75:
            choice = rng.choice(calls)
        elif bets and roll < 0.85:
            choice = rng.choice(bets)
        elif raises and roll < 0.95:
            # sometimes raise beyond min to stress sizing, but never exceed stack
            base = raises[0]
            assert base.amount is not None
            p = hand.acting_player()
            max_to = p.bet_street + p.stack
            to_amt = min(max_to, base.amount + rng.choice([0, hand.bb, 2 * hand.bb]))
            choice = Action("Raise", amount=to_amt)
            if (choice.type, choice.amount) not in {(a.type, a.amount) for a in legal}:
                choice = base
        elif folds:
            choice = rng.choice(folds)
        else:
            choice = rng.choice(legal)

        hand.apply_action(seat, choice)


@given(
    n_players=st.integers(min_value=2, max_value=6),
    stacks=st.lists(st.integers(min_value=50, max_value=5000), min_size=6, max_size=6),
    sb=st.integers(min_value=1, max_value=50),
    ante=st.integers(min_value=0, max_value=20),
    button=st.integers(min_value=0, max_value=5),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_random_legal_actions_terminate_and_conserve_chips(n_players, stacks, sb, ante, button, seed):
    stacks = stacks[:n_players]
    bb = sb * 2
    players = [Player(seat=i, name=f"P{i}", stack=stacks[i]) for i in range(n_players)]
    deck = Deck.shuffled(seed=seed)
    hand = HoldemHand(players=players, sb=sb, bb=bb, ante=ante, button_seat=button % n_players, deck=deck)

    initial_total = sum(p.stack for p in players)
    _simulate_random_hand(hand, seed=seed ^ 0xA5A5A5A5)
    final_total = sum(p.stack for p in players)

    assert hand.street == "hand_end"
    assert hand.action_seat is None
    assert hand.pending == set()
    assert final_total == initial_total

