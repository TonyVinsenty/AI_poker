from poker_engine.cards import parse_card
from poker_engine.evaluator import best_hand_rank


def _cards(s: str):
    return [parse_card(t) for t in s.split()]


def test_straight_flush_beats_four_kind():
    # Ah Kh Qh Jh Th = royal flush (straight flush A-high)
    cards7 = _cards("Ah Kh Qh Jh Th 2c 2d")
    r = best_hand_rank(cards7)
    assert r.category == 8
    assert r.tiebreak == (14,)


def test_wheel_straight_is_5_high():
    cards7 = _cards("As 2d 3c 4h 5s 9d Kc")
    r = best_hand_rank(cards7)
    assert r.category == 4
    assert r.tiebreak == (5,)


def test_full_house_ranking():
    cards7 = _cards("2h 2d 2s 3c 3d 9h Kd")
    r = best_hand_rank(cards7)
    assert r.category == 6
    assert r.tiebreak == (2, 3)


def test_best_of_seven_picks_correct_5():
    # Board makes a flush for hearts, but player also has full house available -> should pick full house.
    cards7 = _cards("Ah Ad 2h 2d 2s 9h Kh")
    r = best_hand_rank(cards7)
    assert r.category == 6  # full house
    assert r.tiebreak == (2, 14)  # trips 2s full of Aces

