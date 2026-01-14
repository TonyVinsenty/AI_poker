from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Sequence

from poker_engine.cards import Card, RANKS


RANK_TO_VALUE: dict[str, int] = {r: i for i, r in enumerate(RANKS, start=2)}
VALUE_TO_RANK: dict[int, str] = {v: r for r, v in RANK_TO_VALUE.items()}


@dataclass(frozen=True, slots=True)
class HandRank:
    """
    Comparable hand rank.

    category (high to low):
      8: straight flush
      7: four of a kind
      6: full house
      5: flush
      4: straight
      3: three of a kind
      2: two pair
      1: one pair
      0: high card
    """

    category: int
    tiebreak: tuple[int, ...]

    def as_tuple(self) -> tuple[int, tuple[int, ...]]:
        return (self.category, self.tiebreak)

    def __lt__(self, other: "HandRank") -> bool:
        return self.as_tuple() < other.as_tuple()


def hand_rank_name(hr: HandRank) -> str:
    """
    Human readable category name (EN), with a tiny bit of detail (e.g. high card).
    Intended for UI labels ("Winner: X — Flush (A high)").
    """

    def r(v: int) -> str:
        return VALUE_TO_RANK.get(v, str(v))

    cat = hr.category
    tb = hr.tiebreak

    if cat == 8:
        return f"Straight Flush ({r(tb[0])}-high)"
    if cat == 7:
        return f"Four of a Kind ({r(tb[0])}s)"
    if cat == 6:
        return f"Full House ({r(tb[0])}s over {r(tb[1])}s)"
    if cat == 5:
        return f"Flush ({r(tb[0])} high)"
    if cat == 4:
        return f"Straight ({r(tb[0])}-high)"
    if cat == 3:
        return f"Three of a Kind ({r(tb[0])}s)"
    if cat == 2:
        return f"Two Pair ({r(tb[0])}s and {r(tb[1])}s)"
    if cat == 1:
        return f"One Pair ({r(tb[0])}s)"
    return f"High Card ({r(tb[0])})"


def best_hand_rank(cards7: Sequence[Card]) -> HandRank:
    if len(cards7) != 7:
        raise ValueError("best_hand_rank expects exactly 7 cards")
    best: HandRank | None = None
    for combo in itertools.combinations(cards7, 5):
        r = rank_5cards(combo)
        if best is None or best < r:
            best = r
    assert best is not None
    return best


def rank_5cards(cards5: Iterable[Card]) -> HandRank:
    cards = list(cards5)
    if len(cards) != 5:
        raise ValueError("rank_5cards expects exactly 5 cards")
    if len(set(cards)) != 5:
        raise ValueError("Duplicate cards")

    values = sorted((RANK_TO_VALUE[c.r] for c in cards), reverse=True)
    suits = [c.s for c in cards]

    is_flush = len(set(suits)) == 1
    straight_high = _straight_high(values)
    is_straight = straight_high is not None

    # counts: value -> count
    counts: dict[int, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1

    # sorted by (count desc, value desc)
    groups = sorted(((cnt, v) for v, cnt in counts.items()), reverse=True)
    counts_sorted = sorted(counts.values(), reverse=True)

    if is_straight and is_flush:
        return HandRank(8, (straight_high,))  # type: ignore[arg-type]

    if counts_sorted == [4, 1]:
        four_val = next(v for cnt, v in groups if cnt == 4)
        kicker = next(v for cnt, v in groups if cnt == 1)
        return HandRank(7, (four_val, kicker))

    if counts_sorted == [3, 2]:
        trips = next(v for cnt, v in groups if cnt == 3)
        pair = next(v for cnt, v in groups if cnt == 2)
        return HandRank(6, (trips, pair))

    if is_flush:
        return HandRank(5, tuple(values))

    if is_straight:
        return HandRank(4, (straight_high,))  # type: ignore[arg-type]

    if counts_sorted == [3, 1, 1]:
        trips = next(v for cnt, v in groups if cnt == 3)
        kickers = sorted((v for cnt, v in groups if cnt == 1), reverse=True)
        return HandRank(3, (trips, *kickers))

    if counts_sorted == [2, 2, 1]:
        pairs = sorted((v for cnt, v in groups if cnt == 2), reverse=True)
        kicker = next(v for cnt, v in groups if cnt == 1)
        return HandRank(2, (pairs[0], pairs[1], kicker))

    if counts_sorted == [2, 1, 1, 1]:
        pair = next(v for cnt, v in groups if cnt == 2)
        kickers = sorted((v for cnt, v in groups if cnt == 1), reverse=True)
        return HandRank(1, (pair, *kickers))

    return HandRank(0, tuple(values))


def _straight_high(values_desc: Sequence[int]) -> int | None:
    """
    Return the high card of a straight, or None if not a straight.
    Handles wheel A-2-3-4-5 as 5-high.
    """

    uniq = sorted(set(values_desc), reverse=True)
    if len(uniq) != 5:
        return None
    # normal case
    if uniq[0] - uniq[4] == 4:
        return uniq[0]
    # wheel: A,5,4,3,2 => treat as 5-high
    if uniq == [14, 5, 4, 3, 2]:
        return 5
    return None

