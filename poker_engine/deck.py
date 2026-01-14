from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Sequence

from poker_engine.cards import Card, RANKS, SUITS, parse_card


def full_deck() -> list[Card]:
    return [Card(r=r, s=s) for s in SUITS for r in RANKS]


@dataclass(slots=True)
class Deck:
    """
    Deterministic-by-seed deck. Can also be created from a fixed sequence of card tokens.
    """

    cards: list[Card]

    @classmethod
    def shuffled(cls, *, seed: int | None = None) -> "Deck":
        cards = full_deck()
        rng = random.Random(seed)
        rng.shuffle(cards)
        return cls(cards=cards)

    @classmethod
    def from_tokens(cls, tokens: Sequence[str]) -> "Deck":
        cards = [parse_card(t) for t in tokens]
        if len(set(cards)) != len(cards):
            raise ValueError("Deck has duplicate cards.")
        return cls(cards=list(cards))

    def draw(self, n: int = 1) -> list[Card]:
        if n < 0:
            raise ValueError("n must be >= 0")
        if n > len(self.cards):
            raise ValueError("Not enough cards in deck.")
        out = self.cards[:n]
        del self.cards[:n]
        return out

    def peek(self, n: int) -> list[Card]:
        return list(self.cards[:n])

    def extend_bottom(self, cards: Iterable[Card]) -> None:
        self.cards.extend(cards)

