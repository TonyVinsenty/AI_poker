from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

Rank = Literal["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
Suit = Literal["c", "d", "h", "s"]

RANKS: tuple[Rank, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
SUITS: tuple[Suit, ...] = ("c", "d", "h", "s")


@dataclass(frozen=True, slots=True)
class Card:
    r: Rank
    s: Suit

    def __str__(self) -> str:
        return f"{self.r}{self.s}"


def parse_card(token: str) -> Card:
    token = token.strip()
    if len(token) != 2:
        raise ValueError(f"Invalid card token: {token!r}")
    r = token[0].upper()
    s = token[1].lower()
    if r not in RANKS:
        raise ValueError(f"Invalid rank: {r!r}")
    if s not in SUITS:
        raise ValueError(f"Invalid suit: {s!r}")
    return Card(r=r, s=s)  # type: ignore[arg-type]


def format_cards(cards: Iterable[Card]) -> str:
    return " ".join(str(c) for c in cards)

