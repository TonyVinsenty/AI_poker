from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class SidePot:
    """
    A pot segment with a fixed amount and a set of eligible seat indices.
    """

    amount: int
    eligible: tuple[int, ...]
    participants: tuple[int, ...]


def build_side_pots(contrib_by_seat: dict[int, int], eligible_seats: Iterable[int]) -> list[SidePot]:
    """
    Build side pots based on total contributions.

    - contrib_by_seat: total contributed chips per seat (including blinds/antes).
    - eligible_seats: seats that can win money (i.e. not folded).

    Returns pots from main to last side pot.
    """

    eligible_set = set(eligible_seats)
    # Consider all seats that put money in (even if folded) when building pot sizes,
    # because their chips are still in the pot.
    levels = sorted({amt for amt in contrib_by_seat.values() if amt > 0})
    if not levels:
        return []

    pots: list[SidePot] = []
    prev = 0
    for level in levels:
        delta = level - prev
        if delta <= 0:
            continue
        participating = [s for s, a in contrib_by_seat.items() if a >= level]
        pot_amount = delta * len(participating)
        elig = tuple(sorted(s for s in participating if s in eligible_set))
        pots.append(SidePot(amount=pot_amount, eligible=elig, participants=tuple(sorted(participating))))
        prev = level
    return pots


def split_amount(amount: int, winners: list[int], odd_chip_order: list[int]) -> dict[int, int]:
    """
    Split amount equally among winners, distributing remainder chips by odd_chip_order.
    """

    if amount < 0:
        raise ValueError("amount must be >= 0")
    if not winners:
        raise ValueError("winners must not be empty")

    base = amount // len(winners)
    rem = amount - base * len(winners)
    out = {w: base for w in winners}
    if rem:
        # Give remainder chips to winners following odd_chip_order priority.
        winners_set = set(winners)
        for seat in odd_chip_order:
            if rem <= 0:
                break
            if seat in winners_set:
                out[seat] += 1
                rem -= 1
        # If odd_chip_order didn't include winners (shouldn't happen), give sequentially.
        if rem:
            for w in winners:
                if rem <= 0:
                    break
                out[w] += 1
                rem -= 1
    return out


def odd_chip_order_from_button(button_seat: int, seats_in_table_order: list[int]) -> list[int]:
    """
    Poker convention: odd chips are typically awarded starting from the seat left of the button.
    We approximate this with a deterministic rotation.
    """

    if button_seat not in seats_in_table_order:
        return list(seats_in_table_order)
    idx = seats_in_table_order.index(button_seat)
    rotated = seats_in_table_order[idx + 1 :] + seats_in_table_order[: idx + 1]
    return rotated

