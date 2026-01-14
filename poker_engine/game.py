from __future__ import annotations

from dataclasses import dataclass, field

from poker_engine.deck import Deck
from poker_engine.holdem import HoldemHand, Player


@dataclass(slots=True)
class HoldemGame:
    """
    Cash-game style wrapper: carries stacks across hands and rotates the button.
    """

    players: list[Player]
    sb: int
    bb: int
    ante: int = 0
    button_seat: int = 0
    hand_id: int = 1

    current_hand: HoldemHand | None = None

    def start_new_hand(self, *, seed: int | None = None) -> HoldemHand:
        self._sync_from_hand()
        deck = Deck.shuffled(seed=seed)
        # Deep-ish copy of Player objects for the hand (stacks carried)
        hand_players = [Player(seat=p.seat, name=p.name, stack=p.stack) for p in self.players]
        if len(hand_players) < 2:
            raise ValueError("Not enough players with chips to start a new hand.")
        hand = HoldemHand(
            players=hand_players,
            sb=self.sb,
            bb=self.bb,
            ante=self.ante,
            button_seat=self.button_seat,
            deck=deck,
        )
        hand.start()
        self.current_hand = hand
        return hand

    def finish_hand_and_advance(self) -> None:
        if not self.current_hand or self.current_hand.street != "hand_end":
            raise ValueError("Hand not finished.")
        self._sync_from_hand()
        self.hand_id += 1
        self._advance_button()
        self.current_hand = None

    # ---------- internal ----------
    def _sync_from_hand(self) -> None:
        if not self.current_hand:
            return
        seat_to_stack = {p.seat: p.stack for p in self.current_hand.players}
        for p in self.players:
            if p.seat in seat_to_stack:
                p.stack = seat_to_stack[p.seat]

    def _advance_button(self) -> None:
        # Advance to next seat (cash-game: players can rebuy, so don't skip by stack).
        seats = sorted(p.seat for p in self.players)
        if not seats:
            return
        if self.button_seat not in seats:
            self.button_seat = seats[0]
            return
        idx = seats.index(self.button_seat)
        self.button_seat = seats[(idx + 1) % len(seats)]

