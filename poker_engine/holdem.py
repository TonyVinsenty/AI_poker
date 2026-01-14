from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

from poker_engine.cards import Card
from poker_engine.deck import Deck
from poker_engine.evaluator import HandRank, best_hand_rank, hand_rank_name
from poker_engine.pots import build_side_pots, odd_chip_order_from_button, split_amount

Street = Literal["preflop", "flop", "turn", "river", "showdown", "hand_end"]
ActionType = Literal["Fold", "Check", "Call", "Bet", "Raise"]


@dataclass(frozen=True, slots=True)
class Action:
    type: ActionType
    amount: int | None = None  # for Bet/Raise: "to" amount; Call amount is optional


@dataclass(slots=True)
class Player:
    seat: int
    name: str
    stack: int

    hole: tuple[Card, Card] | None = None
    folded: bool = False
    all_in: bool = False

    bet_street: int = 0
    contributed: int = 0  # total for the hand

    last_action: str | None = None

    def can_act(self) -> bool:
        return (not self.folded) and (not self.all_in) and self.stack > 0


@dataclass(slots=True)
class HandEvent:
    type: str
    payload: dict[str, object]


@dataclass(slots=True)
class HoldemHand:
    players: list[Player]
    sb: int
    bb: int
    ante: int = 0
    button_seat: int = 0
    deck: Deck = field(default_factory=Deck.shuffled)

    street: Street = "preflop"
    board: list[Card] = field(default_factory=list)

    sb_seat: int | None = None
    bb_seat: int | None = None

    current_bet: int = 0
    last_raise_size: int = 0  # for min-raise logic; measured in chips

    pending: set[int] = field(default_factory=set)  # seats that still need to act in current betting round
    action_seat: int | None = None
    acted_this_round: set[int] = field(default_factory=set)
    raise_locked: bool = False  # short all-in raise occurred; players who already acted can't re-raise

    events: list[HandEvent] = field(default_factory=list)

    def start(self) -> None:
        self._validate()
        self._deal_hole()
        self._post_antes()
        self._post_blinds()
        self._start_betting_round(street="preflop")

    # ---------- Public helpers ----------
    def active_seats(self) -> list[int]:
        return [p.seat for p in self.players if not p.folded]

    def acting_player(self) -> Player:
        if self.action_seat is None:
            raise RuntimeError("No player to act.")
        return self._p(self.action_seat)

    def legal_actions(self, seat: int) -> list[Action]:
        if self.street in ("showdown", "hand_end"):
            return []
        p = self._p(seat)
        if seat not in self.pending or not p.can_act():
            return []

        to_call = max(0, self.current_bet - p.bet_street)
        actions: list[Action] = [Action("Fold")]
        if to_call == 0:
            actions.append(Action("Check"))
            # Bet available if no bet yet in this round
            if self.current_bet == 0 and p.stack > 0:
                min_bet = self.bb  # NLHE min bet is BB (we keep it simple)
                actions.append(Action("Bet", amount=min(min_bet, p.stack)))
        else:
            actions.append(Action("Call", amount=min(to_call, p.stack)))

        # Raise available if player has chips beyond call
        if self.current_bet > 0 and p.stack > to_call and not (self.raise_locked and seat in self.acted_this_round):
            # Custom rule for this project: min raise-to is at least 2x current bet.
            min_raise_to = max(self.current_bet + max(self.last_raise_size, self.bb), self.current_bet * 2)
            # allow all-in even if below min_raise_to
            raise_to = min_raise_to
            if raise_to > p.bet_street + p.stack:
                raise_to = p.bet_street + p.stack
            actions.append(Action("Raise", amount=raise_to))
        return actions

    def apply_action(self, seat: int, action: Action) -> None:
        if self.street in ("showdown", "hand_end"):
            raise ValueError("Hand is already over.")
        if seat != self.action_seat:
            raise ValueError(f"Not this player's turn (expected seat {self.action_seat}).")
        if seat not in self.pending:
            raise ValueError("This seat has no action pending.")

        p = self._p(seat)
        if not p.can_act():
            raise ValueError("Player cannot act.")

        # Validate action by rule (do not restrict to just one sizing).
        to_call = max(0, self.current_bet - p.bet_street)
        all_in_to = p.bet_street + p.stack
        if action.type == "Check" and to_call != 0:
            raise ValueError("Illegal action: Check when facing a bet.")
        if action.type == "Call" and to_call == 0:
            raise ValueError("Illegal action: Call when there's nothing to call.")
        if action.type in ("Bet", "Raise") and action.amount is None:
            raise ValueError(f"Illegal action: {action.type} requires amount.")
        if action.type == "Bet":
            if self.current_bet != 0:
                raise ValueError("Illegal action: Bet not allowed when facing a bet (use Raise).")
            bet_to = int(action.amount)
            min_bet = self.bb
            # Allow all-in bets smaller than min bet if player doesn't have enough chips.
            if bet_to < min_bet and bet_to != all_in_to:
                raise ValueError(f"Illegal bet: must be >= {min_bet} (or all-in).")
            if bet_to > all_in_to:
                raise ValueError("Illegal bet: exceeds stack.")
        if action.type == "Raise":
            if self.current_bet == 0:
                raise ValueError("Illegal action: Raise not allowed when there's no bet (use Bet).")
            raise_to = int(action.amount)
            if raise_to <= self.current_bet:
                raise ValueError("Illegal raise: must be to a higher amount than current bet.")
            if raise_to > all_in_to:
                raise ValueError("Illegal raise: exceeds stack.")
            min_raise_to = max(self.current_bet + max(self.last_raise_size, self.bb), self.current_bet * 2)
            # Allow all-in raises smaller than min-raise (do not reopen betting).
            if raise_to < min_raise_to and raise_to != all_in_to:
                raise ValueError(f"Illegal raise: min raise-to is {min_raise_to}.")

        if action.type == "Fold":
            p.folded = True
            p.last_action = "Fold"
            self.acted_this_round.add(seat)
            self.pending.discard(seat)
            self.events.append(HandEvent("action", {"seat": seat, "type": "Fold"}))
            if self._maybe_award_if_last_player():
                return
            self._advance_action()
            return

        if action.type == "Check":
            p.last_action = "Check"
            self.acted_this_round.add(seat)
            self.pending.discard(seat)
            self.events.append(HandEvent("action", {"seat": seat, "type": "Check"}))
            self._advance_action()
            return

        if action.type == "Call":
            pay = min(to_call, p.stack)
            self._take_chips(p, pay)
            p.last_action = "Call" if pay == to_call else "Call (All-in)"
            self.acted_this_round.add(seat)
            self.pending.discard(seat)
            self.events.append(
                HandEvent(
                    "action",
                    {"seat": seat, "type": "Call", "amount": pay, "to_call": to_call, "all_in": p.all_in},
                )
            )
            self._advance_action()
            return

        if action.type == "Bet":
            if self.current_bet != 0:
                raise ValueError("Bet not allowed when there is a bet to call (should be Raise).")
            assert action.amount is not None
            bet_to = action.amount
            pay = min(bet_to - p.bet_street, p.stack)
            self._take_chips(p, pay)
            self.current_bet = p.bet_street
            self.last_raise_size = self.current_bet  # opening bet size
            p.last_action = "Bet" if not p.all_in else "Bet (All-in)"
            # New betting level: reset per-round raise tracking.
            self.acted_this_round = {seat}
            self.raise_locked = False
            self._set_pending_after_aggression(raiser_seat=seat)
            self.events.append(
                HandEvent(
                    "action",
                    {
                        "seat": seat,
                        "type": "Bet",
                        "amount": pay,
                        "to": self.current_bet,
                        "all_in": p.all_in,
                    },
                )
            )
            self._advance_action()
            return

        if action.type == "Raise":
            assert action.amount is not None
            raise_to = action.amount
            if raise_to <= self.current_bet:
                raise ValueError("Raise must be to a higher amount than current bet.")

            min_raise_to = max(self.current_bet + max(self.last_raise_size, self.bb), self.current_bet * 2)
            is_all_in = (raise_to >= p.bet_street + p.stack)
            pay = min(raise_to - p.bet_street, p.stack)
            self._take_chips(p, pay)
            new_bet = p.bet_street
            prev_bet = self.current_bet
            self.current_bet = new_bet

            # Only update last_raise_size if this raise meets min-raise or the player is not all-in.
            # If it's an all-in raise smaller than min-raise, it does not "reopen" raising
            # for players who already acted in this betting round.
            if new_bet >= min_raise_to or not is_all_in:
                self.last_raise_size = new_bet - prev_bet
                self.raise_locked = False
                self.acted_this_round = {seat}
            else:
                self.raise_locked = True
                self.acted_this_round.add(seat)

            p.last_action = "Raise" if not p.all_in else "Raise (All-in)"
            self._set_pending_after_aggression(raiser_seat=seat)
            self.events.append(
                HandEvent(
                    "action",
                    {
                        "seat": seat,
                        "type": "Raise",
                        "to": self.current_bet,
                        "paid": pay,
                        "prev_bet": prev_bet,
                        "raise_by": self.current_bet - prev_bet,
                        "all_in": p.all_in,
                    },
                )
            )
            self._advance_action()
            return

        raise ValueError(f"Unhandled action: {action}")

    # ---------- Internal ----------
    def _validate(self) -> None:
        if not (2 <= len(self.players) <= 6):
            raise ValueError("HoldemHand supports 2..6 players")
        if self.sb <= 0 or self.bb <= 0 or self.sb >= self.bb:
            raise ValueError("Invalid blinds")
        if self.ante < 0:
            raise ValueError("Invalid ante")
        seats = [p.seat for p in self.players]
        if len(set(seats)) != len(seats):
            raise ValueError("Duplicate seats")

    def _p(self, seat: int) -> Player:
        for p in self.players:
            if p.seat == seat:
                return p
        raise KeyError(f"Seat not found: {seat}")

    def _deal_hole(self) -> None:
        # Deal one card to each, twice (standard).
        seats = self._seats_in_order_for_deal()
        for _ in range(2):
            for seat in seats:
                p = self._p(seat)
                if p.stack <= 0:
                    p.folded = True
                    continue
                c = self.deck.draw(1)[0]
                if p.hole is None:
                    p.hole = (c, c)  # temp
                else:
                    p.hole = (p.hole[0], c)
        # Fix temp tuples
        for p in self.players:
            if p.hole is not None and p.hole[0] == p.hole[1]:
                raise RuntimeError("Hole dealing failed")
        self.events.append(HandEvent("hole_dealt", {"seats": [p.seat for p in self.players]}))

    def _post_antes(self) -> None:
        if self.ante <= 0:
            return
        for p in self.players:
            if p.folded:
                continue
            pay = min(self.ante, p.stack)
            self._take_chips(p, pay)
            self.events.append(HandEvent("post_ante", {"seat": p.seat, "amount": pay}))

    def _post_blinds(self) -> None:
        # Determine SB and BB seats.
        # Heads-up special case: button posts SB.
        active = [p.seat for p in self.players if not p.folded]
        seats = self._seats_in_order_from_button(include_folded=False)
        if len(seats) < 2:
            raise ValueError("Not enough active players for blinds")
        if len(active) == 2 and self.button_seat in active:
            other = next(s for s in active if s != self.button_seat)
            self.sb_seat = self.button_seat
            self.bb_seat = other
        else:
            self.sb_seat = seats[0]
            self.bb_seat = seats[1]

        sbp = self._p(self.sb_seat)
        bbp = self._p(self.bb_seat)
        sb_pay = min(self.sb, sbp.stack)
        bb_pay = min(self.bb, bbp.stack)
        self._take_chips(sbp, sb_pay)
        self._take_chips(bbp, bb_pay)

        self.current_bet = bbp.bet_street
        self.last_raise_size = max(self.bb, self.current_bet)

        self.events.append(HandEvent("post_blind", {"seat": sbp.seat, "type": "SB", "amount": sb_pay}))
        self.events.append(HandEvent("post_blind", {"seat": bbp.seat, "type": "BB", "amount": bb_pay}))

    def _start_betting_round(self, street: Street) -> None:
        self.street = street
        if street == "preflop":
            assert self.bb_seat is not None
            first = self._next_active_seat(self.bb_seat)
        else:
            first = self._next_active_seat(self.button_seat)

        # Everyone who can act needs to act to close the round.
        self.pending = {p.seat for p in self.players if p.can_act() and not p.folded}
        self.acted_this_round.clear()
        self.raise_locked = False
        # Preflop BB also must act (can check) if still can act.
        # If someone is all-in from blinds posting, they are excluded from pending.
        self.action_seat = first
        # Ensure action_seat is actually eligible to act; otherwise advance.
        if self.action_seat not in self.pending or not self._p(self.action_seat).can_act():
            self._advance_action(skip_current=True)
        self.events.append(HandEvent("street_start", {"street": street, "action_seat": self.action_seat}))

    def _advance_action(self, *, skip_current: bool = False) -> None:
        if not self.pending:
            self._end_betting_round()
            return

        start = self.action_seat
        if start is None:
            # find any pending
            self.action_seat = next(iter(self.pending))
            return

        seat = start if not skip_current else self._next_seat(start)
        for _ in range(len(self.players) + 1):
            if seat in self.pending and self._p(seat).can_act():
                self.action_seat = seat
                return
            seat = self._next_seat(seat)

        # No one can act (everyone pending but all-in?) -> end
        self.pending.clear()
        self._end_betting_round()

    def _end_betting_round(self) -> None:
        # If only one player remains (others folded), award immediately.
        if self._maybe_award_if_last_player():
            return

        if self.street == "preflop":
            self._deal_board(3, dealt_street="flop")
            self._reset_for_next_street()
            self._start_betting_round("flop")
            return
        if self.street == "flop":
            self._deal_board(1, dealt_street="turn")
            self._reset_for_next_street()
            self._start_betting_round("turn")
            return
        if self.street == "turn":
            self._deal_board(1, dealt_street="river")
            self._reset_for_next_street()
            self._start_betting_round("river")
            return
        if self.street == "river":
            self._showdown()
            return

        raise RuntimeError(f"Unexpected street end: {self.street}")

    def _reset_for_next_street(self) -> None:
        for p in self.players:
            p.bet_street = 0
            p.last_action = None
        self.current_bet = 0
        self.last_raise_size = 0
        self.acted_this_round.clear()
        self.raise_locked = False
        self.pending.clear()
        self.action_seat = None

    def _deal_board(self, n: int, *, dealt_street: Literal["flop", "turn", "river"]) -> None:
        cards = self.deck.draw(n)
        self.board.extend(cards)
        self.events.append(HandEvent("board_dealt", {"street": dealt_street, "cards": [str(c) for c in cards]}))

    def _maybe_award_if_last_player(self) -> bool:
        alive = [p for p in self.players if not p.folded]
        if len(alive) == 1:
            winner = alive[0]
            total_pot = sum(p.contributed for p in self.players)
            winner.stack += total_pot
            self.events.append(HandEvent("win_by_fold", {"seat": winner.seat, "amount": total_pot}))
            self.street = "hand_end"
            self.pending.clear()
            self.action_seat = None
            return True
        return False

    def _showdown(self) -> None:
        self.street = "showdown"
        eligible = [p for p in self.players if not p.folded]
        contrib = {p.seat: p.contributed for p in self.players}
        side_pots = build_side_pots(contrib, eligible_seats=[p.seat for p in eligible])
        table_order = self._seats_in_order_from_button(include_folded=True)
        odd_order = odd_chip_order_from_button(self.button_seat, table_order)

        ranks: dict[int, HandRank] = {}
        hand_names: dict[int, str] = {}
        for p in eligible:
            assert p.hole is not None
            ranks[p.seat] = best_hand_rank([*p.hole, *self.board])  # type: ignore[list-item]
            hand_names[p.seat] = hand_rank_name(ranks[p.seat])

        payouts: dict[int, int] = {p.seat: 0 for p in self.players}
        for pot in side_pots:
            if not pot.eligible:
                # This should not normally happen at showdown; it indicates an "uncalled" segment
                # (e.g., all-in overage) that should have been returned earlier.
                # To conserve chips deterministically, refund it to a participant seat.
                for s in odd_order:
                    if s in pot.participants:
                        payouts[s] += pot.amount
                        break
                else:
                    # Fallback: refund to any participant.
                    if pot.participants:
                        payouts[pot.participants[0]] += pot.amount
                continue
            best = max(ranks[s] for s in pot.eligible)
            winners = sorted([s for s in pot.eligible if ranks[s] == best])
            split = split_amount(pot.amount, winners=winners, odd_chip_order=odd_order)
            for s, amt in split.items():
                payouts[s] += amt

        for p in self.players:
            if payouts.get(p.seat, 0):
                p.stack += payouts[p.seat]

        self.events.append(
            HandEvent(
                "showdown",
                {
                    "board": [str(c) for c in self.board],
                    "payouts": payouts,
                    "eligible": [p.seat for p in eligible],
                    "hand_names": hand_names,
                },
            )
        )
        self.street = "hand_end"
        self.pending.clear()
        self.action_seat = None

    def _set_pending_after_aggression(self, raiser_seat: int) -> None:
        # Everyone who can act and is not folded must respond unless already matched.
        self.pending = {
            p.seat
            for p in self.players
            if p.can_act() and not p.folded and p.seat != raiser_seat and p.bet_street != self.current_bet
        }

    def _take_chips(self, p: Player, amount: int) -> None:
        if amount < 0:
            raise ValueError("amount must be >= 0")
        if amount > p.stack:
            raise ValueError("player doesn't have enough chips")
        p.stack -= amount
        p.bet_street += amount
        p.contributed += amount
        if p.stack == 0 and not p.folded:
            p.all_in = True

    def _seats_in_order_from_button(self, *, include_folded: bool) -> list[int]:
        seats = sorted(p.seat for p in self.players)
        if self.button_seat not in seats:
            # fallback: numeric order
            seats = sorted(seats)
        else:
            idx = seats.index(self.button_seat)
            seats = seats[idx + 1 :] + seats[: idx + 1]  # left of button first, button last
        if include_folded:
            return seats
        return [s for s in seats if not self._p(s).folded and self._p(s).stack >= 0]

    def _seats_in_order_for_deal(self) -> list[int]:
        """
        Dealing order:
        - 3+ players: start from SB (left of button), end at button.
        - Heads-up: start from SB (button), then BB.
        """

        active = [p.seat for p in self.players if not p.folded]
        if len(active) == 2 and self.button_seat in active:
            other = next(s for s in active if s != self.button_seat)
            return [self.button_seat, other]
        return self._seats_in_order_from_button(include_folded=True)

    def _next_seat(self, seat: int) -> int:
        seats = sorted(p.seat for p in self.players)
        idx = seats.index(seat)
        return seats[(idx + 1) % len(seats)]

    def _next_active_seat(self, seat: int) -> int:
        s = self._next_seat(seat)
        for _ in range(len(self.players) + 1):
            p = self._p(s)
            if not p.folded and p.stack >= 0:
                return s
            s = self._next_seat(s)
        return seat

