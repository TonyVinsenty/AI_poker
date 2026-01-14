from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from poker_engine.cards import Card
from poker_engine.holdem import HoldemHand, HandEvent


@dataclass(frozen=True, slots=True)
class HandHistoryMeta:
    hand_id: int
    table_name: str = "AI Poker"
    max_players: int = 6
    game_type: str = "Hold'em No Limit"
    currency: str = "USD"
    timestamp: datetime | None = None
    hero_name: str = "ChatGPT"


def render_pokerstars_like(hand: HoldemHand, meta: HandHistoryMeta) -> str:
    """
    Generate a PokerStars-like hand history text (EN).

    Goal: compatibility with common trackers (Holdem Manager) by mimicking PokerStars structure.
    This is not a perfect clone; we iterate toward 1:1 as needed.
    """

    ts = meta.timestamp or datetime.now(timezone.utc)
    ts_str = ts.strftime("%Y/%m/%d %H:%M:%S ET")  # trackers often accept ET label

    sb = hand.sb
    bb = hand.bb
    lines: list[str] = []

    # Header
    lines.append(
        f"PokerStars Hand #{meta.hand_id}:  {meta.game_type} (${sb}/${bb} {meta.currency}) - {ts_str}"
    )
    lines.append(f"Table '{meta.table_name}' {meta.max_players}-max Seat #{hand.button_seat + 1} is the button")

    # Seats
    for p in sorted(hand.players, key=lambda x: x.seat):
        lines.append(f"Seat {p.seat + 1}: {p.name} (${p.stack + p.contributed} in chips)")

    # Blinds / Antes from events (in correct order)
    for ev in hand.events:
        if ev.type == "post_ante":
            seat = int(ev.payload["seat"])
            amt = int(ev.payload["amount"])
            lines.append(f"{_name(hand, seat)}: posts the ante ${amt}")
        if ev.type == "post_blind":
            seat = int(ev.payload["seat"])
            blind_type = str(ev.payload["type"])
            amt = int(ev.payload["amount"])
            if blind_type == "SB":
                lines.append(f"{_name(hand, seat)}: posts small blind ${amt}")
            else:
                lines.append(f"{_name(hand, seat)}: posts big blind ${amt}")

    # Hole cards (only hero is "dealt to" line for tracker-compat)
    lines.append("*** HOLE CARDS ***")
    hero = _find_by_name(hand, meta.hero_name)
    if hero and hero.hole:
        lines.append(f"Dealt to {hero.name} [{_fmt_bracket(hero.hole)}]")

    # Streets + actions
    current_street: Literal["preflop", "flop", "turn", "river"] = "preflop"
    board: list[Card] = []

    for ev in hand.events:
        if ev.type == "board_dealt":
            street = str(ev.payload["street"])
            cards = [str(x) for x in ev.payload["cards"]]  # type: ignore[list-item]
            if street == "flop":
                board.extend(_parse_tokens(cards))
                lines.append(f"*** FLOP *** [{_fmt_bracket(tuple(board))}]")
                current_street = "flop"
            elif street == "turn":
                board.extend(_parse_tokens(cards))
                lines.append(f"*** TURN *** [{_fmt_bracket(tuple(board))}] [{cards[0]}]")
                current_street = "turn"
            elif street == "river":
                board.extend(_parse_tokens(cards))
                lines.append(f"*** RIVER *** [{_fmt_bracket(tuple(board))}] [{cards[0]}]")
                current_street = "river"
            continue

        if ev.type != "action":
            continue
        lines.append(_render_action_line(hand, ev))

    # Showdown / Summary
    showdown = next((e for e in hand.events if e.type == "showdown"), None)
    if showdown:
        lines.append("*** SHOW DOWN ***")
        # Reveal hole cards for remaining players (simple + deterministic).
        for p in sorted([p for p in hand.players if not p.folded], key=lambda x: x.seat):
            if p.hole:
                lines.append(f"{p.name}: shows [{_fmt_bracket(p.hole)}]")
        payouts = showdown.payload.get("payouts", {})
        if isinstance(payouts, dict):
            for seat_s, amt_obj in payouts.items():
                try:
                    seat = int(seat_s)
                except Exception:
                    continue
                amt = int(amt_obj)
                if amt > 0:
                    lines.append(f"{_name(hand, seat)} collected ${amt} from pot")

    win_by_fold = next((e for e in hand.events if e.type == "win_by_fold"), None)
    if win_by_fold:
        seat = int(win_by_fold.payload["seat"])
        amt = int(win_by_fold.payload["amount"])
        lines.append(f"{_name(hand, seat)} collected ${amt} from pot")

    lines.append("*** SUMMARY ***")
    total_pot = sum(p.contributed for p in hand.players)
    lines.append(f"Total pot ${total_pot} | Rake $0")
    if hand.board:
        lines.append(f"Board [{_fmt_bracket(tuple(hand.board))}]")
    for p in sorted(hand.players, key=lambda x: x.seat):
        pos = _seat_pos_str(hand, p.seat)
        if p.folded:
            lines.append(f"Seat {p.seat + 1}: {p.name} ({pos}) folded")
        else:
            lines.append(f"Seat {p.seat + 1}: {p.name} ({pos})")

    return "\n".join(lines) + "\n"


def _render_action_line(hand: HoldemHand, ev: HandEvent) -> str:
    seat = int(ev.payload["seat"])
    name = _name(hand, seat)
    t = str(ev.payload["type"])

    if t == "Fold":
        return f"{name}: folds"
    if t == "Check":
        return f"{name}: checks"
    if t == "Call":
        amt = int(ev.payload.get("amount", 0))
        return f"{name}: calls ${amt}"
    if t == "Bet":
        to_amt = int(ev.payload.get("to", 0))
        return f"{name}: bets ${to_amt}"
    if t == "Raise":
        raise_by = int(ev.payload.get("raise_by", 0))
        to_amt = int(ev.payload.get("to", 0))
        return f"{name}: raises ${raise_by} to ${to_amt}"
    return f"{name}: {t}"


def _name(hand: HoldemHand, seat: int) -> str:
    return next(p.name for p in hand.players if p.seat == seat)


def _find_by_name(hand: HoldemHand, name: str):
    for p in hand.players:
        if p.name == name:
            return p
    return None


def _fmt_bracket(cards: tuple[Card, ...]) -> str:
    return " ".join(str(c) for c in cards)


def _parse_tokens(tokens: list[str]) -> list[Card]:
    # tokens are already like "Ah"; but we can't import parse_card here without cycle risk.
    # We'll trust the tokens originated from Card.__str__ and re-wrap minimally.
    from poker_engine.cards import parse_card

    return [parse_card(t) for t in tokens]


def _seat_pos_str(hand: HoldemHand, seat: int) -> str:
    if seat == hand.button_seat:
        return "button"
    if hand.sb_seat is not None and seat == hand.sb_seat:
        return "small blind"
    if hand.bb_seat is not None and seat == hand.bb_seat:
        return "big blind"
    return "seat"

