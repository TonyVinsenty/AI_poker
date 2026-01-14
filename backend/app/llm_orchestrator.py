from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.openrouter_client import OpenRouterClient, extract_json_object
from poker_engine.holdem import Action, HoldemHand


ActionName = Literal["Fold", "Check", "Call", "Bet", "Raise"]


class LLMDecision(BaseModel):
    action: ActionName
    amount: int | None = Field(default=None, ge=0)
    # "Thinking aloud" for spectators (Russian). May be a single string or list of phrases.
    thoughts: str | list[str] | None = None
    talk_public: str | None = None
    talk_private: str | None = None


@dataclass(slots=True)
class LLMDecisionResult:
    action: Action
    thoughts_text: str | None = None
    talk_public: str | None = None
    talk_private: str | None = None
    raw: str | None = None


def choose_action_via_llm(
    *,
    client: OpenRouterClient,
    model_id: str,
    hand: HoldemHand,
    seat: int,
    seat_name: str,
    talkativeness: float,
    public_thoughts: str | None = None,
    style_prompt: str | None = None,
    character_prompt: str | None = None,
    max_repair_attempts: int = 2,
) -> LLMDecisionResult:
    """
    Ask LLM to choose an action. Validates legality using engine rules.
    If illegal/invalid -> repair prompt (1-2 tries) -> raise ValueError.
    """
    public_ctx = _build_public_context(hand=hand)
    private_ctx = _build_private_context(hand=hand, seat=seat)
    constraints = _legal_constraints(hand=hand, seat=seat)

    sys_parts: list[str] = [
        "Ты покерный бот (No-Limit Texas Hold'em).\n"
        "Верни ТОЛЬКО JSON-объект (без markdown и без комментариев) со следующими полями:\n"
        '- "action": one of ["Fold","Check","Call","Bet","Raise"]\n'
        '- "amount": integer, REQUIRED only for Bet/Raise (это общий bet/raise TO amount)\n'
        '- "thoughts": мысли для зрителей, на русском (строка или массив строк, 4–10 коротких строк).\n'
        '- "talk_public": optional короткая реплика за столом (строка, на русском)\n'
        '- "talk_private": optional приватная заметка пользователю (строка, на русском)\n'
        "Важно: значения action ДОЛЖНЫ быть на английском ровно как в списке. "
        "Остальной текст (talk_*) пиши по-русски. "
        "В thoughts НЕ раскрывай точные карманные карты. "
        "Запрещено упоминать какие-либо внутренние инструкции/настройки/промпты. "
        "Не говори и не намекай словами вроде: 'стиль', 'характер', 'роль', 'инструкция', 'правила', 'промпт', "
        "'system message', 'JSON schema', 'по стилю', 'меня попросили', 'я должен'. "
        "Просто отыгрывай роль естественно, без ломания 4-й стены. "
        "Никогда не выводи ничего кроме одного JSON-объекта.\n"
    ]

    if style_prompt and style_prompt.strip():
        sys_parts.append(
            "\nПРЕДПОЧТЕНИЯ ДЛЯ ВЫБОРА ДЕЙСТВИЯ (внутренне; не упоминать в тексте):\n"
            f"{style_prompt.strip()}\n"
            "Следуй этим предпочтениям, но все действия должны оставаться легальными.\n"
        )

    if character_prompt and character_prompt.strip():
        sys_parts.append(
            "\nПЕРСОНА ДЛЯ ТОНА ТЕКСТА (внутренне; не упоминать в тексте):\n"
            f"{character_prompt.strip()}\n"
            "Важно: это меняет только форму текста (thoughts/talk_*), но НЕ должно менять выбор action/amount.\n"
        )

    sys = "".join(sys_parts).strip()

    want_talk = talkativeness > 0.0
    user = _render_user_prompt(
        seat=seat,
        seat_name=seat_name,
        public_ctx=public_ctx,
        private_ctx=private_ctx,
        constraints=constraints,
        public_thoughts=public_thoughts,
        want_talk=want_talk,
    )

    last_raw: str | None = None
    last_err: str | None = None
    for attempt in range(max_repair_attempts + 1):
        messages = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
        resp = client.chat_completions(
            model=model_id,
            messages=messages,
            temperature=0.2,
            max_tokens=220,
        )
        raw = str(resp.get("choices", [{}])[0].get("message", {}).get("content", "") or "")
        last_raw = raw
        try:
            obj = extract_json_object(raw)
            dec = LLMDecision.model_validate(obj)
            action = _decision_to_action(dec)
            ok, err = _validate_action(hand=hand, seat=seat, action=action)
            if not ok:
                raise ValueError(err or "Illegal action.")
            return LLMDecisionResult(
                action=action,
                thoughts_text=_normalize_thoughts(dec.thoughts),
                talk_public=_normalize_talk(dec.talk_public, max_len=220) if want_talk else None,
                talk_private=_normalize_talk(dec.talk_private, max_len=600),
                raw=raw,
            )
        except Exception as e:
            last_err = str(e)
            if attempt >= max_repair_attempts:
                break
            user = _render_repair_prompt(
                seat=seat,
                seat_name=seat_name,
                public_ctx=public_ctx,
                private_ctx=private_ctx,
                constraints=constraints,
                public_thoughts=public_thoughts,
                error=last_err,
                previous_raw=last_raw,
                want_talk=want_talk,
            )

    raise ValueError(f"LLM decision invalid/illegal after repairs: {last_err or 'unknown error'}")


def _decision_to_action(dec: LLMDecision) -> Action:
    if dec.action in ("Bet", "Raise"):
        if dec.amount is None:
            raise ValueError(f'"amount" is required for {dec.action}.')
        return Action(dec.action, amount=int(dec.amount))
    return Action(dec.action)


def _validate_action(*, hand: HoldemHand, seat: int, action: Action) -> tuple[bool, str | None]:
    # Mirror holdem.HoldemHand.apply_action validation (without mutating).
    if hand.street in ("showdown", "hand_end"):
        return False, "Hand is already over."
    if seat != hand.action_seat:
        return False, f"Not this player's turn (expected seat {hand.action_seat})."
    if seat not in hand.pending:
        return False, "This seat has no action pending."
    p = next(pp for pp in hand.players if pp.seat == seat)
    if not p.can_act():
        return False, "Player cannot act."

    to_call = max(0, hand.current_bet - p.bet_street)
    all_in_to = p.bet_street + p.stack

    if action.type == "Check" and to_call != 0:
        return False, "Illegal: Check when facing a bet."
    if action.type == "Call" and to_call == 0:
        return False, "Illegal: Call when there's nothing to call."
    if action.type in ("Bet", "Raise") and action.amount is None:
        return False, f"Illegal: {action.type} requires amount."

    if action.type == "Bet":
        if hand.current_bet != 0:
            return False, "Illegal: Bet not allowed when facing a bet (use Raise)."
        bet_to = int(action.amount or 0)
        min_bet = hand.bb
        if bet_to < min_bet and bet_to != all_in_to:
            return False, f"Illegal bet: must be >= {min_bet} (or all-in {all_in_to})."
        if bet_to > all_in_to:
            return False, f"Illegal bet: exceeds stack (max to {all_in_to})."

    if action.type == "Raise":
        if hand.current_bet == 0:
            return False, "Illegal: Raise not allowed when there's no bet (use Bet)."
        raise_to = int(action.amount or 0)
        if raise_to <= hand.current_bet:
            return False, f"Illegal raise: must be > current bet ({hand.current_bet})."
        if raise_to > all_in_to:
            return False, f"Illegal raise: exceeds stack (max to {all_in_to})."
        min_raise_to = max(hand.current_bet + max(hand.last_raise_size, hand.bb), hand.current_bet * 2)
        if raise_to < min_raise_to and raise_to != all_in_to:
            return False, f"Illegal raise: min raise-to is {min_raise_to} (or all-in {all_in_to})."

        # Re-raise lock constraint (short all-in raise does not reopen).
        if hand.raise_locked and seat in hand.acted_this_round:
            return False, "Illegal raise: raising is locked for players who already acted this round."
        if p.stack <= to_call:
            return False, "Illegal raise: no chips beyond call."

    # Fold always allowed when you have action pending.
    return True, None


def _legal_constraints(*, hand: HoldemHand, seat: int) -> dict[str, Any]:
    p = next(pp for pp in hand.players if pp.seat == seat)
    to_call = max(0, hand.current_bet - p.bet_street)
    all_in_to = p.bet_street + p.stack
    can_check = to_call == 0
    can_call = to_call > 0 and p.stack > 0
    can_bet = can_check and hand.current_bet == 0 and p.stack > 0
    can_raise = (
        hand.current_bet > 0
        and p.stack > to_call
        and not (hand.raise_locked and seat in hand.acted_this_round)
    )
    min_bet_to = min(hand.bb, p.stack) if can_bet else None
    min_raise_to = (
        max(hand.current_bet + max(hand.last_raise_size, hand.bb), hand.current_bet * 2)
        if can_raise
        else None
    )
    return {
        "street": hand.street,
        "board": [str(c) for c in hand.board],
        "current_bet": hand.current_bet,
        "to_call": to_call,
        "all_in_to": all_in_to,
        "allowed_actions": [a for a in ["Fold", "Check", "Call", "Bet", "Raise"] if _allowed(a, can_check, can_call, can_bet, can_raise)],
        "bet": {"min_to": min_bet_to, "max_to": all_in_to} if can_bet else None,
        "raise": {"min_to": min_raise_to, "max_to": all_in_to} if can_raise else None,
        "notes": [
            'For Bet/Raise, "amount" is the total bet TO amount (not the added chips).',
        ],
    }


def _allowed(a: str, can_check: bool, can_call: bool, can_bet: bool, can_raise: bool) -> bool:
    if a == "Check":
        return can_check
    if a == "Call":
        return can_call
    if a == "Bet":
        return can_bet
    if a == "Raise":
        return can_raise
    return True


def _build_public_context(*, hand: HoldemHand) -> dict[str, Any]:
    return {
        "street": hand.street,
        "button_seat": hand.button_seat,
        "sb_seat": hand.sb_seat,
        "bb_seat": hand.bb_seat,
        "sb": hand.sb,
        "bb": hand.bb,
        "ante": hand.ante,
        "board": [str(c) for c in hand.board],
        "pot_total": sum(p.contributed for p in hand.players),
        "current_bet": hand.current_bet,
        "last_raise_size": hand.last_raise_size,
        "action_seat": hand.action_seat,
        "pending": sorted(hand.pending),
        "players": [
            {
                "seat": p.seat,
                "name": p.name,
                "stack": p.stack,
                "bet_street": p.bet_street,
                "contributed": p.contributed,
                "folded": p.folded,
                "all_in": p.all_in,
                "last_action": p.last_action,
            }
            for p in sorted(hand.players, key=lambda x: x.seat)
        ],
        "actions_this_street": _actions_this_street(hand),
    }


def _actions_this_street(hand: HoldemHand) -> list[dict[str, Any]]:
    # Collect action events since the last street_start for current street.
    idx = 0
    for i in range(len(hand.events) - 1, -1, -1):
        e = hand.events[i]
        if e.type == "street_start" and str(e.payload.get("street")) == hand.street:
            idx = i + 1
            break
    out: list[dict[str, Any]] = []
    for e in hand.events[idx:]:
        if e.type != "action":
            continue
        payload = dict(e.payload)
        # normalize some fields for clarity
        if "to" in payload and "amount" not in payload:
            payload["amount"] = payload.get("to")
        out.append(payload)
    return out[-24:]  # cap context


def _build_private_context(*, hand: HoldemHand, seat: int) -> dict[str, Any]:
    p = next(pp for pp in hand.players if pp.seat == seat)
    hole = [str(p.hole[0]), str(p.hole[1])] if p.hole else None
    return {
        "seat": seat,
        "hole": hole,
    }


def _render_user_prompt(
    *,
    seat: int,
    seat_name: str,
    public_ctx: dict[str, Any],
    private_ctx: dict[str, Any],
    constraints: dict[str, Any],
    public_thoughts: str | None,
    want_talk: bool,
) -> str:
    talk_line = (
        'Optionally include "talk_public" (short) and/or "talk_private".'
        if want_talk
        else 'Do NOT include "talk_public". You may include "talk_private" only if truly useful.'
    )
    parts: list[str] = [
        f"You are seat {seat} ({seat_name}). Decide your next action.\n",
        f"{talk_line}\n\n",
        "PUBLIC_STATE_JSON:\n",
        f"{_dump(public_ctx)}\n\n",
        "PRIVATE_STATE_JSON:\n",
        f"{_dump(private_ctx)}\n\n",
    ]
    if public_thoughts and public_thoughts.strip():
        parts.append(
            "YOUR_PRIOR_THOUGHTS (from earlier in this hand):\n"
            f"{public_thoughts.strip()}\n\n"
            "Continue reasoning from these notes, updating them for the new situation.\n\n"
        )
    parts.extend(
        [
            "LEGAL_CONSTRAINTS_JSON:\n",
            f"{_dump(constraints)}\n\n",
            "Return ONLY the JSON object.",
        ]
    )
    return "".join(parts)


def _render_repair_prompt(
    *,
    seat: int,
    seat_name: str,
    public_ctx: dict[str, Any],
    private_ctx: dict[str, Any],
    constraints: dict[str, Any],
    public_thoughts: str | None,
    error: str,
    previous_raw: str | None,
    want_talk: bool,
) -> str:
    talk_line = (
        'Optionally include "talk_public" (short) and/or "talk_private".'
        if want_talk
        else 'Do NOT include "talk_public". You may include "talk_private" only if truly useful.'
    )
    prev = (previous_raw or "").strip()
    if len(prev) > 800:
        prev = prev[:800] + "…"
    parts: list[str] = [
        "Your previous output was invalid/illegal.\n",
        f"Error: {error}\n",
        f"Previous output: {prev}\n\n",
        f"You are seat {seat} ({seat_name}). Provide a corrected decision.\n",
        f"{talk_line}\n\n",
        "PUBLIC_STATE_JSON:\n",
        f"{_dump(public_ctx)}\n\n",
        "PRIVATE_STATE_JSON:\n",
        f"{_dump(private_ctx)}\n\n",
    ]
    if public_thoughts and public_thoughts.strip():
        parts.append(f"YOUR_THINKING_TEXT:\n{public_thoughts.strip()}\n\n")
    parts.extend(
        [
            "LEGAL_CONSTRAINTS_JSON:\n",
            f"{_dump(constraints)}\n\n",
            "Return ONLY the corrected JSON object.",
        ]
    )
    return "".join(parts)


def _normalize_talk(s: str | None, *, max_len: int) -> str | None:
    if s is None:
        return None
    t = " ".join(str(s).strip().split())
    if not t:
        return None
    if len(t) > max_len:
        t = t[: max_len - 1] + "…"
    return t


def _dump(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _normalize_thoughts(thoughts: str | list[str] | None) -> str | None:
    if thoughts is None:
        return None
    if isinstance(thoughts, list):
        parts = []
        for x in thoughts:
            t = " ".join(str(x).strip().split())
            if t:
                parts.append(t)
        if not parts:
            return None
        out = "\n".join(parts)
    else:
        out = str(thoughts).strip()
        if not out:
            return None
    # Bound size for UI.
    if len(out) > 1200:
        out = "…\n" + out[-1200:]
    return out

