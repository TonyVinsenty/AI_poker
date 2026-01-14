from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from backend.app.models_config import LoadedModels, ModelSpec, load_models_config
from backend.app.personas_config import LoadedPersonas, load_personas_config
from backend.app.llm_orchestrator import choose_action_via_llm
from backend.app.openrouter_client import OpenRouterClient
from backend.app.settings import settings
from poker_engine.game import HoldemGame
from poker_engine.hand_history_pokerstars import HandHistoryMeta, render_pokerstars_like
from poker_engine.holdem import Action, HoldemHand, Player


class NewSessionRequest(BaseModel):
    players_count: int = Field(6, ge=2, le=6)
    starting_stack: int = Field(200, ge=1)
    sb: int = Field(1, ge=1)
    bb: int = Field(2, ge=1)
    ante: int = Field(0, ge=0)
    random_seating: bool = True
    profile: Literal["test", "prod"] | None = None
    decision_source: Literal["random", "llm"] = "llm"
    pause_after_thinking: bool = True
    start_with_hand_preview: bool = True
    hero_name: str = "ChatGPT"
    # If provided, this exact order is used as seating. Useful for preview/shuffle in UI.
    seats: list["SeatSpec"] | None = None


class SeatSpec(BaseModel):
    model_id: str = Field(..., description="OpenRouter model id, e.g. 'openai/gpt-4o-mini'")
    display_name: str = Field(..., description="Public name shown in UI, e.g. 'ChatGPT'")
    style_id: str = Field(default="standard", description="Play style id (from /personas)")
    character_id: str = Field(default="standard", description="Voice/character id (from /personas)")


@dataclass(slots=True)
class SeatConfig:
    seat: int
    display_name: str
    model_id: str
    style_id: str = "standard"
    character_id: str = "standard"


@dataclass(slots=True)
class PokerSession:
    loaded_models: LoadedModels
    loaded_personas: LoadedPersonas
    seats: list[SeatConfig]
    hero_name: str
    game: HoldemGame
    starting_stack: int
    decision_source: Literal["random", "llm"] = "llm"
    pause_after_thinking: bool = True

    rng: random.Random = field(default_factory=random.Random)
    between_hands: bool = False
    archived_hand_id: int | None = None
    talk_public_by_seat: dict[int, str] = field(default_factory=dict)
    last_private_message: str | None = None
    last_llm_error: str | None = None
    llm_error_by_seat: dict[int, str] = field(default_factory=dict)
    notify_ws: Callable[[dict[str, object]], None] | None = None
    pending_action_seat: int | None = None
    pending_action: Action | None = None
    disabled_model_ids: set[str] = field(default_factory=set)
    thought_text_by_seat: dict[int, str] = field(default_factory=dict)
    thought_history_by_seat: dict[int, list[str]] = field(default_factory=dict)
    hand_preview: bool = True

    def state(self) -> dict[str, object]:
        hand = self.game.current_hand
        table_players = [{"seat": p.seat, "name": p.name, "stack": p.stack} for p in self.game.players]
        return {
            "profile": self.loaded_models.profile,
            "hero_name": self.hero_name,
            "hand_id": self.game.hand_id,
            "button_seat": self.game.button_seat,
            "sb": self.game.sb,
            "bb": self.game.bb,
            "ante": self.game.ante,
            "decision_source": self.decision_source,
            "pause_after_thinking": self.pause_after_thinking,
            "last_private_message": self.last_private_message,
            "last_llm_error": self.last_llm_error,
            "starting_stack": int(self.starting_stack),
            "hand": _hand_snapshot(
                hand,
                talk_public_by_seat=self.talk_public_by_seat,
                llm_error_by_seat=self.llm_error_by_seat,
                pending_action_seat=self.pending_action_seat,
                pending_action=self.pending_action,
                thought_text_by_seat=self.thought_text_by_seat,
                hand_preview=self.hand_preview,
            ),
            "table_players": table_players,
            "between_hands": self.between_hands,
            "seats": [
                {
                    "seat": s.seat,
                    "display_name": s.display_name,
                    "model_id": s.model_id,
                    "style_id": s.style_id,
                    "character_id": s.character_id,
                }
                for s in self.seats
            ],
        }

    def ensure_hand(self) -> HoldemHand:
        if self.game.current_hand is None:
            self.game.start_new_hand(seed=self.rng.randrange(0, 2**31 - 1))
        assert self.game.current_hand is not None
        return self.game.current_hand

    def step_action(self) -> list[dict[str, object]]:
        hand = self.ensure_hand()
        if hand.street == "hand_end":
            # Pause between hands so UI can show showdown/winner frame.
            if not self.between_hands:
                self._archive_once(hand)
                self.between_hands = True
                self._emit_state()
                return []
            # Next click continues: advance button and start a new hand.
            self._advance_to_next_hand()
            hand = self.ensure_hand()
            self.hand_preview = True
            self._emit_state()
            # Show preview for next hand; do not start LLM yet.
            return []

        seat = hand.action_seat
        assert seat is not None

        # Hand preview stage: show hole cards/blinds, but don't act until user starts the hand.
        if self.hand_preview:
            self.hand_preview = False
            self._emit_state()

        # Two-step LLM mode: first click produces thoughts+decision, second click applies action.
        if self.pause_after_thinking and self.decision_source == "llm":
            if self.pending_action is not None:
                # Apply the previously decided action (if still same seat).
                if self.pending_action_seat != seat:
                    # State changed unexpectedly; drop pending and continue safely.
                    self.pending_action = None
                    self.pending_action_seat = None
                else:
                    action = self.pending_action
                    self.pending_action = None
                    self.pending_action_seat = None
                    before_len = len(hand.events)
                    hand.apply_action(seat, action)
                    new_events = hand.events[before_len:]
                    payloads = [{"type": e.type, "payload": e.payload} for e in new_events]
                    if hand.street == "hand_end":
                        self._archive_once(hand)
                        self.between_hands = True
                    return payloads

            # No pending action yet -> think + decide, but do not apply.
            # Emit current state early so UI shows who's to act.
            self._emit_state()
            action = self._choose_action(hand, seat)
            self.pending_action = action
            self.pending_action_seat = seat
            return []

        action = self._choose_action(hand, seat)
        before_len = len(hand.events)
        hand.apply_action(seat, action)
        new_events = hand.events[before_len:]
        payloads = [{"type": e.type, "payload": e.payload} for e in new_events]

        if hand.street == "hand_end":
            self._archive_once(hand)
            self.between_hands = True
        return payloads

    def _emit_state(self) -> None:
        """
        Best-effort WS push of current session state.
        Useful for long-running LLM requests so UI doesn't look frozen.
        """
        if self.notify_ws is None:
            return
        try:
            # Use an existing message type the UI already handles.
            self.notify_ws({"type": "snapshot", "state": self.state()})
        except Exception:
            return

    def step_street(self) -> list[dict[str, object]]:
        hand = self.ensure_hand()
        if hand.street == "hand_end":
            if not self.between_hands:
                self._archive_once(hand)
                self.between_hands = True
                self._emit_state()
                return []
            self._advance_to_next_hand()
            hand = self.ensure_hand()
        # Prevent infinite loop with pause-after-thinking mode.
        if self.pause_after_thinking and self.decision_source == "llm":
            return self.step_action()
        start_street = hand.street
        events: list[dict[str, object]] = []
        # progress until street changes (or hand ends)
        while hand.street == start_street and hand.street != "hand_end":
            events.extend(self.step_action())
        return events

    # ---------- internal ----------
    def _choose_action(self, hand: HoldemHand, seat: int) -> Action:
        legal = hand.legal_actions(seat)
        if not legal:
            return Action("Check")

        # LLM policy (dev default). If LLM fails, repair/fallback keeps the game moving.
        if self.decision_source == "llm" and settings.openrouter_api_key_clean:
            seat_cfg = next((s for s in self.seats if s.seat == seat), None)
            if seat_cfg is not None and seat_cfg.model_id:
                if seat_cfg.model_id in self.disabled_model_ids:
                    self.last_llm_error = f"{seat_cfg.display_name}: model disabled (no endpoints / unstable)"
                    return _safe_fallback_action(legal)
                try:
                    client = OpenRouterClient(
                        api_key=settings.openrouter_api_key_clean,
                        base_url=settings.openrouter_base_url,
                        timeout_s=30.0,
                    )

                    want_talk = False  # keep table talk disabled for now
                    style_prompt = (self.loaded_personas.style_by_id().get(seat_cfg.style_id) or None)
                    character_prompt = (self.loaded_personas.character_by_id().get(seat_cfg.character_id) or None)
                    res = choose_action_via_llm(
                        client=client,
                        model_id=seat_cfg.model_id,
                        hand=hand,
                        seat=seat,
                        seat_name=seat_cfg.display_name,
                        talkativeness=1.0 if want_talk else 0.0,
                        public_thoughts=_format_prior_thoughts(self.thought_history_by_seat.get(seat, [])),
                        max_repair_attempts=2,
                        style_prompt=(style_prompt.prompt if style_prompt else None),
                        character_prompt=(character_prompt.prompt if character_prompt else None),
                    )
                    if res.thoughts_text:
                        self.thought_text_by_seat[seat] = res.thoughts_text
                        self.thought_history_by_seat.setdefault(seat, []).append(res.thoughts_text)
                        self.thought_history_by_seat[seat] = self.thought_history_by_seat[seat][-6:]
                        self._emit_think(seat, phase="end", text=res.thoughts_text)
                    if res.talk_public:
                        self.talk_public_by_seat[seat] = res.talk_public
                    else:
                        self.talk_public_by_seat.pop(seat, None)
                    if res.talk_private:
                        self.last_private_message = f"{seat_cfg.display_name}: {res.talk_private}"
                    self.llm_error_by_seat.pop(seat, None)
                    self.last_llm_error = None
                    return res.action
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                    # Gentle retry for transient provider throttling.
                    if "HTTP 429" in err or "code\":429" in err:
                        try:
                            time.sleep(1.2)
                            res = choose_action_via_llm(
                                client=client,
                                model_id=seat_cfg.model_id,
                                hand=hand,
                                seat=seat,
                                seat_name=seat_cfg.display_name,
                                talkativeness=0.0,
                                public_thoughts=_format_prior_thoughts(self.thought_history_by_seat.get(seat, [])),
                                max_repair_attempts=1,
                            )
                            if res.thoughts_text:
                                self.thought_text_by_seat[seat] = res.thoughts_text
                                self.thought_history_by_seat.setdefault(seat, []).append(res.thoughts_text)
                                self.thought_history_by_seat[seat] = self.thought_history_by_seat[seat][-6:]
                                self._emit_think(seat, phase="end", text=res.thoughts_text)
                            self.llm_error_by_seat.pop(seat, None)
                            self.last_llm_error = None
                            return res.action
                        except Exception:
                            pass
                    # Hint for common OpenRouter privacy policy issue (free models blocked).
                    if "Free model publication" in err or "openrouter.ai/settings/privacy" in err:
                        err = (
                            "OpenRouter privacy policy blocks free models.\n"
                            "Enable 'Free model publication' in https://openrouter.ai/settings/privacy "
                            "or switch to non-free models.\n"
                            + err
                        )
                    if "No endpoints found for" in err:
                        self.disabled_model_ids.add(seat_cfg.model_id)
                    self.llm_error_by_seat[seat] = err
                    self.last_llm_error = f"{seat_cfg.display_name}: {err}"
                    self._emit_think(seat, phase="end", text=_trim_thoughts(f"LLM error → fallback\n{err}"))
                    return _safe_fallback_action(legal)

            # LLM requested but no model id configured -> still keep game moving.
            self.last_llm_error = "LLM requested but seat has no model_id configured."
            return _safe_fallback_action(legal)

        if self.decision_source == "llm":
            # LLM requested but no API key configured -> keep game moving.
            self.last_llm_error = "LLM requested but OPENROUTER_API_KEY is not configured."
            return _safe_fallback_action(legal)

        # Simple random policy (fallback).
        # Simple, fixed heuristic (director knobs removed).
        checks = [a for a in legal if a.type == "Check"]
        calls = [a for a in legal if a.type == "Call"]
        folds = [a for a in legal if a.type == "Fold"]
        bets = [a for a in legal if a.type == "Bet"]
        raises = [a for a in legal if a.type == "Raise"]

        r = self.rng.random()
        aggr = 0.5
        if raises and r < 0.10 * aggr:
            base = raises[0]
            assert base.amount is not None
            p = hand.acting_player()
            max_to = p.bet_street + p.stack
            to_amt = min(max_to, base.amount + self.rng.choice([0, hand.bb, 2 * hand.bb, 4 * hand.bb]))
            cand = Action("Raise", amount=to_amt)
            if (cand.type, cand.amount) in {(a.type, a.amount) for a in legal}:
                return cand
            return base
        if bets and r < 0.10 * aggr:
            return bets[0]
        if calls and r < 0.55:
            return calls[0]
        if checks and r < 0.85:
            return checks[0]
        if folds:
            return folds[0]
        return legal[0]

    def _emit_think(self, seat: int, *, phase: Literal["start", "update", "end"], text: str) -> None:
        if self.notify_ws is None:
            return
        try:
            self.notify_ws({"type": "think", "seat": seat, "phase": phase, "text": text})
        except Exception:
            return

    def _stream_public_thoughts(
        self,
        *,
        hand: HoldemHand,
        seat: int,
        seat_name: str,
        client: OpenRouterClient,
        model_id: str,
    ) -> str | None:
        """
        Generate readable "thinking" (one-shot), then publish once via WS.
        This is separate from the strict JSON decision call.
        """
        if self.notify_ws is None:
            return None

        public_ctx = {
            "street": hand.street,
            "board": [str(c) for c in hand.board],
            "pot_total": sum(p.contributed for p in hand.players),
            "current_bet": hand.current_bet,
            "button_seat": hand.button_seat,
            "sb": hand.sb,
            "bb": hand.bb,
            "to_act_seat": hand.action_seat,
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
        }

        sys = (
            "Ты покерный бот. Думай вслух для зрителей, пока выбираешь действие.\n"
            "Правила:\n"
            "- Выводи ТОЛЬКО обычный текст (без JSON и без markdown).\n"
            "- НЕ раскрывай свои точные карманные карты.\n"
            "- Пиши по-русски, короткими строками.\n"
            "- Упоминай: позицию, размер банка, цену колла, текстуру доски, диапазоны/комбы (общо).\n"
            "- 4–10 строк максимум.\n"
        )
        user = (
            f"Ты seat {seat} ({seat_name}). Подумай вслух про решение.\n"
            f"Публичное состояние (JSON): {json.dumps(public_ctx, ensure_ascii=False, separators=(',', ':'), sort_keys=True)}\n"
            "Начни сразу."
        )

        try:
            resp = client.chat_completions(
                model=model_id,
                messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
                temperature=0.7,
                max_tokens=260,
            )
            text = str(resp.get("choices", [{}])[0].get("message", {}).get("content", "") or "").strip()
            if text:
                text = _trim_thoughts(text)
                # Persist for UI even if WS delivery fails.
                self.thought_text_by_seat[seat] = text
                self._emit_think(seat, phase="end", text=text)
                return text
            return None
        except Exception:
            # Thoughts are best-effort; ignore errors and proceed to decision.
            return None

    def _archive_once(self, hand: HoldemHand) -> None:
        if self.archived_hand_id == self.game.hand_id:
            return
        settings.logs_path.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)

        # JSON events
        events_path = settings.logs_path / f"hand_{self.game.hand_id}.events.json"
        events_path.write_text(
            json.dumps([{"type": e.type, "payload": e.payload} for e in hand.events], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # PokerStars-like HH
        hh_path = settings.logs_path / f"hand_{self.game.hand_id}.txt"
        hh = render_pokerstars_like(
            hand,
            HandHistoryMeta(hand_id=self.game.hand_id, table_name="AI Poker", timestamp=now, hero_name=self.hero_name),
        )
        hh_path.write_text(hh, encoding="utf-8")
        self.archived_hand_id = self.game.hand_id

    def _advance_to_next_hand(self) -> None:
        if self.game.current_hand is not None and self.game.current_hand.street == "hand_end":
            self.game.finish_hand_and_advance()
        # Auto-rebuy busted stacks so table stays full.
        self._auto_rebuy_busted_players()
        self.between_hands = False
        self.archived_hand_id = None
        self.pending_action = None
        self.pending_action_seat = None
        self.thought_text_by_seat.clear()
        self.thought_history_by_seat.clear()
        self.hand_preview = True

    def _auto_rebuy_busted_players(self) -> None:
        target = int(self.starting_stack)
        if target <= 0:
            return
        for p in self.game.players:
            if int(p.stack) <= 0:
                p.stack = target


def _format_prior_thoughts(items: list[str]) -> str | None:
    if not items:
        return None
    # Keep a compact recap to avoid bloating prompts.
    joined = "\n\n".join(x.strip() for x in items if x and x.strip())
    if not joined:
        return None
    if len(joined) > 1200:
        joined = "…\n" + joined[-1200:]
    return joined


def create_session(req: NewSessionRequest) -> PokerSession:
    profile = req.profile or settings.model_profile
    loaded = load_models_config(settings.models_config_file, profile)
    personas = load_personas_config(settings.personas_config_file)
    if req.seats is None and len(loaded.models) < req.players_count:
        raise ValueError(f"Profile '{profile}' has only {len(loaded.models)} models, need {req.players_count}.")

    if req.seats is not None:
        if len(req.seats) != req.players_count:
            raise ValueError("seats length must equal players_count")
        models = list(req.seats)
    else:
        models = loaded.models[: req.players_count]
        if req.random_seating:
            models = list(models)
            random.Random().shuffle(models)

    style_ids = personas.style_by_id()
    char_ids = personas.character_by_id()
    seats: list[SeatConfig] = []
    for i, m in enumerate(models):
        sid = getattr(m, "style_id", "standard") or "standard"
        cid = getattr(m, "character_id", "standard") or "standard"
        if sid not in style_ids:
            sid = "standard"
        if cid not in char_ids:
            cid = "standard"
        seats.append(SeatConfig(seat=i, display_name=m.display_name, model_id=m.model_id, style_id=sid, character_id=cid))
    players = [Player(seat=s.seat, name=s.display_name, stack=req.starting_stack) for s in seats]

    game = HoldemGame(players=players, sb=req.sb, bb=req.bb, ante=req.ante, button_seat=0, hand_id=1)
    sess = PokerSession(
        loaded_models=loaded,
        loaded_personas=personas,
        seats=seats,
        hero_name=req.hero_name,
        game=game,
        starting_stack=req.starting_stack,
        decision_source=req.decision_source,
        pause_after_thinking=req.pause_after_thinking,
    )
    if req.start_with_hand_preview:
        sess.ensure_hand()
        sess.hand_preview = True
    else:
        sess.hand_preview = False
    return sess


def _hand_snapshot(
    hand: HoldemHand | None,
    *,
    talk_public_by_seat: dict[int, str] | None = None,
    llm_error_by_seat: dict[int, str] | None = None,
    pending_action_seat: int | None = None,
    pending_action: Action | None = None,
    thought_text_by_seat: dict[int, str] | None = None,
    hand_preview: bool = False,
) -> dict[str, object] | None:
    if hand is None:
        return None
    talk_public_by_seat = talk_public_by_seat or {}
    llm_error_by_seat = llm_error_by_seat or {}
    thought_text_by_seat = thought_text_by_seat or {}
    # Compute showdown/winner summary for UI.
    showdown = next((e for e in hand.events if e.type == "showdown"), None)
    win_by_fold = next((e for e in hand.events if e.type == "win_by_fold"), None)
    result: dict[str, object] | None = None
    if showdown is not None:
        payouts = showdown.payload.get("payouts", {})
        hand_names_raw = showdown.payload.get("hand_names", {})
        hand_names: dict[str, str] = {}
        if isinstance(hand_names_raw, dict):
            for k, v in hand_names_raw.items():
                hand_names[str(k)] = str(v)
        winner_seats: list[int] = []
        max_amt = 0
        if isinstance(payouts, dict):
            for k, v in payouts.items():
                try:
                    seat = int(k)
                    amt = int(v)
                except Exception:
                    continue
                if amt > max_amt:
                    max_amt = amt
                    winner_seats = [seat]
                elif amt == max_amt and amt > 0:
                    winner_seats.append(seat)
        result = {
            "type": "showdown",
            "winner_seats": winner_seats,
            "winner_amount": max_amt,
            "hand_names": hand_names,
            "payouts": payouts,
        }
    elif win_by_fold is not None:
        seat = int(win_by_fold.payload["seat"])
        amt = int(win_by_fold.payload["amount"])
        result = {"type": "win_by_fold", "winner_seats": [seat], "winner_amount": amt}
    return {
        "street": hand.street,
        "action_seat": hand.action_seat,
        "pending": sorted(hand.pending),
        "board": [str(c) for c in hand.board],
        "current_bet": hand.current_bet,
        "pot_total": sum(p.contributed for p in hand.players),
        "button_seat": hand.button_seat,
        "sb_seat": hand.sb_seat,
        "bb_seat": hand.bb_seat,
        "result": result,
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
                "last_action_display": _last_action_display(hand, p.seat),
                "last_action_is_all_in": _last_action_is_all_in(hand, p.seat),
                "talk_public": talk_public_by_seat.get(p.seat),
                "llm_error": llm_error_by_seat.get(p.seat),
                "thought_text": thought_text_by_seat.get(p.seat),
                "hole": [str(p.hole[0]), str(p.hole[1])] if p.hole else None,
                "hand_name": (result.get("hand_names", {}) if result else {}).get(str(p.seat)),
            }
            for p in sorted(hand.players, key=lambda x: x.seat)
        ],
        "awaiting_action_confirmation": bool(pending_action) and pending_action_seat == hand.action_seat,
        "pending_action": (
            {"seat": pending_action_seat, "type": pending_action.type, "amount": pending_action.amount}
            if pending_action is not None
            else None
        ),
        "hand_preview": bool(hand_preview),
    }


def _street_start_index(hand: HoldemHand) -> int:
    for i in range(len(hand.events) - 1, -1, -1):
        e = hand.events[i]
        if e.type == "street_start" and str(e.payload.get("street")) == hand.street:
            return i + 1
    return 0


def _last_action_event_for_seat(hand: HoldemHand, seat: int) -> tuple[int, dict[str, object]] | None:
    start = _street_start_index(hand)
    for i in range(len(hand.events) - 1, start - 1, -1):
        e = hand.events[i]
        if e.type != "action":
            continue
        try:
            if int(e.payload.get("seat")) != seat:
                continue
        except Exception:
            continue
        return i, e.payload
    return None


def _last_action_is_all_in(hand: HoldemHand, seat: int) -> bool:
    ev = _last_action_event_for_seat(hand, seat)
    if ev is None:
        return False
    _, payload = ev
    return bool(payload.get("all_in", False))


def _last_action_display(hand: HoldemHand, seat: int) -> str | None:
    ev = _last_action_event_for_seat(hand, seat)
    if ev is None:
        # No action yet this street.
        return None
    idx, payload = ev
    typ = str(payload.get("type") or "")
    if not typ:
        return None
    is_all_in = bool(payload.get("all_in", False))

    # Count raises before this action (current street only).
    start = _street_start_index(hand)
    raises_before = 0
    for j in range(start, idx):
        e = hand.events[j]
        if e.type != "action":
            continue
        if str(e.payload.get("type")) == "Raise":
            raises_before += 1

    # Helper: best-effort "to" amount for sizing.
    to_amt: int | None = None
    if "to" in payload:
        try:
            to_amt = int(payload.get("to"))  # type: ignore[arg-type]
        except Exception:
            to_amt = None

    if is_all_in:
        # Prefer "to" if available; otherwise use player's bet_street (post-action).
        p = next(pp for pp in hand.players if pp.seat == seat)
        all_in_to = to_amt if to_amt is not None else int(p.bet_street)
        return f"All In {all_in_to}"

    if typ == "Fold":
        return "Fold"
    if typ == "Check":
        return "Check"
    if typ == "Call":
        try:
            amt = int(payload.get("amount"))  # type: ignore[arg-type]
            return f"Call {amt}"
        except Exception:
            return "Call"
    if typ == "Bet":
        if to_amt is not None:
            return f"Bet {to_amt}"
        return "Bet"
    if typ == "Raise":
        label = "Raise" if raises_before == 0 else f"{raises_before + 2}-Bet"
        if to_amt is not None:
            return f"{label} {to_amt}"
        return label

    return typ


def _safe_fallback_action(legal: list[Action]) -> Action:
    # Requirement: Check if possible, else Call, else Fold.
    for t in ("Check", "Call", "Fold"):
        a = next((x for x in legal if x.type == t), None)
        if a is not None:
            return Action(a.type, amount=a.amount)
    return Action(legal[0].type, amount=legal[0].amount)


def _trim_thoughts(text: str) -> str:
    # Keep it readable and bounded for UI.
    s = (text or "").strip()
    if not s:
        return "Thinking…"
    # Normalize excessive blank lines.
    while "\n\n\n" in s:
        s = s.replace("\n\n\n", "\n\n")
    # Keep last chunk so bubble doesn't grow upwards forever.
    if len(s) > 900:
        s = "…\n" + s[-900:]
    return s

