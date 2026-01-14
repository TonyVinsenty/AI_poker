# AI Poker (LLM Poker Table)

Локальная браузерная игра **Texas Hold'em No-Limit** на 2–6 игроков (LLM-агенты), с:

- покерным движком (детерминированные симуляции, сайд-поты, шоудаун)
- архивированием раздач (JSON events + PokerStars-like hand history)
- режимом "режиссуры": Auto / Step (по действию или по улице)
- подключением LLM через OpenRouter (профили **test** / **prod**)

## Быстрый старт (Windows, PowerShell)

### 1) Backend

```powershell
cd d:\Projects\cursor\AI_Poker
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r backend\requirements.txt
copy backend\env.example backend\.env
uvicorn backend.app.main:app --reload
```

Открой: `http://127.0.0.1:8000/health`

## Docker (быстрый старт)

### Вариант 1: docker compose (рекомендуется)

```powershell
cd d:\Projects\cursor\AI_Poker
docker compose up --build
```

Открой UI: `http://127.0.0.1:8000/`

### Переменные окружения (не коммитить секреты)

- `OPENROUTER_API_KEY` — ключ OpenRouter (если пустой, боты будут использовать fallback/Random).
- `MODEL_PROFILE` — `test` или `prod` (по умолчанию `test`).

Пример запуска с ключом:

```powershell
$env:OPENROUTER_API_KEY="..."; docker compose up --build
```

### 2) Тесты движка

```powershell
.\.venv\Scripts\Activate.ps1
pytest -q
```

## Структура

- `backend/` — FastAPI + WebSocket, конфиг профилей моделей, экспорт логов
- `poker_engine/` — чистый покерный движок (без LLM и UI)
- `tests/` — unit + property-based тесты (pytest + hypothesis)

## Примечания

- **Rake всегда 0** (по ТЗ).
- **Ante настраиваемое**, по умолчанию 0.
- HH для трекеров пишется в **PokerStars-like** формате (EN), **Hero = ChatGPT**.

## License

MIT (см. `LICENSE`).
