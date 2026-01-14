## Piper TTS (local, RU voices)

В проекте используется **Piper** через Python-пакет `piper-tts` (генерация WAV на бэкенде, проигрывание в браузере).

### Где лежат модели

Папка моделей (в репозитории):

- `backend/tts/models/ru_RU/`

Там должны быть пары файлов для каждой модели:

- `ru_RU-<voice>-medium.onnx`
- `ru_RU-<voice>-medium.onnx.json`

Сейчас используются (официальные из `rhasspy/piper-voices`):

- `ru_RU-denis-medium`
- `ru_RU-dmitri-medium`
- `ru_RU-irina-medium`
- `ru_RU-ruslan-medium`

Плюс 2 “варианта” (без дополнительных больших моделей):

- `ru_RU-irina-fast` (вариант параметров синтеза)
- `ru_RU-ruslan-slow` (вариант параметров синтеза)

### Как скачать модели (если нужно заново)

Из корня проекта:

```powershell
python -c "import os,urllib.request; os.makedirs('backend/tts/models/ru_RU',exist_ok=True); base='https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/{name}/medium/ru_RU-{name}-medium.onnx{ext}'; voices=['denis','dmitri','irina','ruslan']; out='backend/tts/models/ru_RU';\nfor name in voices:\n  for ext in ['', '.json']:\n    url=base.format(name=name,ext=ext); fn=f'ru_RU-{name}-medium.onnx'+ext; path=os.path.join(out,fn); print('down',fn); urllib.request.urlretrieve(url,path)\nprint('done')"
```

### Зависимости

В `backend/requirements.txt` добавлено:

- `piper-tts`
- `onnxruntime`

Установка:

```powershell
pip install -r backend/requirements.txt
```

### Проверка

- Список голосов: `GET /tts/voices`
- Озвучка: `POST /tts/speak` с JSON `{ "voice_id": "...", "text": "..." }` → `audio/wav`

