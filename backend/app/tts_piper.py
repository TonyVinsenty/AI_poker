from __future__ import annotations

import io
import os
import shutil
import wave
from dataclasses import dataclass
from pathlib import Path

from piper.config import SynthesisConfig
from piper.voice import PiperVoice


@dataclass(frozen=True, slots=True)
class PiperVoiceSpec:
    voice_id: str
    display_name: str
    model_path: Path
    config_path: Path
    synth: SynthesisConfig | None = None


class PiperTTS:
    """
    Minimal Piper wrapper:
    - loads ONNX models from disk
    - synthesizes WAV bytes for short phrases
    - provides a small curated list of voices (4 base + 2 variants)
    """

    def __init__(self, *, models_dir: Path):
        self.models_dir = models_dir
        self._model_cache: dict[Path, PiperVoice] = {}

    def _ensure_espeak_data_dir(self) -> Path:
        """
        Piper uses espeak-ng for phonemization.
        On Windows, espeak-ng can break when the data directory path contains non-ASCII chars
        (common for user profile paths). To make it robust, we copy espeak-ng-data into the repo
        under an ASCII path and point Piper at it.
        """

        # Put it next to models: backend/tts/espeak-ng-data (ASCII-safe for this repo path).
        target = (self.models_dir.parents[1] / "espeak-ng-data").resolve()
        phontab = target / "phontab"
        if phontab.exists():
            return target

        # Source: packaged with piper-tts (might live under user profile path).
        src = Path(str(PiperVoice.load.__defaults__[2])).resolve()  # type: ignore[index]
        if not src.exists():
            raise FileNotFoundError(f"Bundled espeak-ng-data not found at: {src}")

        target.parent.mkdir(parents=True, exist_ok=True)
        # Copy tree once (best-effort).
        if target.exists():
            # Partial copy; try to continue.
            pass
        else:
            shutil.copytree(src, target)
        if not phontab.exists():
            raise FileNotFoundError(f"espeak-ng-data copy failed (missing phontab) at: {target}")
        return target

    def _require_file(self, p: Path) -> None:
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(str(p))

    def _load_model(self, model_path: Path, config_path: Path) -> PiperVoice:
        model_path = model_path.resolve()
        config_path = config_path.resolve()
        self._require_file(model_path)
        self._require_file(config_path)
        cached = self._model_cache.get(model_path)
        if cached is not None:
            return cached
        espeak_dir = self._ensure_espeak_data_dir()
        # Some espeak-ng builds respect this env var when resolving internal tables.
        os.environ["ESPEAK_DATA_PATH"] = str(espeak_dir)
        v = PiperVoice.load(str(model_path), config_path=str(config_path), use_cuda=False)
        self._model_cache[model_path] = v
        return v

    def list_voices(self) -> list[PiperVoiceSpec]:
        """
        Return a curated set of RU voices from `rhasspy/piper-voices`.
        If some models are missing on disk, they are omitted.
        """

        # Official ru_RU voices commonly available in piper-voices:
        base = [
            ("ru_RU-denis-medium", "Denis (RU, male)"),
            ("ru_RU-dmitri-medium", "Dmitri (RU, male)"),
            ("ru_RU-irina-medium", "Irina (RU, female)"),
            ("ru_RU-ruslan-medium", "Ruslan (RU, male)"),
        ]

        out: list[PiperVoiceSpec] = []
        for key, label in base:
            model = self.models_dir / f"{key}.onnx"
            cfg = self.models_dir / f"{key}.onnx.json"
            if model.exists() and cfg.exists():
                out.append(PiperVoiceSpec(voice_id=key, display_name=label, model_path=model, config_path=cfg))

        # Two lightweight "variants" to get more distinct voices without extra big models.
        # These reuse the same model but alter synthesis parameters (mostly speaking rate / prosody).
        def _variant(
            *,
            base_id: str,
            voice_id: str,
            display_name: str,
            synth: SynthesisConfig,
        ) -> None:
            model = self.models_dir / f"{base_id}.onnx"
            cfg = self.models_dir / f"{base_id}.onnx.json"
            if model.exists() and cfg.exists():
                out.append(
                    PiperVoiceSpec(
                        voice_id=voice_id,
                        display_name=display_name,
                        model_path=model,
                        config_path=cfg,
                        synth=synth,
                    )
                )

        _variant(
            base_id="ru_RU-irina-medium",
            voice_id="ru_RU-irina-fast",
            display_name="Irina Fast (RU, female variant)",
            synth=SynthesisConfig(length_scale=0.86, noise_scale=0.75, noise_w_scale=0.9, speaker_id=None, normalize_audio=True, volume=1.0),
        )
        _variant(
            base_id="ru_RU-ruslan-medium",
            voice_id="ru_RU-ruslan-slow",
            display_name="Ruslan Slow (RU, male variant)",
            synth=SynthesisConfig(length_scale=1.22, noise_scale=0.6, noise_w_scale=0.8, speaker_id=None, normalize_audio=True, volume=1.0),
        )

        # Keep stable order.
        return out

    def find_voice(self, voice_id: str) -> PiperVoiceSpec:
        voices = {v.voice_id: v for v in self.list_voices()}
        v = voices.get(voice_id)
        if v is None:
            raise ValueError(f"Unknown voice_id: {voice_id}")
        return v

    def synthesize_wav_bytes(self, *, voice_id: str, text: str) -> bytes:
        t = (text or "").strip()
        if not t:
            raise ValueError("Empty text.")
        if len(t) > 400:
            # Keep it snappy; these are bubble chunks.
            t = t[:400]

        spec = self.find_voice(voice_id)
        voice = self._load_model(spec.model_path, spec.config_path)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice.synthesize_wav(t, wf, syn_config=spec.synth, set_wav_format=True)
        return buf.getvalue()

