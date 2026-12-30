"""
Whisper Neural Speech Recognition Engine for Friday AI Assistant
================================================================
Provides high-accuracy offline multilingual speech-to-text using Faster-Whisper (CTranslate2).
Replaces legacy low-accuracy Kaldi/Vosk models with transformer-based acoustic perception.
"""

import os
import logging
import threading
from typing import Optional, Union, List
from pathlib import Path
import numpy as np

logger = logging.getLogger("FridayWhisper")

_WHISPER_AVAILABLE = False
try:
    from faster_whisper import WhisperModel
    _WHISPER_AVAILABLE = True
except ImportError:
    pass


class WhisperTranscriber:
    """
    Offline Speech-to-Text transcriber powered by Faster-Whisper.
    Runs on CPU (int8 quantized) or GPU with sub-second latency.
    """
    _instance: Optional["WhisperTranscriber"] = None
    _lock = threading.Lock()
    _model_cache: dict = {}

    @classmethod
    def get_instance(
        cls,
        model_size: Optional[str] = None,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
    ) -> "WhisperTranscriber":
        """Returns a shared singleton WhisperTranscriber instance."""
        with cls._lock:
            resolved_size = model_size or os.environ.get("FRIDAY_WHISPER_MODEL", "base")
            if (
                cls._instance is None
                or cls._instance.model_size != resolved_size
                or cls._instance.device != device
                or cls._instance.compute_type != compute_type
            ):
                cls._instance = cls(
                    model_size=resolved_size,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=cpu_threads,
                )
            return cls._instance

    def __init__(
        self,
        model_size: Optional[str] = None,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4
    ):
        self.model_size = model_size or os.environ.get("FRIDAY_WHISPER_MODEL", "base")
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self._model: Optional[WhisperModel] = None
        self._load_lock = threading.Lock()

    @classmethod
    def is_available(cls) -> bool:
        """Checks if faster-whisper is installed."""
        return _WHISPER_AVAILABLE

    def load_model(self) -> bool:
        """Pre-loads the Whisper model weights into memory."""
        if self._model is not None:
            return True
        if not _WHISPER_AVAILABLE:
            logger.warning("faster-whisper is not installed. Whisper transcription unavailable.")
            return False

        cache_key = (self.model_size, self.device, self.compute_type, self.cpu_threads)
        with self._load_lock:
            if self._model is not None:
                return True
            with self._lock:
                cached = self._model_cache.get(cache_key)
                if cached is not None:
                    self._model = cached
                    return True
            try:
                import time
                t0 = time.time()
                logger.info(f"Loading Whisper ({self.model_size}) speech recognition engine...")
                try:
                    # Prefer locally cached weights so startup never stalls on HuggingFace HTTP checks.
                    loaded = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                        cpu_threads=self.cpu_threads,
                        local_files_only=True,
                    )
                except Exception:
                    loaded = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                        cpu_threads=self.cpu_threads,
                    )
                with self._lock:
                    self._model_cache[cache_key] = loaded
                self._model = loaded
                logger.info(f"Whisper ({self.model_size}) ready in {time.time() - t0:.2f}s.")
                return True
            except Exception as e:
                logger.error(f"Failed to load Whisper model: {e}", exc_info=True)
                self._model = None
                return False

    def transcribe(
        self,
        audio: Union[str, Path, np.ndarray],
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None
    ) -> str:
        """
        Transcribes a 16kHz audio buffer (numpy float32 array or WAV file path).
        Returns clean recognized text string.
        """
        if not self.load_model() or self._model is None:
            return ""

        try:
            # If numpy array, ensure float32
            if isinstance(audio, np.ndarray):
                if audio.dtype != np.float32:
                    audio = audio.astype(np.float32)
                if np.max(np.abs(audio)) > 1.5:
                    audio = audio / 32768.0
            elif isinstance(audio, Path):
                audio = str(audio)

            prompt = initial_prompt or "Desktop assistant voice command, open applications, search or answer questions."

            segments, info = self._model.transcribe(
                audio,
                beam_size=2,
                best_of=2,
                vad_filter=True,
                language=language,
                initial_prompt=prompt,
                condition_on_previous_text=False
            )

            text_parts: List[str] = []
            for seg in segments:
                t = seg.text.strip()
                if t:
                    text_parts.append(t)

            final_text = " ".join(text_parts).strip()
            if final_text:
                logger.info(f"[Whisper Transcribed ({info.language})]: \"{final_text}\"")
            return final_text
        except Exception as e:
            logger.error(f"Error during Whisper transcription: {e}", exc_info=True)
            return ""
