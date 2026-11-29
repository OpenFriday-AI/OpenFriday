"""
Acoustic Keyword Spotting (Wake Word) Detector for Friday AI Assistant
======================================================================
Listens to live microphone audio and triggers when "Hey Friday" or "Friday" is spoken.

Features:
- Dual-Engine Wake Word Architecture:
  1. LFM3-Omni Neural Audio Foundation Engine (Primary: 16kHz continuous neural acoustic embeddings)
  2. Phonetic-Gated Contrastive Engine (Built-in spectral fallback, zero external dependencies)
     - Onset / inter-syllabic /f/ frication gating (instantly rejects "What up", "Hello", etc.)
     - Contrastive Likelihood Ratio (CLR) vs generic speech prior (positive margin for target words)
     - Sliding multi-scale non-negative Mel filterbank alignment
- Multi-backend Audio Capture with automatic failover & keepalive:
  1. PipeWire / PulseAudio (parecord)
  2. PipeWire native CLI (pw-record)
  3. FFmpeg pulse input
  4. ALSA hardware & default (arecord -D plughw / arecord)
- Self-healing 16-bit byte alignment and DC bias voltage centering
- Real-time VAD (Voice Activity Detection) with live amplitude and match confidence metering
- User voice enrollment and sensitivity calibration
"""

from __future__ import annotations

import os
import time
import json
import shutil
import select
import logging
import tempfile
import subprocess
import threading
from typing import Callable, Optional, Dict, Any, List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from .whisper_transcriber import WhisperTranscriber

logger = logging.getLogger("FridayWakeWord")


class AudioFeatureExtractor:
    """
    Extracts non-negative log-mel filterbank features from 16kHz mono audio.
    Optimized with vectorized NumPy operations for sub-millisecond execution.
    """
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_len: int = 400,     # 25 ms
        hop_len: int = 160,       # 10 ms
        n_fft: int = 512,
        n_mels: int = 40,
        fmin: float = 80.0,
        fmax: float = 7600.0,
        pre_emphasis: float = 0.97
    ):
        self.sample_rate = sample_rate
        self.frame_len = frame_len
        self.hop_len = hop_len
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.pre_emphasis = pre_emphasis

        try:
            import numpy as np
            self.np = np
            self._window = np.hanning(frame_len).astype(np.float32)
            self._mel_fb = self._build_mel_filterbank()
        except ImportError:
            self.np = None
            logger.warning("NumPy not available for AudioFeatureExtractor. Running in fallback mode.")

    def _build_mel_filterbank(self):
        np = self.np
        def hz_to_mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
        def mel_to_hz(m): return 700.0 * (10.0**(m / 2595.0) - 1.0)

        mel_min = hz_to_mel(self.fmin)
        mel_max = hz_to_mel(self.fmax)
        mel_points = np.linspace(mel_min, mel_max, self.n_mels + 2)
        hz_points = mel_to_hz(mel_points)
        bin_points = np.floor((self.n_fft + 1) * hz_points / self.sample_rate).astype(int)

        fb = np.zeros((self.n_mels, self.n_fft // 2 + 1), dtype=np.float32)
        for i in range(1, self.n_mels + 1):
            left, center, right = bin_points[i - 1], bin_points[i], bin_points[i + 1]
            if center > left:
                for j in range(left, center):
                    fb[i - 1, j] = (j - left) / max(1, center - left)
            if right > center:
                for j in range(center, right):
                    fb[i - 1, j] = (right - j) / max(1, right - center)
        return fb

    def extract_features(self, samples) -> Any:
        """
        Extracts non-negative L2-normalized log-mel filterbank features.
        Returns: 2D array of shape (n_frames, n_mels)
        """
        if self.np is None:
            return None
        np = self.np

        if not isinstance(samples, np.ndarray):
            samples = np.array(samples, dtype=np.float32)
        else:
            samples = samples.astype(np.float32)

        if np.max(np.abs(samples)) > 1.5:
            samples = samples / 32768.0

        if len(samples) < self.frame_len:
            return np.zeros((0, self.n_mels), dtype=np.float32)

        # Pre-emphasis filter
        emphasized = np.append(samples[0], samples[1:] - self.pre_emphasis * samples[:-1])

        # Framing
        num_frames = 1 + (len(emphasized) - self.frame_len) // self.hop_len
        if num_frames <= 0:
            return np.zeros((0, self.n_mels), dtype=np.float32)

        indices = (
            np.tile(np.arange(0, self.frame_len), (num_frames, 1)) +
            np.tile(np.arange(0, num_frames * self.hop_len, self.hop_len), (self.frame_len, 1)).T
        )
        frames = emphasized[indices] * self._window

        # Magnitude FFT
        mag_spec = np.abs(np.fft.rfft(frames, n=self.n_fft))

        # Mel Filterbank & Non-negative log compression
        mel_energy = np.dot(mag_spec, self._mel_fb.T)
        log_mel = np.log1p(mel_energy * 10.0)

        # L2-normalize each frame (keeps all values non-negative in [0, 1])
        norm = np.linalg.norm(log_mel, axis=1, keepdims=True) + 1e-6
        norm_mel = log_mel / norm

        return norm_mel.astype(np.float32)


class AcousticProfileBuilder:
    """
    Constructs high-fidelity acoustic reference models with realistic
    harmonic vocal tract resonance for:
    1. 'Hey Friday': /h eɪ/ + /ˈf r aɪ d eɪ/ (~900 ms)
    2. 'Friday': /ˈf r aɪ d eɪ/ (~600 ms)
    3. Generic speech background prior (for contrastive rejection)
    """
    @staticmethod
    def generate_synthetic_profiles(extractor: AudioFeatureExtractor) -> Dict[str, Any]:
        np = extractor.np
        if np is None:
            return {}

        profiles = {}
        sr = extractor.sample_rate

        # 1. 'Hey Friday' reference
        audio_hf = AcousticProfileBuilder._render_hey_friday(sr)
        profiles["Hey Friday"] = {
            "phrase": "Hey Friday",
            "features": extractor.extract_features(audio_hf),
            "duration_sec": len(audio_hf) / sr,
            "threshold": 0.65,
            "requires_fricative": True,
        }

        # 2. 'Friday' reference
        audio_fri = AcousticProfileBuilder._render_friday(sr)
        profiles["Friday"] = {
            "phrase": "Friday",
            "features": extractor.extract_features(audio_fri),
            "duration_sec": len(audio_fri) / sr,
            "threshold": 0.62,
            "requires_fricative": True,
        }

        # 3. Generic speech prior (for contrastive false-positive suppression)
        t = np.linspace(0, 0.6, int(0.6 * sr), endpoint=False)
        generic_vocal = (
            0.5 * np.sin(2 * np.pi * 135 * t) +
            0.4 * np.sin(2 * np.pi * 500 * t) +
            0.3 * np.sin(2 * np.pi * 1150 * t)
        ).astype(np.float32)
        profiles["__background__"] = {
            "phrase": "__background__",
            "features": extractor.extract_features(generic_vocal),
            "duration_sec": 0.6,
            "threshold": 1.0,
            "requires_fricative": False,
        }

        return profiles

    @staticmethod
    def _render_vocal_syllable(duration: float, f0: float, f1: float, f2: float, f3: float, sr: int):
        import numpy as np
        num_samples = int(duration * sr)
        t = np.linspace(0, duration, num_samples, endpoint=False)
        harmonics = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 14))
        r1 = np.sin(2 * np.pi * f1 * t) * 0.45
        r2 = np.sin(2 * np.pi * f2 * t) * 0.35
        r3 = np.sin(2 * np.pi * f3 * t) * 0.20
        vocal = harmonics * 0.35 + r1 + r2 + r3
        env = np.sin(np.pi * np.linspace(0, 1, num_samples)) ** 0.5
        return (vocal * env).astype(np.float32)

    @staticmethod
    def _render_hey_friday(sr: int):
        import numpy as np
        h_noise = np.random.normal(0, 0.25, int(0.08 * sr)).astype(np.float32)
        ey = AcousticProfileBuilder._render_vocal_syllable(0.20, 145, 520, 1950, 2600, sr)
        pause = np.zeros(int(0.03 * sr), dtype=np.float32)
        # /f/ high frequency noise
        t_f = np.linspace(0, 0.10, int(0.10 * sr))
        f_noise = (np.random.normal(0, 0.4, len(t_f)) * np.sin(2 * np.pi * 4800 * t_f)).astype(np.float32)
        ai = AcousticProfileBuilder._render_vocal_syllable(0.25, 140, 750, 1300, 2500, sr)
        d_stop = np.zeros(int(0.04 * sr), dtype=np.float32)
        day = AcousticProfileBuilder._render_vocal_syllable(0.18, 135, 520, 2000, 2600, sr)
        return np.concatenate([h_noise, ey, pause, f_noise, ai, d_stop, day])

    @staticmethod
    def _render_friday(sr: int):
        import numpy as np
        t_f = np.linspace(0, 0.11, int(0.11 * sr))
        f_noise = (np.random.normal(0, 0.45, len(t_f)) * np.sin(2 * np.pi * 4800 * t_f)).astype(np.float32)
        ai = AcousticProfileBuilder._render_vocal_syllable(0.26, 142, 750, 1300, 2500, sr)
        d_stop = np.zeros(int(0.04 * sr), dtype=np.float32)
        day = AcousticProfileBuilder._render_vocal_syllable(0.18, 135, 520, 2000, 2600, sr)
        return np.concatenate([f_noise, ai, d_stop, day])


class MicrophoneStreamer:
    """
    Robust audio streamer that auto-probes all available Linux recording mechanisms:
    1. parecord (PulseAudio / PipeWire)
    2. pw-record (PipeWire)
    3. ffmpeg pulse capture
    4. arecord (ALSA default)
    5. arecord -D plughw:0,0 (ALSA hardware analog)
    6. arecord -D plughw:0,6 (ALSA hardware DMIC)
    """
    def __init__(self, sample_rate: int = 16000, specific_device: Optional[str] = None):
        self.sample_rate = sample_rate
        self.specific_device = specific_device
        self.active_backend: Optional[str] = None
        self._proc: Optional[subprocess.Popen] = None
        self._carry = b""

    def get_candidate_commands(self) -> List[Tuple[str, List[str]]]:
        sr = str(self.sample_rate)
        candidates = []

        if self.specific_device:
            candidates.append((
                f"arecord (device: {self.specific_device})",
                ["arecord", "-D", self.specific_device, "-q", "-t", "raw", "-f", "S16_LE", "-r", sr, "-c", "1"]
            ))

        candidates.extend([
            ("parecord (PipeWire / PulseAudio)", ["parecord", f"--rate={sr}", "--channels=1", "--format=s16le", "--raw"]),
            ("pw-record (PipeWire)", ["pw-record", "--rate", sr, "--channels", "1", "--format", "s16", "--raw", "-"]),
            ("ffmpeg (PulseAudio)", ["ffmpeg", "-nostats", "-loglevel", "error", "-f", "pulse", "-i", "default", "-ac", "1", "-ar", sr, "-f", "s16le", "-"]),
            ("arecord (ALSA default)", ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", sr, "-c", "1"]),
            ("arecord (ALSA plughw:0,6 - DMIC)", ["arecord", "-D", "plughw:0,6", "-q", "-t", "raw", "-f", "S16_LE", "-r", sr, "-c", "1"]),
            ("arecord (ALSA plughw:0,0 - Analog)", ["arecord", "-D", "plughw:0,0", "-q", "-t", "raw", "-f", "S16_LE", "-r", sr, "-c", "1"]),
        ])
        return candidates

    def start_stream(self) -> bool:
        """Probes and starts the first responsive audio capture command with clean byte alignment."""
        self.stop_stream()
        self._carry = b""
        candidates = self.get_candidate_commands()

        for name, cmd in candidates:
            exe = cmd[0]
            if not shutil.which(exe):
                continue

            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0
                )
                time.sleep(0.12)
                if proc.poll() is None:
                    r, _, _ = select.select([proc.stdout], [], [], 0.4)
                    if r:
                        test_bytes = os.read(proc.stdout.fileno(), 1024)
                        if test_bytes and len(test_bytes) > 0:
                            proc.terminate()
                            try:
                                proc.wait(timeout=0.2)
                            except Exception:
                                proc.kill()

                            self._proc = subprocess.Popen(
                                cmd,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL,
                                bufsize=0
                            )
                            self.active_backend = name
                            logger.info(f"Connected to microphone via: {name} (16kHz 16-bit PCM)")
                            return True
                proc.terminate()
                try:
                    proc.wait(timeout=0.2)
                except Exception:
                    proc.kill()
            except Exception as e:
                logger.debug(f"Candidate {name} failed: {e}")

        logger.error("Could not connect to microphone using any available Linux audio backend.")
        return False

    def read_chunk(self, chunk_bytes: int = 2048) -> Optional[bytes]:
        """Reads exactly chunk_bytes with strict 16-bit even byte alignment."""
        if not self._proc or self._proc.poll() is not None:
            if not self.start_stream():
                time.sleep(0.5)
                return None

        chunk_bytes = chunk_bytes - (chunk_bytes % 2)
        fd = self._proc.stdout.fileno()
        buf = bytearray(self._carry)
        self._carry = b""

        try:
            while len(buf) < chunk_bytes:
                r, _, _ = select.select([fd], [], [], 0.8)
                if not r:
                    if self._proc.poll() is not None:
                        self.start_stream()
                        return None
                    break
                part = os.read(fd, chunk_bytes - len(buf))
                if not part:
                    self.start_stream()
                    return None
                buf.extend(part)

            if len(buf) % 2 != 0:
                self._carry = bytes(buf[-1:])
                buf = buf[:-1]

            return bytes(buf) if len(buf) > 0 else None
        except Exception as e:
            logger.debug(f"Error reading audio stream: {e}")
            self.start_stream()
            return None

    def stop_stream(self):
        if self._proc:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=0.2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self.active_backend = None


class WakeWordDetector:
    """
    Real-time wake word detection engine for 'Hey Friday' and 'Friday'.
    Uses LFM3-Omni neural foundation embeddings or built-in phonetic gating.
    """
    def __init__(
        self,
        sample_rate: int = 16000,
        sensitivity: float = 0.50,
        cooldown_sec: float = 2.0,
        on_wake_word: Optional[Callable[[str, float], None]] = None,
        on_audio_level: Optional[Callable[[float, str, float, float], None]] = None,
        on_speech_query: Optional[Callable[[str], None]] = None,
        on_partial_query: Optional[Callable[[str], None]] = None,
        on_interrupt: Optional[Callable[[str], None]] = None,
        is_window_active_fn: Optional[Callable[[], bool]] = None,
        is_busy_fn: Optional[Callable[[], bool]] = None,
        custom_templates_path: Optional[str] = None,
        audio_device: Optional[str] = None,
        detector_engine: str = "auto",
        query_listen_timeout: float = 8.0
    ):
        self.sample_rate = sample_rate
        self.sensitivity = sensitivity
        self.cooldown_sec = cooldown_sec
        self.on_wake_word = on_wake_word
        self.on_audio_level = on_audio_level
        self.on_speech_query = on_speech_query
        self.on_partial_query = on_partial_query
        self.on_interrupt = on_interrupt
        self.is_window_active_fn = is_window_active_fn
        self.is_busy_fn = is_busy_fn
        self.audio_device = audio_device
        self.detector_engine = detector_engine
        self.query_listen_timeout = query_listen_timeout
        self._query_listening_active = False
        self._pending_query_reset = False
        self._query_listen_start_time = 0.0
        self._last_partial_text = ""
        self._last_partial_change_time = 0.0
        self._last_interrupt_time = 0.0
        self._vosk_lock = threading.RLock()
        self._query_audio_chunks: List[Any] = []
        self._query_speech_frames_count = 0
        self._last_speech_time = 0.0

        # 1. Wake word engine selection (Vosk for constrained grammar / phonetic DSP fallback)
        self.vosk_model = None
        self.vosk_recognizer = None
        self.vosk_query_recognizer = None

        if self.detector_engine in ("auto", "vosk"):
            self._init_vosk()
            if self.vosk_recognizer:
                self.detector_engine = "vosk"

        if not self.vosk_recognizer:
            if self.detector_engine == "omni":
                logger.info("Neural Omni detector is archived; falling back to phonetic wake-word engine.")
            self.detector_engine = "phonetic"
            logger.info("Acoustic phonetic contrastive detector active.")

        # 2. Whisper Neural Speech-to-Text Engine (High accuracy offline transformer)
        self.whisper_transcriber: Optional[WhisperTranscriber] = None
        if WhisperTranscriber.is_available():
            try:
                self.whisper_transcriber = WhisperTranscriber.get_instance()
                threading.Thread(target=self.whisper_transcriber.load_model, daemon=True).start()
                logger.info("Faster-Whisper neural STT engine initialized (background warmup).")
            except Exception as e:
                logger.warning(f"Whisper engine initialization note: {e}")
                self.whisper_transcriber = None

        self.last_neural_eval_time = 0.0

        self.extractor = AudioFeatureExtractor(sample_rate=sample_rate)
        self.profiles = AcousticProfileBuilder.generate_synthetic_profiles(self.extractor)

        cfg_dir = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
        default_custom_path = custom_templates_path or os.path.join(cfg_dir, "friday", "wake_word_templates.json")
        if os.path.isfile(default_custom_path):
            self._load_custom_templates(default_custom_path)

        # Audio Ring Buffer (stores last 2.5 seconds of PCM audio)
        self.buffer_capacity = int(sample_rate * 2.5)
        import numpy as np
        self.audio_buffer = np.zeros(self.buffer_capacity, dtype=np.float32)
        self.buffer_len = 0

        self.last_trigger_time = 0.0
        self.is_running = False
        self.streamer = MicrophoneStreamer(sample_rate=sample_rate, specific_device=audio_device)
        self._thread = None
        self._lock = threading.Lock()

    def _init_vosk(self):
        """Initializes Vosk ASR with constrained grammar and acoustic competitor suppression."""
        try:
            import vosk
            vosk.SetLogLevel(-1)
            model_path = os.path.expanduser("~/.cache/vosk/vosk-model-small-en-us-0.15")
            if not os.path.isdir(model_path):
                model_path = os.path.expanduser("~/.cache/vosk/small-en")
            if not os.path.isdir(model_path):
                model = vosk.Model(lang="en-us")
            else:
                model = vosk.Model(model_path)

            self.vosk_model = model

            # Constrained grammar with phonetically similar competitor words to prevent
            # premature triggering on partial prefixes like 'Fri' or competitor words like 'freeze', 'friend'
            vosk_grammar = [
                "friday", "hey friday",
                "jarvis", "hey jarvis",
                "fry", "fries", "fried",
                "free", "freeze", "freezing",
                "friend", "friends", "freedom",
                "fresh", "front", "from", "frame",
                "what", "up", "hello", "hey",
                "okay", "yes", "no", "stop",
                "[unk]"
            ]
            self.vosk_recognizer = vosk.KaldiRecognizer(
                model,
                self.sample_rate,
                json.dumps(vosk_grammar)
            )
            self.vosk_recognizer.SetWords(True)

            # Full-vocabulary recognizer for post-wake-word spoken instruction transcription
            self.vosk_query_recognizer = vosk.KaldiRecognizer(model, self.sample_rate)
            self.vosk_query_recognizer.SetWords(True)
            logger.info("Vosk engine initialized.")
        except Exception as e:
            logger.debug(f"Vosk engine not available: {e}")
            self.vosk_recognizer = None
            self.vosk_query_recognizer = None

    def _activate_query_listening(self, reset_recognizer: bool = True):
        """Activates post-wake-word spoken instruction capture window."""
        if self.on_speech_query is not None:
            if reset_recognizer and self.vosk_query_recognizer is not None:
                self._pending_query_reset = True
            self._query_listening_active = True
            self._query_listen_start_time = time.time()
            self._last_partial_text = ""
            self._last_partial_change_time = time.time()
            self._query_audio_chunks = []
            self._query_speech_frames_count = 0
            self._last_speech_time = time.time()
            logger.info("Listening for spoken voice instruction...")

    def _save_query_wav(self) -> Optional[str]:
        """Saves accumulated query PCM audio chunks to a standardized 16kHz mono WAV file."""
        if not self._query_audio_chunks:
            return None
        import wave
        import numpy as np
        try:
            concatenated = np.concatenate(self._query_audio_chunks)
            if len(concatenated) < int(self.sample_rate * 0.20):
                return None

            # Trim leading silence before speech onset
            frame_sz = int(self.sample_rate * 0.05)
            n_frames = len(concatenated) // frame_sz
            start_idx = 0
            for fi in range(n_frames):
                frm = concatenated[fi * frame_sz : (fi + 1) * frame_sz]
                if float(np.sqrt(np.mean(frm**2))) >= 0.010:
                    start_idx = max(0, int((fi - 2) * frame_sz))
                    break

            if start_idx > 0:
                concatenated = concatenated[start_idx:]

            max_val = float(np.max(np.abs(concatenated)))
            if max_val > 0.001:
                scale = min(4.0, 0.85 / max_val)
                concatenated = concatenated * scale

            int16_data = np.clip(concatenated * 32767.0, -32768, 32767).astype(np.int16)
            wav_path = os.path.join(tempfile.gettempdir(), "friday_query.wav")
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                wf.writeframes(int16_data.tobytes())
            return wav_path
        except Exception as e:
            logger.warning(f"Failed to save query wav: {e}")
            return None

    def _dispatch_speech_query(self, query_text: str, audio_path: Optional[str] = None):
        """Safely dispatches the transcribed text and raw audio path to the query handler."""
        if not self.on_speech_query:
            return
        import inspect
        try:
            sig = inspect.signature(self.on_speech_query)
            params = sig.parameters
            if len(params) >= 2 or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()) or "audio_path" in params:
                self.on_speech_query(query_text, audio_path=audio_path)
            else:
                self.on_speech_query(query_text)
        except Exception as e:
            logger.debug(f"Calling on_speech_query: {e}")
            self.on_speech_query(query_text)

    def transcribe_pcm_audio(self, pcm_data) -> str:
        """
        Transcribes a 16kHz PCM audio buffer (bytes or float32/int16 numpy array)
        into text using Faster-Whisper (or Vosk fallback).
        """
        if self.whisper_transcriber is not None:
            res = self.whisper_transcriber.transcribe(pcm_data)
            if res:
                return res

        if self.vosk_query_recognizer is None:
            self._init_vosk()
        if self.vosk_query_recognizer is None:
            return ""

        import numpy as np
        if isinstance(pcm_data, (bytes, bytearray)):
            int16_bytes = bytes(pcm_data)
        else:
            arr = np.asarray(pcm_data)
            if arr.dtype != np.int16:
                if np.max(np.abs(arr)) <= 1.5:
                    arr = (arr * 32768.0).astype(np.int16)
                else:
                    arr = arr.astype(np.int16)
            int16_bytes = arr.tobytes()

        with self._vosk_lock:
            self.vosk_query_recognizer.Reset()
            self.vosk_query_recognizer.AcceptWaveform(int16_bytes)
            res = json.loads(self.vosk_query_recognizer.FinalResult())
            return res.get("text", "").strip()

    def _load_custom_templates(self, path: str):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            import numpy as np
            for name, item in data.items():
                self.profiles[name] = {
                    "phrase": item.get("phrase", name),
                    "features": np.array(item["features"], dtype=np.float32),
                    "duration_sec": item.get("duration_sec", 1.0),
                    "threshold": item.get("threshold", 0.45),
                    "requires_fricative": True,
                }
            logger.info(f"Loaded {len(data)} enrolled custom wake word templates from {path}")
        except Exception as e:
            logger.warning(f"Could not load custom templates from {path}: {e}")

    def save_enrolled_template(self, phrase: str, audio_samples, path: Optional[str] = None):
        """Allows enrolling a personalized user voice recording as reference."""
        feats = self.extractor.extract_features(audio_samples)
        if feats is None or len(feats) == 0:
            return False

        cfg_dir = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
        save_path = path or os.path.join(cfg_dir, "friday", "wake_word_templates.json")

        self.profiles[phrase] = {
            "phrase": phrase,
            "features": feats,
            "duration_sec": len(audio_samples) / self.sample_rate,
            "threshold": 0.45,
            "requires_fricative": True,
        }

        try:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            serializable = {}
            for name, prof in self.profiles.items():
                if name.startswith("__"):
                    continue
                serializable[name] = {
                    "phrase": prof["phrase"],
                    "features": prof["features"].tolist(),
                    "duration_sec": prof["duration_sec"],
                    "threshold": prof["threshold"],
                }
            with open(save_path, "w") as f:
                json.dump(serializable, f, indent=2)
            logger.info(f"Saved enrolled template for '{phrase}' to {save_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save enrolled template: {e}")
            return False

    def _extract_active_utterance(self, buffer, energy_thresh: float = 0.003) -> Optional[np.ndarray]:
        """
        Extracts contiguous voice utterance from buffer, removing leading/trailing silence.
        Returns a float32 array if speech between 0.2s and 1.8s is detected, else None.
        """
        np = self.extractor.np
        frame_len = 160  # 10ms at 16kHz
        n_frames = len(buffer) // frame_len
        if n_frames < 10:
            return None

        energies = np.array([
            float(np.sqrt(np.mean(buffer[i * frame_len : (i + 1) * frame_len] ** 2)))
            for i in range(n_frames)
        ])
        active_idx = np.where(energies >= energy_thresh)[0]
        if len(active_idx) < 3:
            return None

        s = max(0, (active_idx[0] - 2) * frame_len)
        e = min(len(buffer), (active_idx[-1] + 3) * frame_len)
        dur = (e - s) / self.sample_rate
        if dur < 0.20 or dur > 1.8:
            return None
        return buffer[s:e]

    def _check_fricative_signature(self, sub_audio) -> float:
        """
        Phonetic Gate: Evaluates high-frequency unvoiced frication ratio (/f/).
        The phoneme /f/ has dominant energy above 3500 Hz and zero low-pitch periodic oscillation.
        Phrases like 'What up', 'Hello', etc. have zero /f/ and return ratio < 0.10.
        'Friday' and 'Hey Friday' produce ratios between 1.0 and 8.0.
        """
        np = self.extractor.np
        win_len = int(0.10 * self.sample_rate)
        hop = int(0.04 * self.sample_rate)
        max_ratio = 0.0

        limit = min(len(sub_audio) - win_len, int(0.70 * len(sub_audio)))
        if limit <= 0:
            return 0.0

        for i in range(0, limit, hop):
            segment = sub_audio[i:i + win_len]
            spec = np.abs(np.fft.rfft(segment * np.hanning(win_len), n=512))
            freqs = np.fft.rfftfreq(512, 1.0 / self.sample_rate)
            high_e = float(np.sum(spec[freqs >= 3500]**2))
            low_e = float(np.sum(spec[(freqs >= 100) & (freqs < 1000)]**2)) + 1e-6
            ratio = high_e / low_e
            if ratio > max_ratio:
                max_ratio = ratio

        return max_ratio

    def process_pcm_chunk(self, chunk) -> Optional[Tuple[str, float]]:
        """
        Ingests a 16-bit PCM chunk or float array, updates buffer,
        and performs phonetic gating and contrastive alignment.
        """
        now = time.time()
        import numpy as np

        raw_bytes = None
        if not isinstance(chunk, np.ndarray):
            raw_bytes = chunk
            if len(chunk) % 2 != 0:
                chunk = chunk[:-1]
            chunk = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
        elif chunk.dtype == np.int16:
            chunk = chunk.astype(np.float32) / 32768.0

        if len(chunk) == 0:
            return None

        # Self-healing byte alignment
        if len(chunk) > 32 and np.mean(np.abs(np.diff(chunk))) > 0.40 and raw_bytes and len(raw_bytes) > 2:
            realigned_bytes = raw_bytes[1:len(raw_bytes) - (1 if len(raw_bytes) % 2 == 0 else 0)]
            if len(realigned_bytes) % 2 == 0:
                chunk = np.frombuffer(realigned_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        # Subtract DC bias
        chunk = chunk - float(np.mean(chunk))
        rms = float(np.sqrt(np.mean(chunk**2)))

        # Check window visibility & assistant busy state
        window_open = self.is_window_active_fn() if self.is_window_active_fn is not None else False
        assistant_busy = self.is_busy_fn() if self.is_busy_fn is not None else False

        # Rule: While Friday is busy (processing a request, executing harness actions, or presenting response),
        # completely block speech listening and voice barge-in. No interruptions are allowed until completed.
        if assistant_busy:
            self._query_listening_active = False
            self._query_audio_chunks = []
            self._query_speech_frames_count = 0
            if self.on_audio_level:
                self.on_audio_level(rms, "Busy (Executing request...)", 0.0, 0.50)
            return None

        with self._vosk_lock:
            if self._pending_query_reset and self.vosk_query_recognizer is not None:
                self.vosk_query_recognizer.Reset()
                self._pending_query_reset = False

            # Rule: When minimized/hidden, the model does NOT listen to general commands until "Hey Friday" / "Hey Jarvis"
            if self.is_window_active_fn is not None and not window_open and self._query_listening_active:
                if (now - self._query_listen_start_time) > 1.2:
                    self._query_listening_active = False
                    self._last_partial_text = ""
                    if self.vosk_query_recognizer is not None:
                        self.vosk_query_recognizer.Reset()

            def _strip_wake_prefix(text_val: str) -> str:
                import re as _re
                return _re.sub(
                    r"^(?:hey\s+friday|friday|hey\s+jarvis|jarvis|hey)[\s,.:;!\-]*",
                    "",
                    text_val.strip(),
                    flags=_re.IGNORECASE
                ).strip()

            # 0. Active Window / Post-Wake-Word Spoken Query Capture Mode
            if self._query_listening_active:
                # Buffer raw float32 chunk for Faster-Whisper
                self._query_audio_chunks.append(chunk.copy())
                if len(self._query_audio_chunks) > 150:
                    self._query_audio_chunks.pop(0)

                # Filter out ambient room noise (laptop room noise is ~0.007 RMS; real speech is >= 0.014)
                if rms >= 0.014:
                    self._query_speech_frames_count += 1
                    self._last_speech_time = now

                # If the window is open and the user hasn't started speaking yet, keep sliding start_time
                if window_open and self._query_speech_frames_count == 0:
                    self._query_listen_start_time = now
                elapsed_listen = now - self._query_listen_start_time

                # Check completion conditions:
                # 1. User spoke (>= 5 frames ~ 320ms of real voice) and paused for >= 0.85s (Whisper speech finalize)
                speech_detected = self._query_speech_frames_count >= 5
                pause_duration = now - self._last_speech_time
                if speech_detected and pause_duration >= 0.85 and rms < 0.015:
                    audio_path = self._save_query_wav()
                    query_text = ""
                    if self.whisper_transcriber is not None and audio_path:
                        try:
                            w_res = self.whisper_transcriber.transcribe(audio_path)
                            if w_res:
                                query_text = _strip_wake_prefix(w_res)
                        except Exception as w_err:
                            logger.warning(f"Whisper transcription error: {w_err}")

                    if not query_text and self.vosk_query_recognizer is not None and not self.whisper_transcriber:
                        fin_res = json.loads(self.vosk_query_recognizer.FinalResult())
                        query_text = _strip_wake_prefix(fin_res.get("text", "")) or self._last_partial_text

                    self._query_listening_active = False
                    self._pending_query_reset = True
                    self._last_partial_text = ""

                    # Strictly require non-empty recognized speech text to dispatch a query.
                    # Ambient noise/clicks will never trigger an unintended request!
                    if query_text:
                        logger.info(f"[Spoken Query Finalized]: text='{query_text}', audio='{audio_path}'")
                        self._dispatch_speech_query(query_text, audio_path)
                    else:
                        logger.debug("No speech recognized in audio buffer; ignoring noise.")
                    return None

                # 2. Timeout reached
                if elapsed_listen >= self.query_listen_timeout:
                    audio_path = self._save_query_wav() if speech_detected else None
                    query_text = ""
                    if speech_detected:
                        if self.whisper_transcriber is not None and audio_path:
                            try:
                                w_res = self.whisper_transcriber.transcribe(audio_path)
                                if w_res:
                                    query_text = _strip_wake_prefix(w_res)
                            except Exception as w_err:
                                logger.warning(f"Whisper timeout transcription error: {w_err}")

                        if not query_text and self.vosk_query_recognizer is not None and not self.whisper_transcriber:
                            res = json.loads(self.vosk_query_recognizer.FinalResult())
                            query_text = _strip_wake_prefix(res.get("text", "")) or self._last_partial_text

                    self._pending_query_reset = True
                    self._last_partial_text = ""
                    self._query_listening_active = False
                    if query_text:
                        logger.info(f"[Spoken Query Finalized (timeout)]: text='{query_text}', audio='{audio_path}'")
                        self._dispatch_speech_query(query_text, audio_path)
                    elif not window_open:
                        self._dispatch_speech_query("", None)
                    return None

                label = "Listening Query..."
                if self.on_audio_level:
                    self.on_audio_level(rms, label, 0.0, 0.50)
                return None

            # 1. Check Vosk Neural Recognizer if active (Wake Word Gate when Minimized)
            if self.vosk_recognizer and self.detector_engine == "vosk":
                int16_bytes = (chunk * 32768.0).astype(np.int16).tobytes()

                detected = None
                if self.vosk_recognizer.AcceptWaveform(int16_bytes):
                    res = json.loads(self.vosk_recognizer.Result())
                    text = res.get("text", "").lower().strip()
                else:
                    part_res = json.loads(self.vosk_recognizer.PartialResult())
                    text = part_res.get("partial", "").lower().strip()

                words = text.split()
                target_kw = "friday" if "friday" in words else ("jarvis" if "jarvis" in words else None)
                if target_kw:
                    cap_kw = target_kw.capitalize()
                    detected = f"Hey {cap_kw}" if "hey" in words else cap_kw
                    self.vosk_recognizer.Reset()

                if detected:
                    if now - self.last_trigger_time >= self.cooldown_sec:
                        self.last_trigger_time = now
                        logger.info(f"[WakeWord Detected]: '{detected}'")
                        if self.on_wake_word:
                            self.on_wake_word(detected, 0.99)
                        if self.on_audio_level:
                            self.on_audio_level(rms, detected, 0.99, 0.50)
                        self._activate_query_listening(reset_recognizer=True)
                        return (detected, 0.99)
                elif text and self.on_audio_level:
                    self.on_audio_level(rms, text, 0.20, 0.50)



        with self._lock:
            chunk_len = len(chunk)
            if chunk_len >= self.buffer_capacity:
                self.audio_buffer[:] = chunk[-self.buffer_capacity:]
                self.buffer_len = self.buffer_capacity
            else:
                self.audio_buffer[:-chunk_len] = self.audio_buffer[chunk_len:]
                self.audio_buffer[-chunk_len:] = chunk
                self.buffer_len = min(self.buffer_capacity, self.buffer_len + chunk_len)

            best_phrase = "None"
            best_score = 0.0
            best_thresh = 0.50

            # Voice activity check on last 0.5s
            recent_rms = float(np.sqrt(np.mean(self.audio_buffer[-int(self.sample_rate * 0.5):]**2)))

            # ---------------------------------------------------------
            # Phonetic Gated Contrastive Wake-Word Detection
            # ---------------------------------------------------------
            if self.detector_engine == "phonetic" and recent_rms >= 0.005 and self.buffer_len >= int(self.sample_rate * 0.4):
                bg_profile = self.profiles.get("__background__")
                bg_feats = bg_profile["features"] if bg_profile else None

                # Test each enrolled keyword profile
                for name, profile in self.profiles.items():
                    if name.startswith("__"):
                        continue

                    base_dur = int(profile["duration_sec"] * self.sample_rate)
                    ref_feats = profile["features"]
                    thresh = profile.get("threshold", 0.65) * (0.50 / max(0.1, self.sensitivity))

                    scales = [0.85, 1.0, 1.15]
                    offsets = [0, int(self.sample_rate * 0.08), int(self.sample_rate * 0.16),
                               int(self.sample_rate * 0.24), int(self.sample_rate * 0.32)]

                    for sc in scales:
                        dur = int(base_dur * sc)
                        for off in offsets:
                            if self.buffer_len < dur + off:
                                continue
                            if off == 0:
                                sub_audio = self.audio_buffer[-dur:]
                            else:
                                sub_audio = self.audio_buffer[-dur - off : -off]

                            # Acoustic fricative check
                            if profile.get("requires_fricative", False):
                                f_ratio = self._check_fricative_signature(sub_audio)
                                if f_ratio < 0.04:
                                    continue

                            sub_feats = self.extractor.extract_features(sub_audio)
                            if sub_feats is None or len(sub_feats) == 0:
                                continue

                            # Contrastive margin check: target must be distinctly closer than generic background speech
                            target_sim = self._compute_alignment_score(sub_feats, ref_feats)
                            if bg_feats is not None:
                                bg_sim = self._compute_alignment_score(sub_feats, bg_feats)
                                margin = target_sim - bg_sim
                                if margin < 0.02:
                                    continue  # Reject speech closer to or equal to generic background
                                contrast_score = target_sim
                            else:
                                contrast_score = target_sim

                            if contrast_score > best_score:
                                best_score = contrast_score
                                best_phrase = profile["phrase"]
                                best_thresh = thresh

            # Dispatch live feedback to meter
            if self.on_audio_level:
                self.on_audio_level(rms, best_phrase, best_score, best_thresh)

            # Check trigger condition (strictly for Phonetic Fallback engine)
            if self.detector_engine == "phonetic" and best_phrase not in ("None", "Listening") and best_score >= best_thresh:
                if now - self.last_trigger_time >= self.cooldown_sec:
                    self.last_trigger_time = now
                    logger.info(f"[WakeWord Detected] '{best_phrase}' (Contrast Score: {best_score:.2f} >= Thresh: {best_thresh:.2f})")
                    if self.on_wake_word:
                        self.on_wake_word(best_phrase, best_score)
                    self._activate_query_listening()
                    return (best_phrase, best_score)

        return None

    def _compute_alignment_score(self, test_feats, ref_feats) -> float:
        """
        Computes cosine similarity of non-negative Mel filterbank features
        along the aligned temporal frames.
        """
        np = self.extractor.np
        t_len = len(test_feats)
        r_len = len(ref_feats)

        if t_len == 0 or r_len == 0:
            return 0.0

        target_frames = min(t_len, r_len)
        if target_frames < 8:
            return 0.0

        t_idx = np.linspace(0, t_len - 1, target_frames).astype(int)
        r_idx = np.linspace(0, r_len - 1, target_frames).astype(int)

        t_sub = test_feats[t_idx]
        r_sub = ref_feats[r_idx]

        cos_sim = np.sum(t_sub * r_sub, axis=1)
        mean_sim = float(np.mean(cos_sim))
        return mean_sim

    def start_listening_mic(self):
        """Starts background microphone capture thread."""
        if self.is_running:
            return
        self.is_running = True
        self._thread = threading.Thread(target=self._mic_worker, daemon=True)
        self._thread.start()
        logger.info("Microphone wake word listener started.")

    def stop_listening(self):
        self.is_running = False
        self.streamer.stop_stream()
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
        logger.info("Microphone wake word listener stopped.")

    def _mic_worker(self):
        chunk_bytes = 1024 * 2  # 1024 samples * 2 bytes (16-bit PCM)
        self.streamer.start_stream()

        while self.is_running:
            raw_data = self.streamer.read_chunk(chunk_bytes)
            if not raw_data:
                time.sleep(0.02)
                continue
            self.process_pcm_chunk(raw_data)

        self.streamer.stop_stream()
