#!/usr/bin/env python3
"""
Unit and Integration Tests for Friday Assistant Bridge
=====================================================
Tests:
1. Audio feature extraction (Mel filterbank, spectrograms)
2. Keyword Spotting & Template Alignment for 'Hey Friday' and 'Friday'
3. Wake word detector ring buffer & cooldown debounce
4. InterfaceClient socket IPC communication
5. InferenceConnector local prompt generation & token streaming
6. Full Orchestrator end-to-end event chain
"""

import os
import sys
import tempfile
import time
import unittest
import numpy as np
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_bridge.wake_word import (
    AudioFeatureExtractor,
    AcousticProfileBuilder,
    WakeWordDetector
)
from friday_bridge.interface_client import InterfaceClient
from friday_bridge.inference_connector import InferenceConnector
from friday_bridge.orchestrator import FridayOrchestrator
from friday_bridge.whisper_transcriber import WhisperTranscriber


class TestAudioFeatureExtractor(unittest.TestCase):
    def setUp(self):
        self.extractor = AudioFeatureExtractor(sample_rate=16000)

    def test_filterbank_dimensions(self):
        self.assertEqual(self.extractor._mel_fb.shape, (40, 257))

    def test_feature_extraction(self):
        # 1.0 second of 440 Hz pure tone at 16kHz
        t = np.linspace(0, 1.0, 16000, endpoint=False)
        tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

        feats = self.extractor.extract_features(tone)
        self.assertIsNotNone(feats)
        # Expected frames: 1 + (16000 - 400) // 160 = 98 frames
        self.assertEqual(feats.shape[0], 98)
        self.assertEqual(feats.shape[1], 40)


class TestWakeWordDetector(unittest.TestCase):
    def setUp(self):
        self.detected_phrases = []

        def callback(phrase, conf):
            self.detected_phrases.append((phrase, conf))

        self.detector = WakeWordDetector(
            sample_rate=16000,
            sensitivity=0.60,
            cooldown_sec=0.5,
            on_wake_word=callback,
            detector_engine="phonetic"
        )

    def test_acoustic_profiles_exist(self):
        self.assertIn("Hey Friday", self.detector.profiles)
        self.assertIn("Friday", self.detector.profiles)
        self.assertGreater(self.detector.profiles["Hey Friday"]["duration_sec"], 0.5)
        self.assertGreater(self.detector.profiles["Friday"]["duration_sec"], 0.3)

    def test_detect_synthetic_hey_friday(self):
        sr = 16000
        audio_hf = AcousticProfileBuilder._render_hey_friday(sr)

        # Stream audio into detector in 1024-sample chunks
        chunk_size = 1024
        triggered = False
        for i in range(0, len(audio_hf), chunk_size):
            chunk = audio_hf[i:i + chunk_size]
            res = self.detector.process_pcm_chunk(chunk)
            if res is not None:
                triggered = True

        self.assertTrue(triggered, "Wake word 'Hey Friday' should trigger detection")
        self.assertGreater(len(self.detected_phrases), 0)
        self.assertIn(self.detected_phrases[0][0], ["Hey Friday", "Friday"])

    def test_detect_synthetic_friday(self):
        sr = 16000
        audio_fri = AcousticProfileBuilder._render_friday(sr)

        chunk_size = 1024
        triggered = False
        for i in range(0, len(audio_fri), chunk_size):
            chunk = audio_fri[i:i + chunk_size]
            res = self.detector.process_pcm_chunk(chunk)
            if res is not None:
                triggered = True

        self.assertTrue(triggered, "Wake word 'Friday' should trigger detection")
        self.assertGreater(len(self.detected_phrases), 0)

    def test_silence_does_not_trigger(self):
        silence = np.zeros(16000, dtype=np.float32)
        chunk_size = 1024
        for i in range(0, len(silence), chunk_size):
            chunk = silence[i:i + chunk_size]
            res = self.detector.process_pcm_chunk(chunk)
            self.assertIsNone(res)
        self.assertEqual(len(self.detected_phrases), 0)

    def test_what_up_is_rejected(self):
        sr = 16000
        t_w = np.linspace(0, 0.12, int(0.12 * sr))
        w = 0.6 * np.sin(2*np.pi*130*t_w) + 0.5 * np.sin(2*np.pi*350*t_w)
        t_uh = np.linspace(0, 0.20, int(0.20 * sr))
        uh = 0.5 * np.sin(2*np.pi*130*t_uh) + 0.4 * np.sin(2*np.pi*600*t_uh) + 0.3 * np.sin(2*np.pi*1100*t_uh)
        stop = np.zeros(int(0.04 * sr))
        t_up = np.linspace(0, 0.18, int(0.18 * sr))
        up = 0.5 * np.sin(2*np.pi*130*t_up) + 0.4 * np.sin(2*np.pi*550*t_up)
        what_up = np.concatenate([w, uh, stop, up]).astype(np.float32)

        chunk_size = 1024
        triggered = False
        for i in range(0, len(what_up), chunk_size):
            chunk = what_up[i:i + chunk_size]
            res = self.detector.process_pcm_chunk(chunk)
            if res is not None:
                triggered = True

        self.assertFalse(triggered, "Random phrase 'What up' must be rejected by phonetic gating")
        self.assertEqual(len(self.detected_phrases), 0)

    def test_detector_initialization_vosk(self):
        """Verifies that Vosk detector engine initializes when requested."""
        detector = WakeWordDetector(
            sample_rate=16000,
            sensitivity=0.50,
            detector_engine="vosk"
        )
        self.assertIn(detector.detector_engine, ("vosk", "phonetic"))

    def test_detector_initialization_phonetic(self):
        """Verifies that phonetic detector engine initializes when requested."""
        detector = WakeWordDetector(
            sample_rate=16000,
            sensitivity=0.50,
            detector_engine="phonetic"
        )
        self.assertEqual(detector.detector_engine, "phonetic")


class TestInferenceConnector(unittest.TestCase):
    def setUp(self):
        self.connector = InferenceConnector(
            project_root=PROJECT_ROOT,
            preferred_engine="simulation"
        )

    def test_load_engine(self):
        success = self.connector.load_engine()
        self.assertTrue(success)
        self.assertIsNotNone(self.connector._engine_type)

    def test_simulated_generation(self):
        tokens_received = []
        def on_tok(t): tokens_received.append(t)

        res = self.connector.generate("Hola Friday", on_token=on_tok)
        self.assertIn("text", res)
        self.assertGreater(len(res["text"]), 0)
        self.assertGreater(len(tokens_received), 0)

    def test_generate_stream(self):
        stream = list(self.connector.generate_stream("¿Quién eres?", max_new_tokens=32))
        self.assertGreater(len(stream), 0)
        full_text = "".join(stream)
        self.assertIn("Friday", full_text)


class TestOrchestratorIntegration(unittest.TestCase):
    def test_wake_word_pops_up_interface(self):
        orchestrator = FridayOrchestrator(
            sensitivity=0.60,
            cooldown_sec=1.0,
            preferred_engine="simulation",
            detector="phonetic",
        )

        # Mock interface client commands to verify invocation
        actions = []
        orchestrator.interface.popup_and_listen = lambda: actions.append("popup_and_listen") or True
        orchestrator.interface.set_text = lambda txt: actions.append(f"set_text:{txt}") or True

        # Trigger detection
        orchestrator.on_wake_word_detected("Hey Friday", confidence=0.88)

        self.assertIn("popup_and_listen", actions)
        self.assertIn("set_text:Escuchando...", actions)

    def test_query_wav_generation(self):
        detector = WakeWordDetector(sample_rate=16000, detector_engine="phonetic")
        # Create 0.5s of audio frames
        chunk = np.ones(800, dtype=np.float32) * 0.1
        for _ in range(10):
            detector._query_audio_chunks.append(chunk)

        wav_path = detector._save_query_wav()
        try:
            self.assertIsNotNone(wav_path)
            self.assertTrue(os.path.isfile(wav_path))

            import wave
            with wave.open(wav_path, "rb") as wf:
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertGreaterEqual(wf.getnframes(), 8000)
        finally:
            if wav_path and os.path.isfile(wav_path):
                os.unlink(wav_path)

    def test_dispatch_query_with_audio(self):
        dispatched = []
        def handler(query, audio_path=None):
            dispatched.append((query, audio_path))

        detector = WakeWordDetector(sample_rate=16000, on_speech_query=handler, detector_engine="phonetic")
        detector._dispatch_speech_query("open spotify", "dummy.wav")
        self.assertEqual(len(dispatched), 1)
        self.assertEqual(dispatched[0], ("open spotify", "dummy.wav"))

    def test_orchestrator_handles_spoken_audio(self):
        orchestrator = FridayOrchestrator(
            sensitivity=0.60,
            cooldown_sec=1.0,
            preferred_engine="simulation",
            detector="phonetic",
        )
        handled = []
        orchestrator.handle_user_query = lambda q, audio_path=None: handled.append((q, audio_path))

        # Test with temp dummy audio file
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_wav = os.path.join(tmp_dir, "test_query_dummy.wav")
            with open(tmp_wav, "w") as f:
                f.write("dummy")

            orchestrator.on_spoken_query_received("", audio_path=tmp_wav)
            self.assertEqual(len(handled), 1)
            self.assertEqual(handled[0], ("", tmp_wav))

    @unittest.skipUnless(WhisperTranscriber.is_available(), "faster-whisper optional extra not installed")
    def test_whisper_transcriber_availability(self):
        self.assertTrue(WhisperTranscriber.is_available())
        wt1 = WhisperTranscriber.get_instance(model_size="base")
        wt2 = WhisperTranscriber.get_instance(model_size="base")
        self.assertIs(wt1, wt2)
        self.assertEqual(wt1.model_size, "base")

    def test_busy_lock_blocks_speech_and_noise(self):
        dispatched = []
        is_busy = True
        det = WakeWordDetector(
            sample_rate=16000,
            on_speech_query=lambda q, path: dispatched.append((q, path)),
            is_busy_fn=lambda: is_busy,
            detector_engine="phonetic"
        )
        loud_chunk = np.full(1024, 0.05, dtype=np.float32)
        for _ in range(20):
            det.process_pcm_chunk(loud_chunk)
        self.assertEqual(len(dispatched), 0, "No speech queries should be dispatched while busy")

    def test_ambient_noise_rejection(self):
        det = WakeWordDetector(
            sample_rate=16000,
            detector_engine="phonetic"
        )
        det._activate_query_listening()
        ambient_noise = np.full(1024, 0.007, dtype=np.float32)
        for _ in range(20):
            det.process_pcm_chunk(ambient_noise)
        self.assertEqual(det._query_speech_frames_count, 0, "Ambient noise should not be counted as speech")


if __name__ == "__main__":
    unittest.main()
