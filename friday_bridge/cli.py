#!/usr/bin/env python3
"""
Friday Bridge CLI & Daemon
==========================
Command-line utility to run, test, and control the Friday Interface-Inference Bridge.

Examples:
  python3 bridge.py --listen
  python3 bridge.py --enroll "Hey Friday"
  python3 bridge.py --enroll "Friday"
  python3 bridge.py --test-mic
  python3 bridge.py --trigger "Hey Friday"
"""

import sys
import os
import time
import argparse
import logging
from pathlib import Path

# Ensure project root is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_bridge.wake_word import WakeWordDetector, MicrophoneStreamer
from friday_bridge.interface_client import InterfaceClient
from friday_bridge.inference_connector import InferenceConnector
from friday_bridge.orchestrator import FridayOrchestrator
from friday_harness import FridayComputer


def setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )
    # Suppress verbose third-party network & inference loggers
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "transformers", "faster_whisper", "ctranslate2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def test_microphone_diagnostic(audio_device: str = None):
    print("\n" + "=" * 65)
    print("         Friday Microphone & Audio Input Diagnostic")
    print("=" * 65)

    streamer = MicrophoneStreamer(sample_rate=16000, specific_device=audio_device)
    candidates = streamer.get_candidate_commands()

    print("Probing available Linux recording mechanisms...")
    for name, cmd in candidates:
        import shutil
        installed = shutil.which(cmd[0]) is not None
        print(f"  * {name:<36}: {'[Found Binary]' if installed else '[Not Installed]'}")

    print("\nAttempting connection to live stream...")
    success = streamer.start_stream()
    if not success:
        print("\n[ERROR] Could not connect to any audio backend.")
        print("Tip: Ensure PipeWire or PulseAudio is running, or check ALSA recording permissions.")
        return

    print(f"[OK] Successfully connected to microphone via: {streamer.active_backend}")
    print("\n[LIVE VU METER - SPEAK INTO YOUR MICROPHONE NOW] (Press Ctrl+C to stop):")
    print("-" * 65)

    import numpy as np
    try:
        max_seen = 0.0
        while True:
            chunk = streamer.read_chunk(1024 * 2)
            if chunk:
                raw_bytes = chunk
                if len(chunk) % 2 != 0:
                    chunk = chunk[:-1]
                samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0

                # Self-healing byte alignment
                if len(samples) > 32 and np.mean(np.abs(np.diff(samples))) > 0.40 and len(raw_bytes) > 2:
                    realigned = raw_bytes[1:len(raw_bytes) - (1 if len(raw_bytes) % 2 == 0 else 0)]
                    if len(realigned) % 2 == 0:
                        samples = np.frombuffer(realigned, dtype=np.int16).astype(np.float32) / 32768.0

                # Center DC bias
                samples = samples - float(np.mean(samples))
                rms = float(np.sqrt(np.mean(samples**2)))
                max_seen = max(max_seen, rms)

                bars = int(min(1.0, rms * 15.0) * 20)
                meter = "#" * bars + "-" * (20 - bars)
                status = "[SPEAKING] " if rms >= 0.003 else "[QUIET]    "
                sys.stdout.write(f"\r{status} [{meter}] RMS: {rms:.4f} (Peak: {max_seen:.4f})  ")
                sys.stdout.flush()
            time.sleep(0.04)
    except KeyboardInterrupt:
        print("\n\nDiagnostic complete.")
    finally:
        streamer.stop_stream()


def enroll_phrase_interactive(phrase: str, audio_device: str = None):
    print("\n" + "=" * 65)
    print(f"       Enroll Custom Voice Template: '{phrase}'")
    print("=" * 65)
    print(f"This will record your actual voice saying '{phrase}' to create a")
    print("high-accuracy acoustic profile personalized for your vocal pitch & accent.\n")

    for i in range(3, 0, -1):
        print(f"Starting in {i}...", end="\r", flush=True)
        time.sleep(1.0)

    streamer = MicrophoneStreamer(sample_rate=16000, specific_device=audio_device)
    if not streamer.start_stream():
        print("\n[ERROR] Cannot connect to microphone for recording.")
        return

    print(f"\n[RECORDING NOW] Say '{phrase}' clearly...")
    import numpy as np
    recorded_chunks = []
    target_samples = int(16000 * 2.0)
    samples_collected = 0

    while samples_collected < target_samples:
        chunk = streamer.read_chunk(1024 * 2)
        if chunk:
            recorded_chunks.append(chunk)
            samples_collected += len(chunk) // 2
        time.sleep(0.02)

    streamer.stop_stream()
    full_audio = np.frombuffer(b"".join(recorded_chunks), dtype=np.int16).astype(np.float32) / 32768.0

    # Automatic silence trimming
    window_size = 160  # 10ms
    energies = [float(np.sqrt(np.mean(full_audio[i:i+window_size]**2))) for i in range(0, len(full_audio) - window_size, window_size)]
    active = [i for i, e in enumerate(energies) if e > 0.004]

    if not active:
        print("[WARNING] No clear voice detected (audio too quiet). Please speak louder and retry.")
        return

    start_sample = max(0, active[0] * window_size - 1600)
    end_sample = min(len(full_audio), (active[-1] + 1) * window_size + 1600)
    trimmed_audio = full_audio[start_sample:end_sample]

    dur = len(trimmed_audio) / 16000
    print(f"[OK] Detected voice utterance: {dur:.2f} seconds")

    detector = WakeWordDetector(sample_rate=16000, detector_engine="auto")
    cfg_dir = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    save_path = os.path.join(cfg_dir, "friday", "wake_word_templates.json")
    if detector.save_enrolled_template(phrase, trimmed_audio, save_path):
        print(f"[OK] Successfully enrolled '{phrase}'!")
        print(f"   * Phonetic Profile   : {save_path}")
        print("\nNow run 'python3 bridge.py --listen' and Friday will recognize your voice.")
    else:
        print("[ERROR] Failed to enroll template.")


def main():
    parser = argparse.ArgumentParser(description="Friday Interface <-> Inference Bridge")
    parser.add_argument("--listen", action="store_true", help="Start listening to microphone for 'Hey Friday' / 'Friday'")
    parser.add_argument("--test-mic", action="store_true", help="Test microphone input and display live VU audio meter")
    parser.add_argument("--enroll", choices=["Hey Friday", "Friday"], default=None, help="Record your voice to enroll personalized acoustic profile")
    parser.add_argument("--trigger", choices=["Hey Friday", "Friday"], default=None, help="Simulate wake word trigger to pop up interface")
    parser.add_argument("--prompt", "--query", dest="prompt", type=str, default=None, help="Submit prompt to local inference and update interface")
    parser.add_argument("--status", action="store_true", help="Check connectivity status of interface and inference engines")
    parser.add_argument("--show", action="store_true", help="Pop up the assistant window")
    parser.add_argument("--hide", action="store_true", help="Hide the assistant window")
    parser.add_argument("--toggle", action="store_true", help="Toggle assistant window visibility")
    parser.add_argument("--device", type=str, default=None, help="Specify audio device name (e.g. default or pulse)")
    parser.add_argument("--detector", choices=["auto", "vosk", "phonetic"], default="auto", help="Wake word detection engine (default: auto; uses Vosk if available, else phonetic DSP)")
    parser.add_argument("--sensitivity", type=float, default=0.50, help="Wake word detector sensitivity (default: 0.50; higher = triggers more easily)")
    parser.add_argument("--no-meter", action="store_true", help="Disable the live ASCII VU meter in console")
    parser.add_argument("--engine", choices=["auto", "llamacpp", "simulation"], default="auto", help="Inference engine backend")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose debug logging")

    args = parser.parse_args()
    setup_logging(args.verbose)

    # 1. Microphone Diagnostic
    if args.test_mic:
        test_microphone_diagnostic(audio_device=args.device)
        sys.exit(0)

    # 2. Custom Voice Enrollment
    if args.enroll:
        enroll_phrase_interactive(args.enroll, audio_device=args.device)
        sys.exit(0)

    client = InterfaceClient(project_root=PROJECT_ROOT)

    # 3. Lightweight window visibility controls (no LLM / audio startup required)
    if args.show:
        print("Showing assistant window...")
        client.popup_and_listen()
        sys.exit(0)

    if args.hide:
        print("Hiding assistant window...")
        client.hide()
        sys.exit(0)

    if args.toggle:
        print("Toggling assistant window...")
        client.toggle()
        sys.exit(0)

    # 4. Status Check (lightweight component probe)
    if args.status:
        is_ui_live = client.is_running()
        comp_info = FridayComputer(headless=True).get_info()
        print("\n" + "=" * 58)
        print("             Friday System Bridge Status")
        print("=" * 58)
        print(f"  * Interface Process Active : {'YES (Online)' if is_ui_live else 'NO (Offline)'}")
        print(f"  * Socket Paths Checked     : {client.get_socket_candidates()[:2]}")
        print(f"  * D-Bus Services Checked   : {client.DBUS_SERVICES}")

        connector = InferenceConnector(project_root=PROJECT_ROOT, preferred_engine=args.engine)
        connector.load_engine()
        print(f"  * Inference Engine Active  : {connector._engine_type}")
        print(f"  * Computer Harness OS      : {comp_info['platform']}")
        print(f"  * Physical Screen Size     : {comp_info['physical_resolution']}")
        print(f"  * Vision Canvas Target     : {comp_info['model_resolution']} (Scaling={comp_info['scaling_enabled']})")
        print("  * Wake Word Detector       : Ready ('Hey Friday', 'Friday')")
        print("=" * 58 + "\n")
        sys.exit(0)

    orchestrator = FridayOrchestrator(
        sensitivity=args.sensitivity,
        preferred_engine=args.engine,
        audio_device=args.device,
        detector=args.detector
    )

    # 5. Trigger simulation (optionally chained with --prompt for full voice turn simulation)
    if args.trigger:
        print(f"Triggering wake word action for: '{args.trigger}'...")
        orchestrator.on_wake_word_detected(
            args.trigger,
            confidence=0.98,
            follow_up_query=args.prompt
        )
        if orchestrator._current_query_thread:
            orchestrator._current_query_thread.join()
            if orchestrator.last_action_result:
                print(f"Actions Executed: {orchestrator.last_action_result.actions_executed}")
                print(f"Action Status   : {'SUCCESS' if orchestrator.last_action_result.success else 'FAILED'}")
        sys.exit(0)

    # 6. Prompt execution
    if args.prompt:
        print(f"Submitting prompt to Friday: '{args.prompt}'")
        orchestrator.interface.popup_and_listen()
        orchestrator.handle_user_query(args.prompt)
        if orchestrator._current_query_thread:
            orchestrator._current_query_thread.join()
        if orchestrator.last_response_text:
            print(f"\nModel Response:\n{orchestrator.last_response_text}")
        if orchestrator.last_action_result:
            print(f"\nActions Executed: {orchestrator.last_action_result.actions_executed}")
            print(f"Action Output   : {orchestrator.last_action_result.output}")
        sys.exit(0)

    # 7. Default / --listen: Run orchestrator daemon
    orchestrator.run_forever(show_live_meter=not args.no_meter)


if __name__ == "__main__":
    main()
