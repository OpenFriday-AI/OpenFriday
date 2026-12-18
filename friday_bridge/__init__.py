"""
Friday Bridge — Multimodal Adapter, Audio Service & Runtime CLI
===============================================================
Provides the `OmniAdapter` abstraction (`LlamaServerOmniAdapter` / `FakeOmniAdapter`),
the 16 kHz / 24 kHz `AudioService` + `BargeInController`, `InferenceConnector`,
and the thin headless `openfriday` CLI over `FridayRuntimeService`.
"""

from .audio_pipeline import (
    AcousticEchoCanceller,
    AudioBlockEvent,
    AudioCapturePipeline,
    AudioPlaybackPipeline,
    BargeInController,
)
from .audio_service import AudioService
from .inference_connector import InferenceConnector
from .omni_adapter import (
    CapabilityMatrix,
    ContextBudget,
    FakeOmniAdapter,
    LlamaServerOmniAdapter,
    OmniAdapter,
    OmniChunk,
    OmniSession,
    SessionConfig,
    TurnInputs,
)

__all__ = [
    "AcousticEchoCanceller",
    "AudioBlockEvent",
    "AudioCapturePipeline",
    "AudioPlaybackPipeline",
    "AudioService",
    "BargeInController",
    "CapabilityMatrix",
    "ContextBudget",
    "FakeOmniAdapter",
    "InferenceConnector",
    "LlamaServerOmniAdapter",
    "OmniAdapter",
    "OmniChunk",
    "OmniSession",
    "SessionConfig",
    "TurnInputs",
]
