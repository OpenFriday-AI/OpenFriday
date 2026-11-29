"""
Friday Assistant Bridge Package
==============================
Connects Desktop Interface with Multimodal Inference and Real-Time Wake Word Trigger.
"""

from .wake_word import WakeWordDetector, AudioFeatureExtractor
from .interface_client import InterfaceClient
from .ipc_channel import IPCChannel
from .inference_connector import InferenceConnector
from .orchestrator import FridayOrchestrator
from .whisper_transcriber import WhisperTranscriber

__all__ = [
    "WakeWordDetector",
    "AudioFeatureExtractor",
    "InterfaceClient",
    "IPCChannel",
    "InferenceConnector",
    "FridayOrchestrator",
    "WhisperTranscriber",
]
