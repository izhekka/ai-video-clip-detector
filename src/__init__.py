"""
AI Video Clip Detector

An intelligent Python agent that detects scenes and clips in videos
using multi-modal analysis (visual, audio, and subtitle data).
"""

__version__ = "1.0.0"
__author__ = "AI Video Clip Detector"
__description__ = "Automatic scene detection from videos using AI"

# Import core modules
from .models import *
from .utils import *
from .detectors import *
from .processor import SceneProcessor

__all__ = [
    "SceneProcessor",
    "VideoInfo",
    "Scene",
    "SceneDetectionResult"
]
