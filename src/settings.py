"""
Configuration settings for AI Video Clip Detector
"""

import os
from pathlib import Path

# Supported file formats
SUPPORTED_VIDEO_FORMATS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}
SUPPORTED_SUBTITLE_FORMATS = {'.srt', '.vtt', '.ass', '.ssa'}

# Visual detection settings
FRAME_DIFFERENCE_THRESHOLD = 30.0
COLOR_HISTOGRAM_THRESHOLD = 0.3
MOTION_THRESHOLD = 0.1
FRAME_SAMPLE_RATE = 1  # Process every Nth frame

# Audio detection settings
SILENCE_THRESHOLD = -40  # dB
SILENCE_MIN_DURATION = 0.5  # seconds
AUDIO_ENERGY_THRESHOLD = 0.01
MUSIC_DETECTION_THRESHOLD = 0.7
FREQUENCY_BANDS = {
    'speech': (85, 255),  # Hz
    'music': (255, 2000),  # Hz
    'noise': (2000, 8000)  # Hz
}

# Subtitle detection settings
SUBTITLE_GAP_THRESHOLD = 2.0  # seconds
SUBTITLE_MIN_DURATION = 0.5  # seconds
SUBTITLE_MAX_DURATION = 10.0  # seconds

# Scene detection settings
MIN_SCENE_DURATION = 10.0  # seconds - minimum scene length
MAX_SCENE_DURATION = 60.0  # seconds - maximum scene length
SCENE_MERGE_THRESHOLD = 2.0  # seconds - merge scenes closer than this
SCENE_SPLIT_THRESHOLD = 120.0  # seconds - split scenes longer than this

# Output settings
OUTPUT_DIR = Path("output")
TEMP_DIR = Path("temp")
LOG_LEVEL = "INFO"

# Detection weights (for combining different detection methods)
DETECTION_WEIGHTS = {
    'visual': 0.4,
    'audio': 0.3,
    'subtitle': 0.3
}

# Scene quality scoring
SCENE_QUALITY_WEIGHTS = {
    'activity': 0.4,      # Visual/audio activity
    'duration': 0.2,      # Optimal duration (10-60s)
    'confidence': 0.3,    # Detection confidence
    'content': 0.1        # Content richness (subtitles, etc.)
}

def get_detection_config():
    """Get visual detection configuration"""
    return {
        'frame_difference_threshold': FRAME_DIFFERENCE_THRESHOLD,
        'color_histogram_threshold': COLOR_HISTOGRAM_THRESHOLD,
        'motion_threshold': MOTION_THRESHOLD,
        'frame_sample_rate': FRAME_SAMPLE_RATE
    }

def get_video_config():
    """Get video processing configuration"""
    return {
        'supported_formats': SUPPORTED_VIDEO_FORMATS,
        'min_scene_duration': MIN_SCENE_DURATION,
        'max_scene_duration': MAX_SCENE_DURATION,
        'scene_merge_threshold': SCENE_MERGE_THRESHOLD
    }

def get_audio_config():
    """Get audio processing configuration"""
    return {
        'silence_threshold': SILENCE_THRESHOLD,
        'silence_min_duration': SILENCE_MIN_DURATION,
        'audio_energy_threshold': AUDIO_ENERGY_THRESHOLD,
        'music_detection_threshold': MUSIC_DETECTION_THRESHOLD,
        'frequency_bands': FREQUENCY_BANDS
    }
