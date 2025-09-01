#!/usr/bin/env python3
"""
Simple test script for the reorganized AI Video Clip Detector
"""

import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)

def test_imports():
    """Test all imports work correctly"""
    print("Testing imports...")

    try:
        from src.models import VideoInfo, Scene, SceneDetectionResult
        print("✓ Models imported successfully")
    except Exception as e:
        print(f"✗ Models import failed: {e}")
        return False

    try:
        from src.processor import SceneProcessor
        print("✓ Processor imported successfully")
    except Exception as e:
        print(f"✗ Processor import failed: {e}")
        return False

    try:
        from src.detectors import VisualDetector, AudioDetector, SubtitleDetector
        print("✓ Detectors imported successfully")
    except Exception as e:
        print(f"✗ Detectors import failed: {e}")
        return False

    try:
        from src.utils import validate_video_file, format_duration_human
        print("✓ Utils imported successfully")
    except Exception as e:
        print(f"✗ Utils import failed: {e}")
        return False

    try:
        from src.settings import SUPPORTED_VIDEO_FORMATS, FRAME_DIFFERENCE_THRESHOLD
        print("✓ Settings imported successfully")
    except Exception as e:
        print(f"✗ Settings import failed: {e}")
        return False

    return True

def test_processor_initialization():
    """Test processor can be initialized"""
    print("\nTesting processor initialization...")

    try:
        from src.processor import SceneProcessor
        processor = SceneProcessor("test_output")
        print("✓ Processor initialized successfully")
        return True
    except Exception as e:
        print(f"✗ Processor initialization failed: {e}")
        return False

def test_model_creation():
    """Test model creation"""
    print("\nTesting model creation...")

    try:
        from src.models import VideoInfo, SceneFeatures, Scene

        # Test VideoInfo creation
        video_info = VideoInfo(
            filepath="test.mp4",
            filename="test.mp4",
            duration=120.0,
            fps=30.0,
            width=1920,
            height=1080,
            total_frames=3600
        )
        print("✓ VideoInfo created successfully")

        # Test SceneFeatures creation
        features = SceneFeatures(
            visual_score=0.8,
            audio_score=0.6,
            subtitle_score=0.9,
            combined_score=0.8,
            confidence=0.8
        )
        print("✓ SceneFeatures created successfully")

        # Test Scene creation
        scene = Scene(
            start_time=0.0,
            end_time=10.0,
            duration=10.0,
            start_frame=0,
            end_frame=300,
            features=features,
            scene_type="dialogue"
        )
        print("✓ Scene created successfully")

        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False

def main():
    """Main test function"""
    print("AI Video Clip Detector - Simple Test")
    print("=" * 40)

    # Test imports
    if not test_imports():
        print("\n❌ Import tests failed!")
        sys.exit(1)

    # Test processor initialization
    if not test_processor_initialization():
        print("\n❌ Processor initialization failed!")
        sys.exit(1)

    # Test model creation
    if not test_model_creation():
        print("\n❌ Model creation failed!")
        sys.exit(1)

    print("\n✅ All tests passed! The reorganized structure is working correctly.")
    print("\nYou can now use the detector with:")
    print("  python main.py your_video.mp4")
    print("  python main.py your_video.mp4 --subtitles your_subtitles.srt")

if __name__ == "__main__":
    main()
