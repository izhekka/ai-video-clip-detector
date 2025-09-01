#!/usr/bin/env python3
"""
AI Video Clip Detector - Main Entry Point

An intelligent agent for detecting and segmenting video clips/scenes from long video files
using multiple detection methods including visual, audio, and subtitle analysis.
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Optional

from src.processor import SceneProcessor
from src.models import SceneDetectionResult
from src.utils import validate_video_file, validate_subtitle_file, format_duration_human
from src.settings import LOG_LEVEL, OUTPUT_DIR


def setup_logging(log_level: str = LOG_LEVEL):
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="AI Video Clip Detector - Detect scenes in video files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with video file
  python main.py path/to/video.mp4

  # With subtitle file
  python main.py path/to/video.mp4 --subtitles path/to/subtitles.srt

  # Custom output directory
  python main.py video.mp4 --subtitles subs.srt --output results/
        """
    )

    # Required arguments
    parser.add_argument(
        'video',
        help='Path to input video file'
    )

    # Optional arguments
    parser.add_argument(
        '--subtitles', '-s',
        help='Path to subtitle file (SRT, VTT, etc.)'
    )

    parser.add_argument(
        '--output', '-o',
        default=OUTPUT_DIR,
        help=f'Output directory (default: {OUTPUT_DIR})'
    )

    parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default=LOG_LEVEL.upper(),
        help=f'Logging level (default: {LOG_LEVEL.upper()})'
    )

    parser.add_argument(
        '--version',
        action='version',
        version='AI Video Clip Detector 1.0.0'
    )

    return parser.parse_args()


def print_summary(result: SceneDetectionResult):
    """Print a summary of the detection results"""
    print("\n" + "="*60)
    print("SCENE DETECTION SUMMARY")
    print("="*60)

    print(f"Video: {result.video_info.filename}")
    print(f"Duration: {format_duration_human(result.video_info.duration)}")
    print(f"Resolution: {result.video_info.width}x{result.video_info.height}")
    print(f"FPS: {result.video_info.fps}")

    print(f"\nDetected {result.stats.total_scenes} scenes")
    print(f"Average scene duration: {result.stats.avg_scene_duration:.2f}s")
    print(f"Detection methods used: {', '.join(result.detection_methods)}")

    print(f"\nScene details:")
    for i, scene in enumerate(result.scenes[:5], 1):  # Show first 5 scenes
        print(f"  Scene {i}: {format_duration_human(scene.start_time)} - {format_duration_human(scene.end_time)} "
              f"({scene.duration:.1f}s, confidence: {scene.features.confidence:.2f})")

    if len(result.scenes) > 5:
        print(f"  ... and {len(result.scenes) - 5} more scenes")

    print("="*60)


def main():
    """Main function"""
    args = parse_arguments()

    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    logger.info("AI Video Clip Detector starting...")

    try:
        # Validate input files
        if not validate_video_file(args.video):
            logger.error(f"Invalid video file: {args.video}")
            sys.exit(1)

        if args.subtitles and not validate_subtitle_file(args.subtitles):
            logger.error(f"Invalid subtitle file: {args.subtitles}")
            sys.exit(1)

        # Initialize scene processor
        processor = SceneProcessor(args.output)

        # Detect scenes
        logger.info(f"Processing video: {args.video}")
        if args.subtitles:
            logger.info(f"Using subtitles: {args.subtitles}")

        result = processor.detect_scenes(
            video_path=args.video,
            subtitle_path=args.subtitles
        )

        # Save results
        base_filename = Path(args.video).stem
        output_files = processor.save_results(result, base_filename)

        # Print summary
        print_summary(result)

        logger.info(f"Results saved to: {list(output_files.values())}")
        logger.info("Scene detection completed successfully!")

    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error during processing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
