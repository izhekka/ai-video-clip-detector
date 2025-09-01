"""
Utility functions for video processing
"""

import os
import json
import logging
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import cv2
import ffmpeg
from .settings import SUPPORTED_VIDEO_FORMATS, SUPPORTED_SUBTITLE_FORMATS

logger = logging.getLogger(__name__)


def validate_video_file(filepath: str) -> bool:
    """Validate video file format and existence"""
    if not os.path.exists(filepath):
        logger.error(f"Video file not found: {filepath}")
        return False

    file_ext = Path(filepath).suffix.lower()
    if file_ext not in SUPPORTED_VIDEO_FORMATS:
        logger.error(f"Unsupported video format: {file_ext}")
        return False

    return True


def validate_subtitle_file(filepath: str) -> bool:
    """Validate subtitle file format and existence"""
    if not os.path.exists(filepath):
        logger.error(f"Subtitle file not found: {filepath}")
        return False

    file_ext = Path(filepath).suffix.lower()
    if file_ext not in SUPPORTED_SUBTITLE_FORMATS:
        logger.error(f"Unsupported subtitle format: {file_ext}")
        return False

    return True


def extract_video_metadata(filepath: str) -> Dict[str, Any]:
    """Extract video metadata using ffmpeg"""
    try:
        probe = ffmpeg.probe(filepath)
        video_stream = next((s for s in probe['streams'] if s['codec_type'] == 'video'), None)
        audio_stream = next((s for s in probe['streams'] if s['codec_type'] == 'audio'), None)

        if not video_stream:
            raise ValueError("No video stream found")

        metadata = {
            'duration': float(probe['format']['duration']),
            'fps': eval(video_stream['r_frame_rate']),
            'width': int(video_stream['width']),
            'height': int(video_stream['height']),
            'total_frames': int(video_stream.get('nb_frames', 0)),
            'audio_channels': int(audio_stream['channels']) if audio_stream else None,
            'audio_sample_rate': int(audio_stream['sample_rate']) if audio_stream else None
        }

        return metadata
    except Exception as e:
        logger.error(f"Error extracting video metadata: {e}")
        raise


def extract_audio_from_video(video_path: str, audio_path: str) -> None:
    """Extract audio from video file"""
    try:
        ffmpeg.input(video_path).output(
            audio_path,
            acodec='pcm_s16le',
            ac=1,
            ar='16000'
        ).overwrite_output().run(capture_stdout=True, capture_stderr=True)
        logger.info(f"Audio extracted to: {audio_path}")
    except Exception as e:
        logger.error(f"Error extracting audio: {e}")
        raise


def create_temp_file(suffix: str = '.wav') -> str:
    """Create a temporary file"""
    temp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    temp_file.close()
    return temp_file.name


def cleanup_temp_files(filepaths: List[str]) -> None:
    """Clean up temporary files"""
    for filepath in filepaths:
        try:
            if os.path.exists(filepath):
                os.unlink(filepath)
                logger.debug(f"Cleaned up temp file: {filepath}")
        except Exception as e:
            logger.warning(f"Failed to cleanup temp file {filepath}: {e}")


def ensure_output_dir(output_dir: str) -> None:
    """Ensure output directory exists"""
    Path(output_dir).mkdir(parents=True, exist_ok=True)


def time_to_frame(time: float, fps: float) -> int:
    """Convert time to frame number"""
    return int(time * fps)


def frame_to_time(frame: int, fps: float) -> float:
    """Convert frame number to time"""
    return frame / fps


def format_duration_human(seconds: float) -> str:
    """Format duration in human readable format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes:02d}:{secs:02d}"


def parse_srt_time(time_str: str) -> float:
    """Parse SRT time format to seconds"""
    try:
        hours, minutes, seconds = time_str.replace(',', '.').split(':')
        return float(hours) * 3600 + float(minutes) * 60 + float(seconds)
    except Exception as e:
        logger.error(f"Error parsing SRT time {time_str}: {e}")
        return 0.0


def parse_vtt_time(time_str: str) -> float:
    """Parse VTT time format to seconds"""
    try:
        # Remove milliseconds separator and parse
        time_str = time_str.replace('.', ':').replace(',', '.')
        parts = time_str.split(':')

        if len(parts) == 3:  # HH:MM:SS
            hours, minutes, seconds = parts
            return float(hours) * 3600 + float(minutes) * 60 + float(seconds)
        elif len(parts) == 4:  # HH:MM:SS.mmm
            hours, minutes, seconds, ms = parts
            return float(hours) * 3600 + float(minutes) * 60 + float(seconds) + float(ms) / 1000
        else:
            raise ValueError(f"Invalid VTT time format: {time_str}")
    except Exception as e:
        logger.error(f"Error parsing VTT time {time_str}: {e}")
        return 0.0


def format_srt_time(seconds: float) -> str:
    """Format seconds to SRT time format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}".replace('.', ',')


def merge_overlapping_scenes(scenes: List[Dict[str, Any]], threshold: float = 1.0) -> List[Dict[str, Any]]:
    """Merge overlapping or very close scenes"""
    if not scenes:
        return scenes

    merged = []
    current = scenes[0].copy()

    for scene in scenes[1:]:
        # If scenes are close enough, merge them
        if scene['start_time'] - current['end_time'] <= threshold:
            # Merge time boundaries
            current['end_time'] = max(current['end_time'], scene['end_time'])
            current['end_frame'] = max(current['end_frame'], scene['end_frame'])
            current['duration'] = current['end_time'] - current['start_time']

            # Merge scores by taking the maximum of each type
            current['visual_score'] = max(current.get('visual_score', 0.0), scene.get('visual_score', 0.0))
            current['audio_score'] = max(current.get('audio_score', 0.0), scene.get('audio_score', 0.0))
            current['subtitle_score'] = max(current.get('subtitle_score', 0.0), scene.get('subtitle_score', 0.0))

            # Merge confidence by taking the maximum
            current['confidence'] = max(current.get('confidence', 0.0), scene.get('confidence', 0.0))

            # Merge subtitle count if present
            if 'subtitle_count' in scene:
                current['subtitle_count'] = current.get('subtitle_count', 0) + scene['subtitle_count']
        else:
            merged.append(current)
            current = scene.copy()

    merged.append(current)
    return merged
