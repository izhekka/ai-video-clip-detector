"""
Scene detection methods (visual, audio, subtitle)
"""

import cv2
import numpy as np
import librosa
from typing import List, Dict, Any, Tuple
import logging
from pydub import AudioSegment
from pydub.silence import detect_nonsilent
from .settings import (
    FRAME_DIFFERENCE_THRESHOLD,
    COLOR_HISTOGRAM_THRESHOLD,
    MOTION_THRESHOLD,
    FRAME_SAMPLE_RATE,
    SILENCE_THRESHOLD,
    SILENCE_MIN_DURATION,
    AUDIO_ENERGY_THRESHOLD,
    MUSIC_DETECTION_THRESHOLD,
    FREQUENCY_BANDS,
    SUBTITLE_GAP_THRESHOLD,
    SUBTITLE_MIN_DURATION,
    SUBTITLE_MAX_DURATION
)
from .utils import parse_srt_time, parse_vtt_time

logger = logging.getLogger(__name__)


class VisualDetector:
    """Visual scene detection using frame analysis"""

    def __init__(self, config: Dict[str, Any]):
        self.frame_difference_threshold = config.get('frame_difference_threshold', FRAME_DIFFERENCE_THRESHOLD)
        self.color_histogram_threshold = config.get('color_histogram_threshold', COLOR_HISTOGRAM_THRESHOLD)
        self.motion_threshold = config.get('motion_threshold', MOTION_THRESHOLD)
        self.frame_sample_rate = config.get('frame_sample_rate', FRAME_SAMPLE_RATE)

    def detect_scenes(self, video_path: str) -> List[Dict[str, Any]]:
        """Detect scenes using visual analysis"""
        scenes = []
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            logger.error(f"Could not open video: {video_path}")
            return scenes

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        prev_frame = None
        scene_start = 0
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Process every Nth frame
            if frame_count % self.frame_sample_rate != 0:
                frame_count += 1
                continue

            if prev_frame is not None:
                # Calculate frame difference
                diff = self._calculate_frame_difference(prev_frame, frame)

                # Check for scene change
                if diff > self.frame_difference_threshold:
                    scene_end = frame_count / fps
                    if scene_end - scene_start > 1.0:  # Minimum scene duration
                        # Calculate confidence based on frame difference
                        confidence = min(diff / 100.0, 1.0)

                        scenes.append({
                            'start_time': scene_start,
                            'end_time': scene_end,
                            'start_frame': int(scene_start * fps),
                            'end_frame': frame_count,
                            'confidence': confidence,
                            'visual_score': confidence,
                            'audio_score': 0.0,
                            'subtitle_score': 0.0
                        })
                    scene_start = scene_end

            prev_frame = frame.copy()
            frame_count += 1

        cap.release()

        # Add final scene
        if scene_start < total_frames / fps:
            scenes.append({
                'start_time': scene_start,
                'end_time': total_frames / fps,
                'start_frame': int(scene_start * fps),
                'end_frame': total_frames,
                'confidence': 0.5,
                'visual_score': 0.5,
                'audio_score': 0.0,
                'subtitle_score': 0.0
            })

        return scenes

    def _calculate_frame_difference(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """Calculate difference between two frames"""
        # Convert to grayscale
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # Calculate absolute difference
        diff = cv2.absdiff(gray1, gray2)

        # Calculate mean difference
        return np.mean(diff)


class AudioDetector:
    """Audio-based scene detection"""

    def __init__(self, config: Dict[str, Any]):
        self.silence_threshold = config.get('silence_threshold', SILENCE_THRESHOLD)
        self.silence_min_duration = config.get('silence_min_duration', SILENCE_MIN_DURATION)
        self.audio_energy_threshold = config.get('audio_energy_threshold', AUDIO_ENERGY_THRESHOLD)
        self.music_detection_threshold = config.get('music_detection_threshold', MUSIC_DETECTION_THRESHOLD)
        self.frequency_bands = config.get('frequency_bands', FREQUENCY_BANDS)

    def detect_scenes(self, audio_path: str) -> List[Dict[str, Any]]:
        """Detect scenes using audio analysis"""
        scenes = []

        try:
            # Load audio
            audio = AudioSegment.from_file(audio_path)

            # Detect non-silent parts
            non_silent_ranges = detect_nonsilent(
                audio,
                min_silence_len=int(self.silence_min_duration * 1000),
                silence_thresh=self.silence_threshold
            )

            # Convert to scenes
            for start_ms, end_ms in non_silent_ranges:
                start_time = start_ms / 1000.0
                end_time = end_ms / 1000.0

                if end_time - start_time > 1.0:  # Minimum scene duration
                    scenes.append({
                        'start_time': start_time,
                        'end_time': end_time,
                        'start_frame': 0,  # Will be calculated later
                        'end_frame': 0,    # Will be calculated later
                        'confidence': 0.7,
                        'visual_score': 0.0,
                        'audio_score': 0.7,
                        'subtitle_score': 0.0
                    })

            # Analyze audio features
            y, sr = librosa.load(audio_path, sr=None)

            # Calculate energy
            energy = librosa.feature.rms(y=y)[0]
            energy_times = librosa.frames_to_time(range(len(energy)), sr=sr)

            # Find low energy regions (potential scene boundaries)
            low_energy_indices = np.where(energy < self.audio_energy_threshold)[0]

            for idx in low_energy_indices:
                time = energy_times[idx]
                if time > 1.0 and time < len(y) / sr - 1.0:  # Avoid start/end
                    scenes.append({
                        'start_time': max(0, time - 0.5),
                        'end_time': min(len(y) / sr, time + 0.5),
                        'start_frame': 0,
                        'end_frame': 0,
                        'confidence': 0.6,
                        'visual_score': 0.0,
                        'audio_score': 0.6,
                        'subtitle_score': 0.0
                    })

        except Exception as e:
            logger.error(f"Error in audio scene detection: {e}")

        return scenes


class SubtitleDetector:
    """Subtitle-based scene detection"""

    def __init__(self, config: Dict[str, Any]):
        self.gap_threshold = config.get('gap_threshold', SUBTITLE_GAP_THRESHOLD)
        self.min_duration = config.get('min_duration', SUBTITLE_MIN_DURATION)
        self.max_duration = config.get('max_duration', SUBTITLE_MAX_DURATION)

    def detect_scenes(self, subtitle_path: str) -> List[Dict[str, Any]]:
        """Detect scenes using subtitle timing"""
        scenes = []

        try:
            subtitle_entries = self._parse_subtitles(subtitle_path)

            if not subtitle_entries:
                return scenes

            # Group consecutive subtitles
            current_group = [subtitle_entries[0]]

            for entry in subtitle_entries[1:]:
                # Check if this subtitle is close to the previous one
                time_gap = entry['start_time'] - current_group[-1]['end_time']

                if time_gap <= self.gap_threshold:
                    # Add to current group
                    current_group.append(entry)
                else:
                    # End current group and start new one
                    if current_group:
                        scene = self._create_scene_from_group(current_group)
                        if scene:
                            scenes.append(scene)
                    current_group = [entry]

            # Add final group
            if current_group:
                scene = self._create_scene_from_group(current_group)
                if scene:
                    scenes.append(scene)

        except Exception as e:
            logger.error(f"Error in subtitle scene detection: {e}")

        return scenes

    def _parse_subtitles(self, subtitle_path: str) -> List[Dict[str, Any]]:
        """Parse subtitle file"""
        entries = []
        file_ext = subtitle_path.lower().split('.')[-1]

        try:
            with open(subtitle_path, 'r', encoding='utf-8') as f:
                content = f.read()

            if file_ext == 'srt':
                entries = self._parse_srt(content)
            elif file_ext == 'vtt':
                entries = self._parse_vtt(content)
            else:
                logger.warning(f"Unsupported subtitle format: {file_ext}")

        except Exception as e:
            logger.error(f"Error parsing subtitle file: {e}")

        return entries

    def _parse_srt(self, content: str) -> List[Dict[str, Any]]:
        """Parse SRT format"""
        entries = []
        blocks = content.strip().split('\n\n')

        for block in blocks:
            lines = block.strip().split('\n')
            if len(lines) >= 3:
                try:
                    # Parse timing line (e.g., "00:00:01,000 --> 00:00:04,000")
                    timing = lines[1]
                    start_str, end_str = timing.split(' --> ')

                    entry = {
                        'start_time': parse_srt_time(start_str),
                        'end_time': parse_srt_time(end_str),
                        'text': '\n'.join(lines[2:])
                    }
                    entries.append(entry)
                except Exception as e:
                    logger.warning(f"Error parsing SRT block: {e}")

        return entries

    def _parse_vtt(self, content: str) -> List[Dict[str, Any]]:
        """Parse VTT format"""
        entries = []
        lines = content.strip().split('\n')

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # Skip header and empty lines
            if line == 'WEBVTT' or not line:
                i += 1
                continue

            # Look for timing line
            if ' --> ' in line:
                try:
                    start_str, end_str = line.split(' --> ')

                    # Get text (next lines until empty line or next timing)
                    text_lines = []
                    i += 1
                    while i < len(lines) and lines[i].strip():
                        text_lines.append(lines[i].strip())
                        i += 1

                    entry = {
                        'start_time': parse_vtt_time(start_str),
                        'end_time': parse_vtt_time(end_str),
                        'text': '\n'.join(text_lines)
                    }
                    entries.append(entry)
                except Exception as e:
                    logger.warning(f"Error parsing VTT timing: {e}")
            else:
                i += 1

        return entries

    def _create_scene_from_group(self, group: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create a scene from a group of subtitle entries"""
        if not group:
            return None

        start_time = group[0]['start_time']
        end_time = group[-1]['end_time']
        duration = end_time - start_time

        # Filter by duration constraints
        if duration < self.min_duration or duration > self.max_duration:
            return None

        return {
            'start_time': start_time,
            'end_time': end_time,
            'start_frame': 0,  # Will be calculated later
            'end_frame': 0,    # Will be calculated later
            'confidence': 0.8,
            'subtitle_count': len(group),
            'visual_score': 0.0,
            'audio_score': 0.0,
            'subtitle_score': 0.8  # High score for subtitle-based scenes
        }
