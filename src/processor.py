"""
Main scene processor that orchestrates all detection methods
"""

import time
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from .models import VideoInfo, Scene, SceneFeatures, DetectionStats, SceneDetectionResult
from .detectors import VisualDetector, AudioDetector, SubtitleDetector
from .utils import (
    validate_video_file, validate_subtitle_file, extract_video_metadata,
    extract_audio_from_video, create_temp_file, cleanup_temp_files,
    ensure_output_dir, time_to_frame, frame_to_time, merge_overlapping_scenes
)
from .settings import (
    get_detection_config, get_video_config, get_audio_config,
    DETECTION_WEIGHTS, SCENE_QUALITY_WEIGHTS,
    MIN_SCENE_DURATION, MAX_SCENE_DURATION, SCENE_MERGE_THRESHOLD, SCENE_SPLIT_THRESHOLD
)

logger = logging.getLogger(__name__)


class SceneProcessor:
    """Main processor for scene detection"""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        ensure_output_dir(str(self.output_dir))

        # Initialize detectors
        self.visual_detector = VisualDetector(get_detection_config())
        self.audio_detector = AudioDetector(get_audio_config())
        self.subtitle_detector = SubtitleDetector({
            'gap_threshold': 2.0,
            'min_duration': 0.5,
            'max_duration': 10.0
        })

        self.temp_files = []

    def detect_scenes(self, video_path: str, subtitle_path: Optional[str] = None) -> SceneDetectionResult:
        """Main method to detect scenes in a video"""
        start_time = time.time()

        try:
            # Validate input files
            if not validate_video_file(video_path):
                raise ValueError(f"Invalid video file: {video_path}")

            if subtitle_path and not validate_subtitle_file(subtitle_path):
                logger.warning(f"Invalid subtitle file: {subtitle_path}")
                subtitle_path = None

            # Extract video metadata
            logger.info("Extracting video metadata...")
            metadata = extract_video_metadata(video_path)
            video_info = VideoInfo(
                filepath=video_path,
                filename=Path(video_path).name,
                duration=metadata['duration'],
                fps=metadata['fps'],
                width=metadata['width'],
                height=metadata['height'],
                total_frames=metadata['total_frames'],
                audio_channels=metadata['audio_channels'],
                audio_sample_rate=metadata['audio_sample_rate']
            )

            # Initialize detection results
            all_scenes = []
            detection_methods = []

            # Visual detection
            logger.info("Performing visual scene detection...")
            try:
                visual_scenes = self.visual_detector.detect_scenes(video_path)
                if visual_scenes:
                    all_scenes.extend(visual_scenes)
                    detection_methods.append('visual')
                    logger.info(f"Visual detection found {len(visual_scenes)} scenes")
            except Exception as e:
                logger.error(f"Visual detection failed: {e}")

            # Audio detection
            logger.info("Performing audio scene detection...")
            try:
                audio_path = create_temp_file('.wav')
                self.temp_files.append(audio_path)

                extract_audio_from_video(video_path, audio_path)
                audio_scenes = self.audio_detector.detect_scenes(audio_path)

                if audio_scenes:
                    all_scenes.extend(audio_scenes)
                    detection_methods.append('audio')
                    logger.info(f"Audio detection found {len(audio_scenes)} scenes")
            except Exception as e:
                logger.error(f"Audio detection failed: {e}")

            # Subtitle detection
            if subtitle_path:
                logger.info("Performing subtitle scene detection...")
                try:
                    subtitle_scenes = self.subtitle_detector.detect_scenes(subtitle_path)
                    if subtitle_scenes:
                        all_scenes.extend(subtitle_scenes)
                        detection_methods.append('subtitle')
                        logger.info(f"Subtitle detection found {len(subtitle_scenes)} scenes")
                except Exception as e:
                    logger.error(f"Subtitle detection failed: {e}")

            # Process and merge scenes
            logger.info("Processing and merging detected scenes...")
            processed_scenes = self._process_scenes(all_scenes, video_info)

            # Calculate statistics
            stats = self._calculate_stats(processed_scenes, video_info.duration)

            # Create result
            result = SceneDetectionResult(
                video_info=video_info,
                scenes=processed_scenes,
                stats=stats,
                detection_methods=detection_methods
            )

            processing_time = time.time() - start_time
            logger.info(f"Scene detection completed in {processing_time:.2f} seconds")
            logger.info(f"Found {len(processed_scenes)} scenes")

            return result

        finally:
            # Cleanup temporary files
            if self.temp_files:
                cleanup_temp_files(self.temp_files)
                self.temp_files = []

    def _process_scenes(self, raw_scenes: List[Dict[str, Any]], video_info: VideoInfo) -> List[Scene]:
        """Process and merge raw scene detections"""
        if not raw_scenes:
            return []

        # Merge overlapping scenes
        merged_scenes = merge_overlapping_scenes(raw_scenes, threshold=SCENE_MERGE_THRESHOLD)

        # Filter and optimize scenes
        optimized_scenes = self._optimize_scenes(merged_scenes)

        # Convert to Scene objects
        processed_scenes = []
        for scene_data in optimized_scenes:
            # Calculate frame numbers
            start_frame = time_to_frame(scene_data['start_time'], video_info.fps)
            end_frame = time_to_frame(scene_data['end_time'], video_info.fps)

            # Calculate combined score from individual detection scores
            visual_score = scene_data.get('visual_score', 0.0)
            audio_score = scene_data.get('audio_score', 0.0)
            subtitle_score = scene_data.get('subtitle_score', 0.0)

            # Weighted combination of scores
            combined_score = (
                DETECTION_WEIGHTS['visual'] * visual_score +
                DETECTION_WEIGHTS['audio'] * audio_score +
                DETECTION_WEIGHTS['subtitle'] * subtitle_score
            )

            # Create scene features
            features = SceneFeatures(
                visual_score=visual_score,
                audio_score=audio_score,
                subtitle_score=subtitle_score,
                combined_score=combined_score,
                confidence=scene_data.get('confidence', combined_score)
            )

            # Create scene object
            scene = Scene(
                start_time=scene_data['start_time'],
                end_time=scene_data['end_time'],
                duration=scene_data['end_time'] - scene_data['start_time'],
                start_frame=start_frame,
                end_frame=end_frame,
                features=features,
                scene_type=self._classify_scene_type(scene_data),
                description=self._generate_scene_description(scene_data)
            )

            processed_scenes.append(scene)

        # Sort by start time
        processed_scenes.sort(key=lambda x: x.start_time)

        return processed_scenes

    def _optimize_scenes(self, scenes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Optimize scenes to focus on the most attractive/active parts"""
        optimized_scenes = []

        for scene in scenes:
            duration = scene['end_time'] - scene['start_time']

            # Skip scenes that are too short (but be more lenient for subtitle scenes)
            if duration < MIN_SCENE_DURATION:
                # Allow shorter scenes if they have subtitle content
                if scene.get('subtitle_count', 0) > 0:
                    # Extend short subtitle scenes
                    extension_needed = MIN_SCENE_DURATION - duration
                    scene['start_time'] = max(0, scene['start_time'] - extension_needed / 2)
                    scene['end_time'] = scene['end_time'] + extension_needed / 2
                    duration = scene['end_time'] - scene['start_time']
                else:
                    continue

            # Split scenes that are too long
            if duration > SCENE_SPLIT_THRESHOLD:
                split_scenes = self._split_long_scene(scene)
                optimized_scenes.extend(split_scenes)
            else:
                # Optimize scene boundaries to focus on most active part
                optimized_scene = self._optimize_scene_boundaries(scene)
                optimized_scenes.append(optimized_scene)

        # Sort by quality score and take the best scenes
        optimized_scenes.sort(key=lambda x: x.get('quality_score', 0), reverse=True)

        # Limit to reasonable number of scenes (max 20)
        if len(optimized_scenes) > 20:
            optimized_scenes = optimized_scenes[:20]

        return optimized_scenes

    def _split_long_scene(self, scene: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split a long scene into multiple optimal-length scenes"""
        start_time = scene['start_time']
        end_time = scene['end_time']
        duration = end_time - start_time

        # Calculate number of segments needed
        num_segments = max(2, int(duration / MAX_SCENE_DURATION))
        segment_duration = duration / num_segments

        split_scenes = []
        for i in range(num_segments):
            seg_start = start_time + (i * segment_duration)
            seg_end = start_time + ((i + 1) * segment_duration)

            # Ensure minimum duration
            if seg_end - seg_start >= MIN_SCENE_DURATION:
                split_scene = scene.copy()
                split_scene.update({
                    'start_time': seg_start,
                    'end_time': seg_end,
                    'quality_score': self._calculate_scene_quality(split_scene)
                })
                split_scenes.append(split_scene)

        return split_scenes

    def _optimize_scene_boundaries(self, scene: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize scene boundaries to focus on the most active part"""
        start_time = scene['start_time']
        end_time = scene['end_time']
        duration = end_time - start_time

        # If scene is already in optimal range, return as is
        if MIN_SCENE_DURATION <= duration <= MAX_SCENE_DURATION:
            scene['quality_score'] = self._calculate_scene_quality(scene)
            return scene

        # For short scenes, try to extend them
        if duration < MIN_SCENE_DURATION:
            extension_needed = MIN_SCENE_DURATION - duration
            # Try to extend both ends equally
            new_start = max(0, start_time - extension_needed / 2)
            new_end = end_time + extension_needed / 2

            scene.update({
                'start_time': new_start,
                'end_time': new_end,
                'quality_score': self._calculate_scene_quality(scene)
            })

        # For long scenes, try to find the most active part
        elif duration > MAX_SCENE_DURATION:
            # For now, just trim to optimal length from the start
            # In a more sophisticated version, we'd analyze activity levels
            scene.update({
                'end_time': start_time + MAX_SCENE_DURATION,
                'quality_score': self._calculate_scene_quality(scene)
            })

        return scene

    def _calculate_scene_quality(self, scene: Dict[str, Any]) -> float:
        """Calculate a quality score for the scene"""
        duration = scene['end_time'] - scene['start_time']
        confidence = scene.get('confidence', 0.5)

        # Get individual detection scores
        visual_score = scene.get('visual_score', 0.0)
        audio_score = scene.get('audio_score', 0.0)
        subtitle_score = scene.get('subtitle_score', 0.0)

        # Duration score (optimal: 10-60 seconds)
        if MIN_SCENE_DURATION <= duration <= MAX_SCENE_DURATION:
            duration_score = 1.0
        elif duration < MIN_SCENE_DURATION:
            duration_score = duration / MIN_SCENE_DURATION
        else:
            duration_score = max(0.1, MAX_SCENE_DURATION / duration)

        # Activity score (weighted combination of detection scores)
        activity_score = (
            DETECTION_WEIGHTS['visual'] * visual_score +
            DETECTION_WEIGHTS['audio'] * audio_score +
            DETECTION_WEIGHTS['subtitle'] * subtitle_score
        )

        # Content score (bonus for subtitle content)
        content_score = 0.5  # Base score
        if scene.get('subtitle_count', 0) > 0:
            content_score = min(1.0, scene['subtitle_count'] / 10.0)

        # Calculate weighted quality score
        quality_score = (
            SCENE_QUALITY_WEIGHTS['activity'] * activity_score +
            SCENE_QUALITY_WEIGHTS['duration'] * duration_score +
            SCENE_QUALITY_WEIGHTS['confidence'] * confidence +
            SCENE_QUALITY_WEIGHTS['content'] * content_score
        )

        return quality_score

    def _calculate_stats(self, scenes: List[Scene], total_duration: float) -> DetectionStats:
        """Calculate detection statistics"""
        if not scenes:
            return DetectionStats(
                total_scenes=0,
                total_duration=0.0,
                avg_scene_duration=0.0,
                min_scene_duration=0.0,
                max_scene_duration=0.0,
                detection_time=0.0,
                processing_time=0.0
            )

        durations = [scene.duration for scene in scenes]

        return DetectionStats(
            total_scenes=len(scenes),
            total_duration=sum(durations),
            avg_scene_duration=sum(durations) / len(durations),
            min_scene_duration=min(durations),
            max_scene_duration=max(durations),
            detection_time=0.0,  # Will be set by caller
            processing_time=0.0  # Will be set by caller
        )

    def _classify_scene_type(self, scene_data: Dict[str, Any]) -> str:
        """Classify scene type based on detection data"""
        # Simple classification based on detection method
        if scene_data.get('subtitle_count', 0) > 0:
            return "dialogue"
        elif scene_data.get('confidence', 0) > 0.8:
            return "action"
        else:
            return "transition"

    def _generate_scene_description(self, scene_data: Dict[str, Any]) -> str:
        """Generate a description for the scene"""
        duration = scene_data['end_time'] - scene_data['start_time']
        confidence = scene_data.get('confidence', 0.0)

        if scene_data.get('subtitle_count', 0) > 0:
            return f"Dialogue scene ({duration:.1f}s, {scene_data['subtitle_count']} subtitles)"
        elif confidence > 0.8:
            return f"High-confidence scene ({duration:.1f}s)"
        else:
            return f"Scene ({duration:.1f}s)"

    def save_results(self, result: SceneDetectionResult, base_filename: str) -> Dict[str, str]:
        """Save results to various formats"""
        output_files = {}

        # Save JSON
        json_path = self.output_dir / f"{base_filename}_scenes.json"
        result.to_json(str(json_path))
        output_files['json'] = str(json_path)

        # Save CSV
        csv_path = self.output_dir / f"{base_filename}_scenes.csv"
        result.to_csv(str(csv_path))
        output_files['csv'] = str(csv_path)

        # Save summary
        summary_path = self.output_dir / f"{base_filename}_summary.txt"
        self._save_summary(result, str(summary_path))
        output_files['summary'] = str(summary_path)

        logger.info(f"Results saved to: {list(output_files.values())}")
        return output_files

    def _save_summary(self, result: SceneDetectionResult, filepath: str) -> None:
        """Save a human-readable summary"""
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("AI Video Clip Detector - Scene Detection Summary\n")
            f.write("=" * 50 + "\n\n")

            f.write(f"Video: {result.video_info.filename}\n")
            f.write(f"Duration: {result.video_info.duration:.2f} seconds\n")
            f.write(f"Resolution: {result.video_info.width}x{result.video_info.height}\n")
            f.write(f"FPS: {result.video_info.fps}\n\n")

            f.write(f"Detection Methods: {', '.join(result.detection_methods)}\n")
            f.write(f"Total Scenes: {result.stats.total_scenes}\n")
            f.write(f"Average Scene Duration: {result.stats.avg_scene_duration:.2f} seconds\n")
            f.write(f"Min Scene Duration: {result.stats.min_scene_duration:.2f} seconds\n")
            f.write(f"Max Scene Duration: {result.stats.max_scene_duration:.2f} seconds\n\n")

            f.write("Scene Details:\n")
            f.write("-" * 30 + "\n")
            for i, scene in enumerate(result.scenes, 1):
                f.write(f"Scene {i}:\n")
                f.write(f"  Time: {scene.start_time:.2f}s - {scene.end_time:.2f}s ({scene.duration:.2f}s)\n")
                f.write(f"  Type: {scene.scene_type}\n")
                f.write(f"  Confidence: {scene.features.confidence:.2f}\n")
                if scene.description:
                    f.write(f"  Description: {scene.description}\n")
                f.write("\n")
