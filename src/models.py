"""
Data models for scene detection results
"""

import json
import csv
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class VideoInfo(BaseModel):
    """Video file information"""
    filepath: str
    filename: str
    duration: float
    fps: float
    width: int
    height: int
    total_frames: int
    audio_channels: Optional[int] = None
    audio_sample_rate: Optional[int] = None


class SceneFeatures(BaseModel):
    """Features detected in a scene"""
    visual_score: float = 0.0
    audio_score: float = 0.0
    subtitle_score: float = 0.0
    combined_score: float = 0.0
    confidence: float = 0.0


class Scene(BaseModel):
    """Individual scene information"""
    start_time: float
    end_time: float
    duration: float
    start_frame: int
    end_frame: int
    features: SceneFeatures
    scene_type: str = "unknown"
    description: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return self.model_dump()

    def to_json(self) -> str:
        """Convert to JSON string"""
        return self.model_dump_json()


class DetectionStats(BaseModel):
    """Detection statistics"""
    total_scenes: int
    total_duration: float
    avg_scene_duration: float
    min_scene_duration: float
    max_scene_duration: float
    detection_time: float
    processing_time: float


class SceneDetectionResult(BaseModel):
    """Complete scene detection result"""
    video_info: VideoInfo
    scenes: List[Scene]
    stats: DetectionStats
    detection_methods: List[str]
    created_at: datetime = Field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return self.model_dump()

    def to_json(self, filepath: str) -> None:
        """Save the result to a JSON file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.model_dump(), f, indent=2, ensure_ascii=False, default=str)

    def to_csv(self, filepath: str) -> None:
        """Save the result to a CSV file"""
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # Write header
            writer.writerow([
                'Scene', 'Start Time', 'End Time', 'Duration',
                'Start Frame', 'End Frame', 'Visual Score', 'Audio Score',
                'Subtitle Score', 'Combined Score', 'Confidence', 'Scene Type'
            ])

            # Write scene data
            for i, scene in enumerate(self.scenes, 1):
                writer.writerow([
                    i,
                    scene.start_time,
                    scene.end_time,
                    scene.duration,
                    scene.start_frame,
                    scene.end_frame,
                    scene.features.visual_score,
                    scene.features.audio_score,
                    scene.features.subtitle_score,
                    scene.features.combined_score,
                    scene.features.confidence,
                    scene.scene_type
                ])

    def get_scene_at_time(self, time: float) -> Optional[Scene]:
        """Get scene at specific time"""
        for scene in self.scenes:
            if scene.start_time <= time <= scene.end_time:
                return scene
        return None

    def get_scenes_in_range(self, start_time: float, end_time: float) -> List[Scene]:
        """Get scenes within time range"""
        return [
            scene for scene in self.scenes
            if (scene.start_time <= end_time and scene.end_time >= start_time)
        ]
