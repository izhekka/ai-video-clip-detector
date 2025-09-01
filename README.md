# AI Video Clip Detector

An intelligent Python agent for detecting and segmenting video clips/scenes from long video files using multi-modal analysis (visual, audio, and subtitle data).

## Features

- **Multi-modal Scene Detection**: Combines visual, audio, and subtitle analysis for robust scene segmentation
- **Visual Detection**: Frame difference analysis, color histogram changes, motion detection
- **Audio Detection**: Silence detection, music/speech separation, audio energy analysis
- **Subtitle Detection**: Subtitle timing analysis, dialog gap detection, scene boundary inference
- **Smart Scene Optimization**: Automatically optimizes scene boundaries to focus on the most attractive/active parts
- **Configurable Scene Lengths**: Default 10-60 second scenes with customizable constraints
- **Quality Scoring**: Intelligent scoring system that balances activity, duration, and content richness
- **Flexible Output**: JSON, CSV, and human-readable summary formats
- **Easy to Use**: Simple command-line interface with minimal configuration

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd ai-video-clip-detector
   ```

2. **Create a virtual environment**:
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install the package**:
   ```bash
   pip install .
   ```

## Usage

### Command Line Interface

**Basic Usage**:
```bash
python main.py path/to/video.mp4
```

**With Subtitle File**:
```bash
python main.py path/to/video.mp4 --subtitles path/to/subtitles.srt
```

**Custom Output Directory**:
```bash
python main.py video.mp4 --subtitles subs.srt --output results/
```

**Verbose Logging**:
```bash
python main.py video.mp4 --log-level DEBUG
```

### Programmatic Usage

```python
from src.processor import SceneProcessor
from src.models import SceneDetectionResult

# Initialize processor
processor = SceneProcessor("output_directory")

# Detect scenes
result = processor.detect_scenes(
    video_path="path/to/video.mp4",
    subtitle_path="path/to/subtitles.srt"  # Optional
)

# Save results
output_files = processor.save_results(result, "video_name")

# Access results
print(f"Found {len(result.scenes)} scenes")
for scene in result.scenes:
    print(f"Scene: {scene.start_time:.2f}s - {scene.end_time:.2f}s")
    print(f"  Visual: {scene.features.visual_score:.2f}, Audio: {scene.features.audio_score:.2f}, Subtitle: {scene.features.subtitle_score:.2f}")
    print(f"  Combined Score: {scene.features.combined_score:.2f}, Type: {scene.scene_type}")

## Supported Formats

### Video Formats
- MP4, AVI, MOV, MKV, WMV, FLV, WebM

### Subtitle Formats
- SRT, VTT, ASS, SSA

## Output Files

The detector generates three types of output files:

1. **JSON** (`*_scenes.json`): Complete structured data with all scene information
2. **CSV** (`*_scenes.csv`): Tabular format with scene details including:
   - Timing information (start/end times, duration)
   - Detection scores (visual, audio, subtitle, combined)
   - Confidence levels and scene types
3. **Summary** (`*_summary.txt`): Human-readable summary with scene details

## Configuration

The detector uses sensible defaults but can be customized by modifying `src/settings.py`:

- **Scene Length Constraints**:
  - `MIN_SCENE_DURATION`: 10 seconds (minimum scene length)
  - `MAX_SCENE_DURATION`: 60 seconds (maximum scene length)
  - `SCENE_SPLIT_THRESHOLD`: 120 seconds (split longer scenes)
- **Detection Weights**: Balance between visual (40%), audio (30%), and subtitle (30%) detection
- **Quality Scoring**: Weights for activity (40%), duration (20%), confidence (30%), and content (10%)
- **Visual Detection**: Frame difference thresholds, color histogram sensitivity
- **Audio Detection**: Silence thresholds, energy analysis parameters
- **Subtitle Detection**: Gap thresholds, duration constraints

## Project Structure

```
ai-video-clip-detector/
├── src/
│   ├── __init__.py          # Main package exports
│   ├── settings.py          # Configuration settings
│   ├── models.py            # Pydantic data models
│   ├── utils.py             # Utility functions
│   ├── detectors.py         # Scene detection algorithms
│   └── processor.py         # Main orchestration logic
├── main.py                  # Command-line interface
├── requirements.txt         # Python dependencies
├── setup.py                 # Package installation
├── README.md               # This file
└── test_simple.py          # Simple test script
```

## Dependencies

- **Core**: Python 3.11+, Pydantic, NumPy, Pandas
- **Video Processing**: OpenCV, FFmpeg-python
- **Audio Processing**: Librosa, Pydub
- **Machine Learning**: Scikit-learn, Scenedetect
- **Utilities**: Matplotlib, Seaborn, TQDM

## Testing

Run the simple test to verify everything works:

```bash
python test_simple.py
```

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Troubleshooting

### Common Issues

1. **FFmpeg not found**: Install FFmpeg on your system
2. **Audio processing errors**: Ensure audio codecs are supported
3. **Memory issues**: Reduce frame sample rate for large videos
4. **Import errors**: Ensure virtual environment is activated

### Performance Tips

- Use SSD storage for faster video processing
- Adjust frame sample rate for large videos
- Consider using subtitle files for better accuracy and scene detection
- Process videos in smaller chunks if memory is limited
- The detector automatically optimizes scene selection to focus on the most engaging content
