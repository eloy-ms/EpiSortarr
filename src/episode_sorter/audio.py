import subprocess
import tempfile
from pathlib import Path


def get_video_duration(video_path: Path) -> float:
    """Return video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(res.stdout.strip())
    except (subprocess.CalledProcessError, ValueError):
        return 0.0


def get_video_info(video_path: Path) -> dict:
    """Return video duration, bitrate, size, audio tracks, max audio channels, and subtitle count."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "stream=index,codec_type,channels:format=duration,size,bit_rate",
        "-of", "json",
        str(video_path),
    ]
    try:
        import json
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(res.stdout)
        streams = data.get("streams", [])
        a_streams = [s for s in streams if s.get("codec_type") == "audio"]
        sub_streams = [s for s in streams if s.get("codec_type") == "subtitle"]
        max_ch = max([int(s.get("channels", 0)) for s in a_streams]) if a_streams else 0

        fmt = data.get("format", {})
        duration = float(fmt.get("duration", 0.0) or 0.0)
        size_bytes = int(fmt.get("size", 0) or 0)
        if size_bytes == 0:
            try:
                size_bytes = video_path.stat().st_size
            except Exception:
                pass

        bitrate = (size_bytes * 8.0) / duration if duration > 0 else 0.0

        return {
            "duration": duration,
            "duration_min": round(duration / 60.0, 1),
            "bit_rate": bitrate,
            "bitrate_mbps": round(bitrate / 1_000_000.0, 1),
            "size_gb": round(size_bytes / (1024.0**3), 2),
            "audio_tracks": len(a_streams),
            "audio_channels": max_ch,
            "subtitle_tracks": len(sub_streams),
        }
    except Exception:
        duration = get_video_duration(video_path)
        size_bytes = 0
        try:
            size_bytes = video_path.stat().st_size
        except Exception:
            pass
        bitrate = (size_bytes * 8.0) / duration if duration > 0 else 0.0
        return {
            "duration": duration,
            "duration_min": round(duration / 60.0, 1),
            "bit_rate": bitrate,
            "bitrate_mbps": round(bitrate / 1_000_000.0, 1),
            "size_gb": round(size_bytes / (1024.0**3), 2),
            "audio_tracks": 1,
            "audio_channels": 2,
            "subtitle_tracks": 0,
        }


def extract_audio_slice(
    video_path: Path,
    start_min: float = 5.0,
    duration_min: float = 13.0,
    output_wav: Path | None = None,
) -> Path:
    """Extract a mono 16kHz PCM WAV slice from a video file."""
    start_sec = int(start_min * 60)
    duration_sec = int(duration_min * 60)

    total_duration = get_video_duration(video_path)
    if total_duration > 0 and start_sec >= total_duration:
        # If video is shorter than the desired start point, adapt
        start_sec = max(0, int(total_duration * 0.1))
        duration_sec = min(duration_sec, max(60, int(total_duration * 0.8)))

    if output_wav is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        output_wav = Path(tmp.name)
        tmp.close()

    cmd = [
        "ffmpeg",
        "-y",
        "-ss", str(start_sec),
        "-t", str(duration_sec),
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(output_wav),
    ]

    subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    return output_wav


def extract_dual_audio_slices(
    video_path: Path,
    w1_start_min: float = 3.0,
    w1_duration_min: float = 7.5,
    w2_start_min: float = 18.0,
    w2_duration_min: float = 7.5,
) -> tuple[Path, Path]:
    """Extract two separate mono 16kHz PCM WAV slices (opening act + mid episode) from a video file."""
    total_dur = get_video_duration(video_path)
    total_min = total_dur / 60.0 if total_dur > 0 else 45.0

    # Adapt Window 1: ensure start < total_min
    w1_start = min(w1_start_min, max(0.0, total_min * 0.05))
    w1_dur = min(w1_duration_min, max(3.0, total_min * 0.35))

    # Adapt Window 2: ensure it sits in the middle/latter half without exceeding total_min
    if total_min <= 25.0:
        # Shorter content (e.g. 20-min animation/sitcom)
        w2_start = max(w1_start + w1_dur + 0.5, total_min * 0.50)
        w2_dur = min(w2_duration_min, max(2.5, total_min - w2_start - 0.5))
    else:
        # Standard 40-50 min drama
        w2_start = max(w1_start + w1_dur + 1.0, min(w2_start_min, total_min * 0.45))
        w2_dur = min(w2_duration_min, max(3.0, total_min - w2_start - 1.0))

    wav1 = extract_audio_slice(video_path, start_min=w1_start, duration_min=w1_dur)
    wav2 = extract_audio_slice(video_path, start_min=w2_start, duration_min=w2_dur)
    return wav1, wav2
