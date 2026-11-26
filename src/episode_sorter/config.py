import os
from pathlib import Path
from dotenv import load_dotenv

# Load from .env if present
env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if env_path.is_file():
    load_dotenv(env_path)
else:
    load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base.en")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
AUDIO_START_MIN = float(os.getenv("AUDIO_START_MIN", "3.0"))
AUDIO_DURATION_MIN = float(os.getenv("AUDIO_DURATION_MIN", "13.0"))
MIN_DURATION = int(os.getenv("MIN_DURATION", "20"))
MAX_DURATION = int(os.getenv("MAX_DURATION", "70"))
MIN_BITRATE_MBPS = float(os.getenv("MIN_BITRATE_MBPS", "10.0"))
MIN_AUDIO_TRACKS = int(os.getenv("MIN_AUDIO_TRACKS", "1"))
MIN_AUDIO_CHANNELS = int(os.getenv("MIN_AUDIO_CHANNELS", "0"))
EXCLUDE_KEYWORDS = os.getenv("EXCLUDE_KEYWORDS", "audiobook, blooper, featurette, extra, interview, behind the scenes, music, deleted")
DEVICE = os.getenv("DEVICE", "auto")
DEFAULT_CONCURRENCY = int(os.getenv("DEFAULT_CONCURRENCY", "2"))
DEFAULT_BLOCK_DIAGONAL = os.getenv("DEFAULT_BLOCK_DIAGONAL", "true").lower() in ("true", "1", "yes")
DEFAULT_DUAL_WINDOW = os.getenv("DEFAULT_DUAL_WINDOW", "true").lower() in ("true", "1", "yes")
WINDOW_1_START_MIN = float(os.getenv("WINDOW_1_START_MIN", "3.0"))
WINDOW_1_DURATION_MIN = float(os.getenv("WINDOW_1_DURATION_MIN", "8.0"))
WINDOW_2_START_MIN = float(os.getenv("WINDOW_2_START_MIN", "16.0"))
WINDOW_2_DURATION_MIN = float(os.getenv("WINDOW_2_DURATION_MIN", "8.0"))
DEFAULT_OCR_CREDITS = os.getenv("DEFAULT_OCR_CREDITS", "true").lower() in ("true", "1", "yes")
OCR_TAIL_SECONDS = float(os.getenv("OCR_TAIL_SECONDS", "60.0"))
OCR_SAMPLE_INTERVAL = float(os.getenv("OCR_SAMPLE_INTERVAL", "1.0"))

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "9921"))

# Base media directory inside container for folder browsing
_default_data_dir = "/data/remuxes" if Path("/data/remuxes").exists() else "."
DATA_DIR = Path(os.getenv("DATA_DIR", _default_data_dir))


def release_memory() -> None:
    """Force Python garbage collection and return freed C/C++ heap pages to the OS."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


