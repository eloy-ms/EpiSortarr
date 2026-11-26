import logging
import os
from pathlib import Path
import re
import threading
import wave

from episode_sorter.config import release_memory

logger = logging.getLogger(__name__)


def clean_hallucination_loops(text: str) -> str:
    """Detect and collapse runaway Whisper repetition loops (e.g. 'No! Please! No! Please!' repeating)."""
    if not text:
        return ""
    # Collapse phrases of 1-6 words repeated 3 or more times consecutively
    cleaned = re.sub(r'((?:[A-Za-z0-9!\?,\'\.]+\s*){1,6}?)(?:\1){3,}', r'\1', text)
    # Collapse single character or syllable loops
    cleaned = re.sub(r'(\b\w+\b)(?:\s+\1){4,}', r'\1', cleaned)
    return cleaned.strip()


def read_wav_16k_mono(wav_path: Path):
    """Read a 16kHz 16-bit PCM WAV into a normalized float32 numpy array [-1.0, 1.0]."""
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width: {sampwidth}")

        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=1)

        return data


class Transcriber:
    def __init__(self, model_size: str = "base.en", device: str = "auto"):
        self.model_size = model_size
        self.device = device
        self._backend: str | None = None
        self._ov_pipeline = None
        self._whisper_model = None
        self.device_name: str = "CPU"
        self._infer_lock = threading.Lock()

    def _init_model(self):
        if self._backend is not None:
            return

        use_gpu = self.device in ("gpu", "auto")
        if use_gpu:
            try:
                import openvino as ov
                import openvino_genai as ov_genai
                from huggingface_hub import snapshot_download

                core = ov.Core()
                if "GPU" in core.available_devices:
                    cache_dir = os.getenv("OPENVINO_CACHE_DIR", "/root/.cache/openvino_cache")
                    os.makedirs(cache_dir, exist_ok=True)
                    gpu_name = core.get_property("GPU", "FULL_DEVICE_NAME")
                    self.device_name = f"Intel Arc GPU ({gpu_name})"

                    ov_model_map = {
                        "tiny.en": "OpenVINO/whisper-tiny.en-fp16-ov",
                        "tiny": "OpenVINO/whisper-tiny-fp16-ov",
                        "base.en": "OpenVINO/whisper-base.en-fp16-ov",
                        "base": "OpenVINO/whisper-base-fp16-ov",
                        "small.en": "OpenVINO/whisper-small.en-fp16-ov",
                        "small": "OpenVINO/whisper-small-fp16-ov",
                        "medium.en": "OpenVINO/whisper-medium.en-fp16-ov",
                        "medium": "OpenVINO/whisper-medium-fp16-ov",
                    }
                    repo_id = ov_model_map.get(self.model_size, "OpenVINO/whisper-base.en-fp16-ov")
                    logger.info(f"Downloading/Loading OpenVINO Whisper model '{repo_id}' for {self.device_name}...")
                    model_dir = snapshot_download(repo_id)

                    logger.info(f"Compiling WhisperPipeline on {self.device_name}...")
                    self._ov_pipeline = ov_genai.WhisperPipeline(model_dir, "GPU", CACHE_DIR=cache_dir)
                    self._backend = "openvino_gpu"
                    logger.info(f"Successfully loaded Whisper on {self.device_name}!")
                    return
            except Exception as e:
                logger.warning(f"Could not initialize OpenVINO GPU backend ({e}). Falling back to CPU...")

        # Fallback to faster-whisper CPU
        from faster_whisper import WhisperModel

        self.device_name = "CPU (faster-whisper)"
        logger.info(f"Loading faster-whisper on CPU ({self.model_size})...")
        self._whisper_model = WhisperModel(
            self.model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=min(8, os.cpu_count() or 4),
        )
        self._backend = "cpu"

    def unload(self):
        """Release model weights and reclaim memory."""
        self._ov_pipeline = None
        self._whisper_model = None
        self._backend = None
        release_memory()

    def transcribe(self, wav_path: Path, initial_prompt: str | None = None) -> str:
        """Transcribe audio WAV and return text (thread-safe for shared GPU instance)."""
        self._init_model()

        if self._backend == "openvino_gpu":
            audio = read_wav_16k_mono(wav_path)
            with self._infer_lock:
                cfg = self._ov_pipeline.get_generation_config()
                cfg.repetition_penalty = 1.2
                if initial_prompt:
                    cfg.initial_prompt = initial_prompt
                res = self._ov_pipeline.generate(audio, cfg)
            return clean_hallucination_loops(str(res).strip())

        with self._infer_lock:
            segments, _ = self._whisper_model.transcribe(
                str(wav_path),
                beam_size=1,
                language="en",
                condition_on_previous_text=False,
                initial_prompt=initial_prompt,
            )
            text_parts = [segment.text.strip() for segment in segments if segment.text.strip()]
        return clean_hallucination_loops(" ".join(text_parts))
