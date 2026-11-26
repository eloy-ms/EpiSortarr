import difflib
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from episode_sorter.config import release_memory
from episode_sorter.tmdb import EpisodeInfo

logger = logging.getLogger("episode_sorter.ocr")


class GpuOcrEngine:
    """Hardware-accelerated OCR engine supporting Intel Arc dGPU (OpenVINO) and NVIDIA CUDA."""
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def unload_instance(cls):
        """Release cached OCR models and reclaim heap memory."""
        if cls._instance is not None:
            cls._instance.ocr_engine = None
            cls._instance = None
            release_memory()

    def __init__(self):
        self.device_name = "CPU (Tesseract)"
        self.ocr_engine = None
        self._init_backend()

    def _init_backend(self):
        # Skip heavy GPU checks immediately when rapidocr_openvino is not installed
        if importlib.util.find_spec("rapidocr_openvino") is None:
            self.ocr_engine = None
            self.device_name = "CPU (Tesseract)"
            logger.info("rapidocr_openvino not installed; using CPU Tesseract OCR fallback")
            return

        # 1. Try Intel Arc GPU via a single shared OpenVINO Core
        try:
            import openvino as ov
            shared_core = ov.Core()
            if "GPU" in shared_core.available_devices:
                sys.modules["openvino.runtime"] = ov
                import rapidocr_openvino.utils.infer_engine as infer_mod

                cache_dir = Path(os.getenv("OPENVINO_CACHE_DIR", "/root/.cache/openvino_cache"))
                cache_dir.mkdir(parents=True, exist_ok=True)
                shared_core.set_property("GPU", {"CACHE_DIR": str(cache_dir)})

                class GpuOpenVINOInferSession:
                    def __init__(self, config):
                        p = Path(config["model_path"])
                        if not p.is_file():
                            raise FileNotFoundError(f"{p} is not a file.")
                        model_onnx = shared_core.read_model(str(p))
                        compile_model = shared_core.compile_model(model=model_onnx, device_name="GPU")
                        self.session = compile_model.create_infer_request()

                    def __call__(self, input_content):
                        self.session.infer(inputs=[input_content])
                        return self.session.get_output_tensor().data

                infer_mod.OpenVINOInferSession = GpuOpenVINOInferSession
                from rapidocr_openvino import RapidOCR
                self.ocr_engine = RapidOCR(use_cls=False)
                gpu_name = shared_core.get_property("GPU", "FULL_DEVICE_NAME")
                self.device_name = f"Intel Arc GPU ({gpu_name})"
                logger.info(f"Initialized GPU OCR backend on {self.device_name}")
                return
        except Exception as e:
            logger.warning(f"Failed to initialize OpenVINO GPU OCR: {e}")

        # 2. Only check PyTorch CUDA when NVIDIA device/CLI is actually present (avoids ~480 MB torch load)
        if os.path.exists("/dev/nvidia0") or shutil.which("nvidia-smi"):
            try:
                import torch
                if torch.cuda.is_available():
                    from rapidocr_openvino import RapidOCR
                    self.ocr_engine = RapidOCR(use_cls=False)
                    self.device_name = f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})"
                    logger.info(f"Initialized GPU OCR backend on {self.device_name}")
                    return
            except Exception as e:
                logger.warning(f"Failed to initialize CUDA OCR: {e}")

        # 3. Fallback to CPU Tesseract
        self.ocr_engine = None
        self.device_name = "CPU (Tesseract)"
        logger.info("Using CPU Tesseract OCR fallback")

    def run_ocr_on_frames(self, frame_paths: list[str]) -> list[str]:
        """Run OCR over multiple frame images, using GPU engine if available."""
        all_lines: list[str] = []

        if self.ocr_engine is not None:
            import cv2
            for p in frame_paths:
                try:
                    img = cv2.imread(p)
                    if img is not None:
                        res, _ = self.ocr_engine(img)
                        if res:
                            for item in res:
                                text = str(item[1]).strip()
                                if len(text) >= 3:
                                    # Normalize characters
                                    clean = re.sub(r"[^a-zA-Z0-9\s]", " ", text).strip()
                                    if clean:
                                        all_lines.append(clean)
                except Exception as e:
                    logger.debug(f"Frame OCR error on {p}: {e}")
            return all_lines

        # Fallback to Tesseract multithreaded CPU
        from PIL import Image
        import pytesseract

        def process_frame(path: str) -> list[str]:
            try:
                text = pytesseract.image_to_string(Image.open(path), config="--psm 11")
                lines = [
                    re.sub(r"[^a-zA-Z0-9\s]", " ", line).strip()
                    for line in text.splitlines()
                ]
                return [line for line in lines if len(line) >= 4]
            except Exception:
                return []

        with ThreadPoolExecutor(max_workers=8) as executor:
            for frame_lines in executor.map(process_frame, frame_paths):
                all_lines.extend(frame_lines)

        return all_lines


def get_video_duration(video_path: Path) -> float:
    """Retrieve video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()
        return float(out)
    except Exception as e:
        logger.warning(f"Failed to get video duration for {video_path}: {e}")
        return 0.0


def get_credits_window(video_path: Path, tail_seconds: float = 60.0) -> tuple[float, float]:
    """Determine the optimal start time and duration for closing credits extraction."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-show_chapters",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode()
        data = json.loads(out)
        duration = float(data.get("format", {}).get("duration", 0.0))
        chapters = data.get("chapters", [])
        if chapters and duration > 0:
            last_ch = chapters[-1]
            ch_start = float(last_ch.get("start_time", 0.0))
            ch_end = float(last_ch.get("end_time", duration))
            # If the last chapter begins in the final 120s and lasts at least 15s, it is the closing credits crawl
            if (duration - ch_start) <= 120.0 and (ch_end - ch_start) >= 15.0:
                start_time = max(0.0, ch_start - 4.0)
                return start_time, duration
        start_time = max(0.0, duration - tail_seconds)
        return start_time, duration
    except Exception as e:
        logger.warning(f"Failed to inspect credits window for {video_path}: {e}")
        duration = get_video_duration(video_path)
        return max(0.0, duration - tail_seconds), duration


def extract_tail_ocr_text(
    video_path: Path,
    tail_seconds: float = 60.0,
    sample_interval: float = 1.0,
) -> str:
    """Extract frames from the closing window of the video and perform GPU-accelerated OCR.
    
    Closing credits are typically displayed over a solid background in the final
    60-120 seconds of an episode and list episodic guest stars and co-stars.
    """
    start_time, duration = get_credits_window(video_path, tail_seconds)
    if duration <= 0:
        return ""

    engine = GpuOcrEngine.get_instance()
    logger.info(
        f"Extracting closing credits OCR frames from {video_path.name} "
        f"({start_time:.1f}s to {duration:.1f}s, every {sample_interval}s) using {engine.device_name}..."
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        frame_pattern = os.path.join(tmpdir, "frame_%04d.png")
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            str(start_time),
            "-i",
            str(video_path),
            "-vf",
            f"fps=1/{sample_interval},scale=1280:-1",
            frame_pattern,
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        except Exception as e:
            logger.warning(f"ffmpeg frame extraction failed for {video_path}: {e}")
            return ""

        frame_files = [
            os.path.join(tmpdir, f)
            for f in sorted(os.listdir(tmpdir))
            if f.endswith(".png")
        ]
        if not frame_files:
            return ""

        all_lines = engine.run_ocr_on_frames(frame_files)

        ocr_content = " ".join(all_lines).lower()
        normalized_content = re.sub(r"\s+", " ", ocr_content).strip()
        logger.info(
            f"OCR completed for {video_path.name}: extracted {len(frame_files)} frames, "
            f"{len(normalized_content.split())} words."
        )
        return normalized_content


def is_valid_person_name(name: str) -> bool:
    """Validate that a credit name looks like a legitimate full person name."""
    cleaned = name.strip()
    if len(cleaned) < 6:
        return False
    parts = cleaned.split()
    if len(parts) < 2:
        return False
    if any(len(p) < 3 for p in parts if p.lower() not in ("de", "da", "la", "le", "van", "von")):
        return False
    return True


def normalize_person_name(name: str) -> str:
    """Normalize names by removing punctuation and collapsing whitespace."""
    clean = re.sub(r"[^a-zA-Z0-9\s]", " ", name).lower()
    return re.sub(r"\s+", " ", clean).strip()


def match_name_fuzzy(name: str, ocr_text: str, threshold: float = 0.86) -> tuple[bool, float]:
    """Fuzzy match person name against OCR text to tolerate minor character misreads."""
    norm_name = normalize_person_name(name)
    if not norm_name:
        return False, 0.0

    # 1. Exact regex word match (fast path)
    if re.search(rf"\b{re.escape(norm_name)}\b", ocr_text):
        return True, 1.0

    # 2. Sliding window fuzzy matching using difflib
    ocr_words = ocr_text.split()
    target_words = norm_name.split()
    n = len(target_words)
    if n == 0 or len(ocr_words) < n:
        return False, 0.0

    best_ratio = 0.0
    for win_len in (n, n + 1):
        for i in range(len(ocr_words) - win_len + 1):
            window = " ".join(ocr_words[i:i + win_len])
            if abs(len(window) - len(norm_name)) <= 4:
                ratio = difflib.SequenceMatcher(None, norm_name, window).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    if ratio >= threshold:
                        return True, ratio

    return False, best_ratio


def match_credits_against_candidates(
    ocr_text: str,
    candidate_episodes: list[EpisodeInfo],
) -> dict[int, list[str]]:
    """Match OCR text strictly against episodic guest stars / co-stars.
    
    NOTE: Crew members (Writers, Directors, Story Editors) are strictly EXCLUDED
    from closing credits OCR matching. In television production, staff writers almost
    always hold season-long corporate titles (e.g. Executive Story Editor, Story Editor,
    Producer) in the closing crawl of EVERY episode, while TMDB only lists them on
    the specific episode(s) they scripted. Matching crew from closing credits therefore
    causes severe false-positive locks. Only genuine episodic guest stars are matched.
    """
    if not ocr_text:
        return {}

    matches: dict[int, list[str]] = {}

    for ep in candidate_episodes:
        ep_matches: list[str] = []

        # Strictly match episodic guest stars only
        for guest_star in ep.guest_stars:
            if is_valid_person_name(guest_star):
                ok, ratio = match_name_fuzzy(guest_star, ocr_text, threshold=0.86)
                if ok:
                    ep_matches.append(f"Guest: {guest_star}")

        if ep_matches:
            matches[ep.episode_number] = ep_matches

    return matches


def compute_credit_boosts(
    file_ocr_matches: dict[int, list[str]],
    block_episodes: list[EpisodeInfo],
) -> tuple[dict[int, float], list[str]]:
    """Compute logit boosts and human-readable evidence for candidate episodes.
    
    If a matched guest star is exclusive to a single episode within this candidate block,
    it receives an exclusive boost (+6.0). If shared across multiple candidates, each receives a smaller boost (+1.5).
    """
    if not file_ocr_matches:
        return {}, []

    # Map each matched person name to how many episodes in this block feature them
    person_occurrence_count: dict[str, int] = {}
    for ep in block_episodes:
        for g in ep.guest_stars:
            raw_name = g.strip()
            if is_valid_person_name(raw_name):
                name = normalize_person_name(raw_name)
                person_occurrence_count[name] = person_occurrence_count.get(name, 0) + 1

    boosts: dict[int, float] = {}
    evidence: list[str] = []

    for ep_num, matched_items in file_ocr_matches.items():
        total_boost = 0.0
        for item in matched_items:
            raw_person_name = item.split(":", 1)[-1].strip()
            person_name = normalize_person_name(raw_person_name)
            occurrences = person_occurrence_count.get(person_name, 1)

            if occurrences == 1:
                # Decisive ground-truth match! Exclusive to this candidate episode.
                total_boost += 6.0
                evidence.append(f"{item} (Exclusive to E{ep_num:02d})")
            else:
                total_boost += 1.5
                evidence.append(f"{item} (Shared across {occurrences} eps)")

        boosts[ep_num] = total_boost

    return boosts, evidence


def resolve_ocr_candidates(
    files: list[Path],
    candidate_episodes: list[EpisodeInfo],
    tail_seconds: float = 60.0,
    sample_interval: float = 1.0,
    log_fn=None,
) -> tuple[dict[Path, tuple[EpisodeInfo, list[str]]], dict[Path, dict[int, float]], dict[Path, list[str]]]:
    """Scan closing credits OCR on files and identify uniquely resolved episodes.
    
    Returns:
        resolved_files: dict mapping file Path to (EpisodeInfo, credit_evidence_list)
        file_boosts: dict mapping file Path to {episode_number: boost_float}
        file_evidence: dict mapping file Path to list of evidence strings
    """
    file_boosts: dict[Path, dict[int, float]] = {}
    file_evidence: dict[Path, list[str]] = {}
    resolved_files: dict[Path, tuple[EpisodeInfo, list[str]]] = {}

    ep_by_num = {ep.episode_number: ep for ep in candidate_episodes}

    # 1. OCR scan all files in this batch
    raw_file_matches: dict[Path, dict[int, list[str]]] = {}
    for fp in files:
        try:
            ocr_text = extract_tail_ocr_text(
                fp,
                tail_seconds=tail_seconds,
                sample_interval=sample_interval,
            )
            if ocr_text:
                raw_matches = match_credits_against_candidates(ocr_text, candidate_episodes)
                if raw_matches:
                    raw_file_matches[fp] = raw_matches
        except Exception as e:
            logger.warning(f"Error extracting credits OCR for {fp.name}: {e}")

    # Cross-file exclusivity check:
    # If a credit string appears in > 1 file in this batch, it is recurring/shared and NOT exclusive
    credit_file_counts: dict[str, int] = {}
    for fp, matches in raw_file_matches.items():
        for ep_num, item_list in matches.items():
            for item in item_list:
                credit_file_counts[item] = credit_file_counts.get(item, 0) + 1

    for fp, matches in raw_file_matches.items():
        filtered_matches: dict[int, list[str]] = {}
        for ep_num, item_list in matches.items():
            clean_items = [item for item in item_list if credit_file_counts.get(item, 1) == 1]
            if clean_items:
                filtered_matches[ep_num] = clean_items

        if filtered_matches:
            b_dict, ev_list = compute_credit_boosts(filtered_matches, candidate_episodes)
            if b_dict:
                file_boosts[fp] = b_dict
            if ev_list:
                file_evidence[fp] = ev_list

    # 2. Identify exclusive claims
    # An exclusive credit gives >= 6.0 boost. Check if a file has an exclusive claim on an episode.
    exclusive_claims: dict[int, list[tuple[Path, list[str]]]] = {}
    for fp, b_dict in file_boosts.items():
        excl_eps = [
            ep_num for ep_num, boost in b_dict.items()
            if boost >= 6.0
        ]
        # A file must exclusively point to ONE candidate episode within this block
        if len(excl_eps) == 1:
            ep_num = excl_eps[0]
            exclusive_ev = [
                ev for ev in file_evidence.get(fp, [])
                if f"Exclusive to E{ep_num:02d}" in ev
            ]
            exclusive_claims.setdefault(ep_num, []).append((fp, exclusive_ev))

    assigned_eps: set[int] = set()
    for ep_num, claimants in exclusive_claims.items():
        # EXACTLY one file must claim this episode
        if len(claimants) == 1:
            fp, ev = claimants[0]
            if ep_num in ep_by_num:
                resolved_files[fp] = (ep_by_num[ep_num], ev or file_evidence.get(fp, []))
                assigned_eps.add(ep_num)
                if log_fn:
                    ev_str = ", ".join(resolved_files[fp][1][:2])
                    log_fn(f"🏷️ OCR Lock: {fp.name} -> E{ep_num:02d} ({ep_by_num[ep_num].name}) [{ev_str}]", level="success")

    # 3. Constraint elimination within candidate block
    # Only apply elimination if at least 2 files were already positively confirmed by OCR
    unassigned_files = [f for f in files if f not in resolved_files]
    unassigned_eps = [ep for ep in candidate_episodes if ep.episode_number not in assigned_eps]

    if len(unassigned_files) == 1 and len(unassigned_eps) == 1 and len(resolved_files) >= 2:
        last_fp = unassigned_files[0]
        last_ep = unassigned_eps[0]
        ev_msg = [f"Assigned by elimination ({len(resolved_files)}/{len(files)} other disc episodes locked via OCR)"]
        resolved_files[last_fp] = (last_ep, ev_msg)
        assigned_eps.add(last_ep.episode_number)
        if log_fn:
            log_fn(f"🧩 Elimination Lock: {last_fp.name} -> E{last_ep.episode_number:02d} ({last_ep.name}) [{ev_msg[0]}]", level="success")

    return resolved_files, file_boosts, file_evidence


def resolve_duration_candidates(
    files: list[Path],
    candidate_episodes: list[EpisodeInfo],
    file_durations: dict[Path, float] | None = None,
    log_fn=None,
) -> tuple[dict[Path, tuple[EpisodeInfo, list[str]]], list[Path], list[EpisodeInfo]]:
    """Enforce the delta >= 2 min runtime constraint before transcription.
    
    If a candidate block contains an episode whose TMDB runtime differs by >= 2.0 min
    from other candidate episodes in the block, and exactly one file matches its duration
    (within 1.0 min) while all other files differ by >= 1.5 min, that file is locked
    with 100% confidence, skipping Whisper transcription.
    
    Returns:
        resolved_files: dict mapping file Path to (EpisodeInfo, evidence_list)
        remaining_files: list of files that still need resolution
        remaining_episodes: list of candidate episodes still unassigned
    """
    resolved: dict[Path, tuple[EpisodeInfo, list[str]]] = {}
    valid_eps = [e for e in candidate_episodes if e.runtime and e.runtime > 0]
    if len(valid_eps) < 2 or not files:
        return resolved, files, candidate_episodes

    durs = dict(file_durations or {})
    for fp in files:
        if fp not in durs:
            dur_sec = get_video_duration(fp)
            if dur_sec > 0:
                durs[fp] = dur_sec / 60.0

    assigned_files: set[Path] = set()
    assigned_eps: set[int] = set()

    for ep in valid_eps:
        other_eps = [o for o in valid_eps if o.episode_number != ep.episode_number]
        runtime_diffs = [abs(ep.runtime - o.runtime) for o in other_eps]
        # TMDB runtime must differ by >= 2.0 min from ALL other candidate episodes in this block
        if not runtime_diffs or min(runtime_diffs) < 2.0:
            continue

        matching_files: list[Path] = []
        for fp in files:
            d = durs.get(fp, 0.0)
            if d <= 0:
                continue
            if abs(d - ep.runtime) <= 1.0:
                sep_from_others = [abs(d - o.runtime) for o in other_eps]
                if min(sep_from_others) >= 1.4:
                    matching_files.append(fp)

        if len(matching_files) == 1:
            f_star = matching_files[0]
            other_files_diff = [abs(durs.get(f, 0.0) - ep.runtime) for f in files if f != f_star and durs.get(f, 0.0) > 0]
            if not other_files_diff or min(other_files_diff) >= 1.5:
                dur_m = durs[f_star]
                ev = [f"⏱️ Duration Lock: E{ep.episode_number:02d} ({ep.runtime}m vs file {dur_m:.1f}m, Δ≥2m separation)"]
                resolved[f_star] = (ep, ev)
                assigned_files.add(f_star)
                assigned_eps.add(ep.episode_number)
                if log_fn:
                    log_fn(f"⏱️ Duration Lock: {f_star.name} -> E{ep.episode_number:02d} ({ep.name}) [{ep.runtime}m vs file {dur_m:.1f}m]", level="success")

    # Elimination within block:
    # If 1 file and 1 episode remain unassigned, and at least 2 files were locked:
    rem_files = [f for f in files if f not in assigned_files]
    rem_eps = [e for e in candidate_episodes if e.episode_number not in assigned_eps]

    if len(rem_files) == 1 and len(rem_eps) == 1 and len(resolved) >= 2:
        last_fp = rem_files[0]
        last_ep = rem_eps[0]
        ev_msg = [f"Assigned by elimination ({len(resolved)}/{len(files)} disc episodes locked via duration)"]
        resolved[last_fp] = (last_ep, ev_msg)
        assigned_files.add(last_fp)
        assigned_eps.add(last_ep.episode_number)
        if log_fn:
            log_fn(f"🧩 Elimination Lock: {last_fp.name} -> E{last_ep.episode_number:02d} ({last_ep.name}) [{ev_msg[0]}]", level="success")
        rem_files = []
        rem_eps = []

    return resolved, rem_files, rem_eps
