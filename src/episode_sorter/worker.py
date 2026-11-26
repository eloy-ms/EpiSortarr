"""Isolated worker process for EpiSortarr identification jobs.

Executes heavy ML stages (OCR, Whisper transcription, BGE Reranker) in a dedicated
short-lived subprocess so the FastAPI WebUI stays < 60 MB RSS at idle and 100% of
C++/OpenVINO/GPU memory is reclaimed by the OS immediately when each job finishes.
"""

import concurrent.futures
import json
import logging
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

from episode_sorter import config
from episode_sorter.audio import (
    extract_audio_slice,
    extract_dual_audio_slices,
    get_video_info,
)
from episode_sorter.matcher import DiscriminativeMatcher, MatchResult
from episode_sorter.ocr import (
    GpuOcrEngine,
    resolve_duration_candidates,
    resolve_ocr_candidates,
)
from episode_sorter.renamer import generate_target_name
from episode_sorter.tmdb import EpisodeInfo, TmdbClient
from episode_sorter.transcriber import Transcriber

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("episode_sorter.worker")


def _emit(event: dict[str, Any]) -> None:
    """Emit a single JSON-lines event to stdout for the parent web server."""
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def log_job(message: str, level: str = "info") -> None:
    _emit({"type": "log", "message": message, "level": level})


def update_status(status: str, step: str = "", progress: dict | None = None) -> None:
    _emit({"type": "status", "status": status, "step": step, "progress": progress})


def set_job_data(key: str, value: Any) -> None:
    _emit({"type": "job_data", "key": key, "value": value})


def parse_episode_ranges(range_str: str) -> list[int]:
    """Parse page-style episode range string like '1-6', '1, 3-5, 7', 'E01-E06'."""
    if not range_str or not range_str.strip():
        return []
    clean = re.sub(r"[eE]", "", range_str.strip())
    result = set()
    for part in clean.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            subparts = [p.strip() for p in part.split("-") if p.strip()]
            if len(subparts) == 2 and subparts[0].isdigit() and subparts[1].isdigit():
                start, end = int(subparts[0]), int(subparts[1])
                lo, hi = min(start, end), max(start, end)
                result.update(range(lo, hi + 1))
        elif part.isdigit():
            result.add(int(part))
    return sorted(result)


def _natural_sort_key(s: str):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", str(s))]


def run_worker(req: dict[str, Any]) -> None:
    raw_folders = req.get("folders") or []
    if not raw_folders and req.get("folder"):
        raw_folders = [f.strip() for f in req["folder"].split(",") if f.strip()]
    else:
        raw_folders = [f.strip() for f in raw_folders if f.strip()]

    if not raw_folders:
        raise ValueError("No source folders provided.")

    valid_folders = sorted([Path(f).resolve() for f in raw_folders if Path(f).resolve().is_dir()], key=lambda p: _natural_sort_key(p.name))
    if not valid_folders:
        raise ValueError(f"None of the specified folders exist: {raw_folders}")

    series: str = req["series"]
    season: int = int(req["season"])
    folder_names = ", ".join(f.name for f in valid_folders)

    update_status("running", step="tmdb", progress={"percent": 5, "text": "Fetching TMDB season data..."})
    log_job(f"Starting identification for '{series}' Season {season} across {len(valid_folders)} folder(s): {folder_names}")

    # 1. Fetch TMDB
    tmdb = TmdbClient(config.TMDB_API_KEY)
    series_id = tmdb.search_series(series)
    season_data = tmdb.get_season(series_id, series, season)
    set_job_data("season_episodes", [ep.model_dump() for ep in season_data.episodes])
    log_job(f"Found {len(season_data.episodes)} episodes on TMDB for {series} Season {season}", level="success")

    # 2. Discover files & cache ffprobe video metadata in a single pass
    update_status("running", step="files", progress={"percent": 15, "text": f"Analyzing video files across {len(valid_folders)} folders..."})
    candidate_files: list[Path] = []
    skipped_files: list[dict] = []
    file_infos: dict[Path, dict] = {}
    folder_candidates: dict[Path, list[Path]] = {f: [] for f in valid_folders}

    selected_raw = req.get("selected_files") or []
    selected_set = {Path(p).resolve() for p in selected_raw if p.strip()} if selected_raw else None

    min_duration = req.get("min_duration", config.MIN_DURATION)
    max_duration = req.get("max_duration", config.MAX_DURATION)
    min_bitrate = req.get("min_bitrate", config.MIN_BITRATE_MBPS)
    min_audio_tracks = req.get("min_audio_tracks", config.MIN_AUDIO_TRACKS)
    min_audio_channels = req.get("min_audio_channels", config.MIN_AUDIO_CHANNELS)
    exclude_keywords = req.get("exclude_keywords", config.EXCLUDE_KEYWORDS)

    for folder_path in valid_folders:
        all_files = sorted(folder_path.glob("*.mkv"))
        log_job(f"Scanning '{folder_path.name}': {len(all_files)} MKV files found")
        for f in all_files:
            info = get_video_info(f)
            file_infos[f] = info
            dur = info["duration_min"]
            br = info["bitrate_mbps"]

            if selected_set is not None:
                is_cand = f.resolve() in selected_set
                reason = "User deselected" if not is_cand else "User selected"
            else:
                is_cand = True
                reason = ""
                if exclude_keywords:
                    kw_list = [kw.strip().lower() for kw in exclude_keywords.split(",") if kw.strip()]
                    matched_kw = next((kw for kw in kw_list if kw in f.name.lower()), None)
                    if matched_kw:
                        is_cand = False
                        reason = f"Keyword match: '{matched_kw}'"

                if is_cand and dur < min_duration:
                    is_cand = False
                    reason = f"duration < {min_duration}m"
                elif is_cand and max_duration > 0 and dur > max_duration:
                    is_cand = False
                    reason = f"duration > {max_duration}m"
                elif is_cand and min_bitrate > 0 and br < min_bitrate:
                    is_cand = False
                    reason = f"bitrate < {min_bitrate} Mbps"
                elif is_cand and min_audio_tracks > 1 and info.get("audio_tracks", 1) < min_audio_tracks:
                    is_cand = False
                    reason = f"audio tracks < {min_audio_tracks}"
                elif is_cand and min_audio_channels > 2 and info.get("audio_channels", 2) < min_audio_channels:
                    is_cand = False
                    reason = f"channels < {min_audio_channels}"

            if is_cand:
                candidate_files.append(f)
                folder_candidates[folder_path].append(f)
            else:
                skipped_files.append({
                    "name": f.name,
                    "folder": folder_path.name,
                    "duration_min": dur,
                    "bitrate_mbps": br,
                    "reason": reason,
                })
                log_job(f"Skipping ({dur:.1f}m, {br:.1f} Mbps, {reason}) in {folder_path.name}: {f.name}", level="info")

    set_job_data("skipped_files", skipped_files)
    if not candidate_files:
        raise ValueError("No video files matched selection criteria in the selected folder(s).")

    log_job(f"Identified {len(candidate_files)} total candidate episode files to process across {len(valid_folders)} folder(s).", level="success")

    # 3. Determine Candidate Blocks
    use_block_diagonal = bool(req.get("block_diagonal", True)) and len(valid_folders) > 1
    disc_ranges = req.get("disc_ranges") or {}
    folder_episodes: dict[Path, list[EpisodeInfo]] = {}
    curr_idx = 0
    total_eps = len(season_data.episodes)
    season_ep_by_num = {ep.episode_number: ep for ep in season_data.episodes}

    if use_block_diagonal:
        for folder_path in valid_folders:
            f_cands = folder_candidates.get(folder_path, [])
            if not f_cands:
                continue
            n_k = len(f_cands)
            custom_range_str = disc_ranges.get(str(folder_path)) or disc_ranges.get(folder_path.name) or ""
            custom_ep_nums = parse_episode_ranges(custom_range_str) if custom_range_str else []
            if custom_ep_nums:
                disc_episodes = [season_ep_by_num[num] for num in custom_ep_nums if num in season_ep_by_num]
                if not disc_episodes:
                    end_idx = min(curr_idx + n_k, total_eps)
                    disc_episodes = season_data.episodes[curr_idx:end_idx] if curr_idx < total_eps else season_data.episodes
                    curr_idx = end_idx
            else:
                end_idx = min(curr_idx + n_k, total_eps)
                disc_episodes = season_data.episodes[curr_idx:end_idx] if curr_idx < total_eps else season_data.episodes
                curr_idx = end_idx
            folder_episodes[folder_path] = disc_episodes
    else:
        for folder_path in valid_folders:
            folder_episodes[folder_path] = season_data.episodes

    # Reuse already-probed durations (exact float minutes from seconds)
    file_durations: dict[Path, float] = {
        fp: (file_infos[fp]["duration"] / 60.0 if file_infos[fp].get("duration", 0.0) > 0 else float(file_infos[fp].get("duration_min", 0.0)))
        for fp in candidate_files
    }

    # 4A. Pre-transcription Duration Resolution Phase
    resolved_duration_files: dict[Path, tuple[EpisodeInfo, list[str]]] = {}
    if use_block_diagonal:
        for folder_path in valid_folders:
            f_cands = folder_candidates.get(folder_path, [])
            if not f_cands:
                continue
            disc_episodes = folder_episodes.get(folder_path, season_data.episodes)
            f_resolved, rem_files, rem_eps = resolve_duration_candidates(
                f_cands,
                disc_episodes,
                file_durations=file_durations,
                log_fn=lambda msg, level="info": log_job(f"    {msg}", level=level),
            )
            if f_resolved:
                resolved_duration_files.update(f_resolved)
                folder_candidates[folder_path] = rem_files
                folder_episodes[folder_path] = rem_eps

        if resolved_duration_files:
            log_job(f"⏱️ Duration pre-pass locked {len(resolved_duration_files)}/{len(candidate_files)} file(s) via Δ≥2m constraint! Skipping Whisper transcription for those files.", level="success")

    # 4B. Closing Credits OCR Pre-Identification Phase
    resolved_ocr_files: dict[Path, tuple[EpisodeInfo, list[str]]] = {}
    file_credit_boosts: dict[Path, dict[int, float]] = {}
    file_credit_evidence: dict[Path, list[str]] = {}

    if req.get("ocr_credits", True):
        ocr_tail_sec = float(req.get("ocr_tail_seconds", config.OCR_TAIL_SECONDS))
        ocr_interval = float(req.get("ocr_sample_interval", config.OCR_SAMPLE_INTERVAL))
        update_status("running", step="ocr_scan", progress={"percent": 15, "text": "Scanning closing credits OCR before transcription..."})
        log_job(f"🔍 Running Closing Credits OCR pre-pass (last {ocr_tail_sec:.0f}s) to uniquely identify episodes...", level="info")
        for folder_path in valid_folders:
            f_cands = folder_candidates.get(folder_path, [])
            if not f_cands:
                continue
            disc_episodes = folder_episodes.get(folder_path, season_data.episodes)
            ep_nums = [e.episode_number for e in disc_episodes]
            if len(ep_nums) > 1 and ep_nums[-1] - ep_nums[0] == len(ep_nums) - 1:
                ep_range_str = f"E{ep_nums[0]:02d}–E{ep_nums[-1]:02d}"
            else:
                ep_range_str = ", ".join(f"E{n:02d}" for n in ep_nums) if ep_nums else "None"
            log_job(f"  💿 Scanning {len(f_cands)} file(s) in '{folder_path.name}' within [{ep_range_str}]...")

            f_resolved, f_boosts, f_evidence = resolve_ocr_candidates(
                f_cands,
                disc_episodes,
                tail_seconds=ocr_tail_sec,
                sample_interval=ocr_interval,
                log_fn=lambda msg, level="info": log_job(f"    {msg}", level=level),
            )
            if f_resolved:
                resolved_ocr_files.update(f_resolved)
                folder_candidates[folder_path] = [f for f in f_cands if f not in f_resolved]
                assigned_in_f = {ep_o.episode_number for ep_o, _ in f_resolved.values()}
                folder_episodes[folder_path] = [e for e in disc_episodes if e.episode_number not in assigned_in_f]
            file_credit_boosts.update(f_boosts)
            file_credit_evidence.update(f_evidence)

        # Explicitly unload OCR engine before Whisper/Reranker to minimize peak RAM
        GpuOcrEngine.unload_instance()

        if resolved_ocr_files:
            log_job(f"⚡ OCR pre-pass uniquely identified {len(resolved_ocr_files)}/{len(candidate_files)} files! Skipping Whisper transcription for those files.", level="success")

    all_pre_resolved: dict[Path, tuple[EpisodeInfo, list[str]]] = {
        **resolved_duration_files,
        **resolved_ocr_files,
    }
    files_to_transcribe = [fp for fp in candidate_files if fp not in all_pre_resolved]
    transcripts: dict[Path, list[str]] = {}

    for fp, (_, ev_list) in all_pre_resolved.items():
        ev_summary = ", ".join(ev_list) if ev_list else "Pre-resolved directly"
        transcripts[fp] = [f"[Matched directly — {ev_summary}]"]

    # 5. Audio & Transcription Phase (single shared model instance + parallel ffmpeg extraction)
    whisper_model = req.get("whisper_model", config.WHISPER_MODEL)
    device = req.get("device", config.DEVICE)
    if files_to_transcribe:
        concurrency = max(1, min(int(req.get("concurrency") or 2), 6))
        log_job(f"Loading Whisper model once (with {concurrency} parallel audio-slicing thread(s)) for {len(files_to_transcribe)} unresolved file(s)...")

        transcriber = Transcriber(model_size=whisper_model, device=device)
        transcriber._init_model()
        log_job(f"Inference engine active: {transcriber.device_name} (shared model instance)", level="success")

        total_to_transcribe = len(files_to_transcribe)
        completed_count = 0
        job_lock = threading.Lock()
        dual_window = bool(req.get("dual_window", True))

        def process_candidate_file(item):
            idx, file_path = item
            with job_lock:
                log_job(f"[{idx}/{total_to_transcribe}] Slicing audio & transcribing: {file_path.parent.name}/{file_path.name}...")

            if dual_window:
                wav1, wav2 = extract_dual_audio_slices(
                    file_path,
                    w1_start_min=float(req.get("w1_start_min", config.WINDOW_1_START_MIN)),
                    w1_duration_min=float(req.get("w1_duration_min", config.WINDOW_1_DURATION_MIN)),
                    w2_start_min=float(req.get("w2_start_min", config.WINDOW_2_START_MIN)),
                    w2_duration_min=float(req.get("w2_duration_min", config.WINDOW_2_DURATION_MIN)),
                )
                try:
                    t_trans = time.time()
                    text1 = transcriber.transcribe(wav1, initial_prompt=f"{series}, Season {season}.")
                    text2 = transcriber.transcribe(wav2, initial_prompt=f"{series}, Season {season}.")
                    return file_path, [text1, text2], time.time() - t_trans
                finally:
                    if wav1.is_file():
                        wav1.unlink()
                    if wav2.is_file():
                        wav2.unlink()
            else:
                wav_path = extract_audio_slice(
                    file_path,
                    start_min=float(req.get("start_min", config.AUDIO_START_MIN)),
                    duration_min=float(req.get("duration_min", config.AUDIO_DURATION_MIN)),
                )
                try:
                    t_trans = time.time()
                    text = transcriber.transcribe(wav_path, initial_prompt=f"{series}, Season {season}.")
                    return file_path, [text], time.time() - t_trans
                finally:
                    if wav_path.is_file():
                        wav_path.unlink()

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                future_to_file = {
                    executor.submit(process_candidate_file, (idx, fp)): fp
                    for idx, fp in enumerate(files_to_transcribe, start=1)
                }
                for future in concurrent.futures.as_completed(future_to_file):
                    fp = future_to_file[future]
                    try:
                        file_path, texts, trans_elapsed = future.result()
                        with job_lock:
                            transcripts[file_path] = texts
                            completed_count += 1
                            pct = 35 + int((completed_count / total_to_transcribe) * 40)
                            words_total = sum(len(c.split()) for c in texts)
                            mode_label = f"Dual-window ({len(texts)} chunks)" if len(texts) > 1 else "Single-window"
                            update_status(
                                "running",
                                step="transcribing",
                                progress={
                                    "percent": pct,
                                    "text": f"Transcribed [{completed_count}/{total_to_transcribe}]: {file_path.name}",
                                    "current": completed_count,
                                    "total": total_to_transcribe,
                                },
                            )
                            log_job(f"✓ [{completed_count}/{total_to_transcribe}] Transcribed {words_total} words ({mode_label}) in {trans_elapsed:.1f}s for {file_path.name}")
                    except Exception as exc:
                        logger.error(f"Error transcribing {fp.name}: {exc}")
                        with job_lock:
                            log_job(f"Error transcribing {fp.name}: {exc}", level="error")
        finally:
            # Free Whisper weights before loading BGE Reranker
            transcriber.unload()
    else:
        log_job(f"🎉 All {len(candidate_files)} file(s) uniquely resolved via duration & OCR pre-pass! Skipping Whisper transcription completely.", level="success")

    set_job_data("transcripts", {
        str(fp): "\n\n--- [Part 2: Mid-Episode Window] ---\n\n".join(t) if isinstance(t, list) else str(t)
        for fp, t in transcripts.items()
    })
    set_job_data("file_durations", {str(fp): round(d, 2) for fp, d in file_durations.items()})

    # 6. Matching & Candidate Resolution Phase
    update_status("running", step="matching", progress={"percent": 80, "text": "Finalizing episode assignments..."})
    match_results: list[MatchResult] = []

    for fp, (ep_obj, ev_list) in all_pre_resolved.items():
        all_scores = {ep.episode_number: (1.0 if ep.episode_number == ep_obj.episode_number else 0.0) for ep in season_data.episodes}
        match_results.append(MatchResult(
            video_path=fp,
            episode=ep_obj,
            confidence=1.0,
            all_scores=all_scores,
            credit_evidence=ev_list,
        ))

    if files_to_transcribe:
        reranker_model = req.get("reranker_model", config.RERANKER_MODEL)
        matcher = DiscriminativeMatcher(model_name=reranker_model, device=device)
        matcher._init_model()
        try:
            if use_block_diagonal:
                log_job(f"Running Block-Diagonal reranker & Hungarian matching on {len(files_to_transcribe)} remaining file(s)...")
                for folder_path in valid_folders:
                    folder_unresolved = [fp for fp in files_to_transcribe if fp.parent == folder_path or fp in folder_candidates.get(folder_path, [])]
                    if not folder_unresolved:
                        continue
                    assigned_in_folder = {
                        ep_obj.episode_number for fp, (ep_obj, _) in all_pre_resolved.items()
                        if fp.parent == folder_path or fp in folder_candidates.get(folder_path, [])
                    }
                    disc_candidates = [
                        ep for ep in folder_episodes.get(folder_path, season_data.episodes)
                        if ep.episode_number not in assigned_in_folder
                    ]
                    f_transcripts = {fp: transcripts[fp] for fp in folder_unresolved if fp in transcripts}
                    f_boosts = {fp: file_credit_boosts.get(fp, {}) for fp in folder_unresolved}
                    f_evidence = {fp: file_credit_evidence.get(fp, []) for fp in folder_unresolved}

                    disc_results = matcher.match_batch(
                        f_transcripts,
                        disc_candidates,
                        full_season_episodes=season_data.episodes,
                        credit_boosts=f_boosts,
                        credit_evidence=f_evidence,
                        file_durations=file_durations,
                    )
                    match_results.extend(disc_results)
            else:
                log_job(f"Running global reranker on {len(files_to_transcribe)} remaining file(s)...")
                assigned_globally = {ep_obj.episode_number for _, (ep_obj, _) in all_pre_resolved.items()}
                global_candidates = [ep for ep in season_data.episodes if ep.episode_number not in assigned_globally]
                g_transcripts = {fp: transcripts[fp] for fp in files_to_transcribe if fp in transcripts}
                g_boosts = {fp: file_credit_boosts.get(fp, {}) for fp in files_to_transcribe}
                g_evidence = {fp: file_credit_evidence.get(fp, []) for fp in files_to_transcribe}

                disc_results = matcher.match_batch(
                    g_transcripts,
                    global_candidates,
                    full_season_episodes=season_data.episodes,
                    credit_boosts=g_boosts,
                    credit_evidence=g_evidence,
                    file_durations=file_durations,
                )
                match_results.extend(disc_results)
        finally:
            matcher.unload()

    match_results.sort(key=lambda x: x.episode.episode_number)

    # 7. Format results (reusing cached file_infos)
    results_payload = []
    for m in match_results:
        new_name = generate_target_name(series, season, m, extension=m.video_path.suffix)
        v_info = file_infos.get(m.video_path) or get_video_info(m.video_path)
        scores_sorted = sorted(m.all_scores.values(), reverse=True)
        top1 = scores_sorted[0] if len(scores_sorted) > 0 else float(m.confidence)
        top2 = scores_sorted[1] if len(scores_sorted) > 1 else 0.0
        margin = round(float(top1 - top2), 4)
        is_ambiguous = margin < 0.05

        scores_dict = {str(k): round(float(v), 4) for k, v in m.all_scores.items()}
        results_payload.append({
            "folder_name": m.video_path.parent.name,
            "file_name": m.video_path.name,
            "file_path": str(m.video_path),
            "duration_min": v_info["duration_min"],
            "bitrate_mbps": v_info["bitrate_mbps"],
            "size_gb": v_info["size_gb"],
            "episode_number": m.episode.episode_number,
            "episode_title": m.episode.name,
            "confidence": round(float(m.confidence), 4),
            "margin": margin,
            "is_ambiguous": is_ambiguous,
            "is_pinned": False,
            "all_scores": scores_dict,
            "original_all_scores": dict(scores_dict),
            "proposed_name": new_name,
            "credit_evidence": m.credit_evidence or [],
        })

    set_job_data("results", results_payload)
    set_job_data("all_candidates", list(results_payload))
    set_job_data("excluded_candidates", [])
    update_status("completed", step="done", progress={"percent": 100, "text": "Identification complete!"})
    log_job(f"Successfully matched all {len(results_payload)} files!", level="success")


def main() -> None:
    try:
        req = json.loads(sys.stdin.read())
        run_worker(req)
    except Exception as exc:
        logger.exception("Error during worker execution")
        _emit({"type": "error", "error": str(exc)})
        sys.exit(1)


if __name__ == "__main__":
    main()
