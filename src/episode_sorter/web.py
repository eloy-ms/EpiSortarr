import asyncio
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from episode_sorter import config
from episode_sorter.audio import get_video_info
from episode_sorter.hungarian import linear_sum_assignment
from episode_sorter.renamer import sanitize_filename
from episode_sorter.tmdb import TmdbClient

logger = logging.getLogger("episode_sorter.web")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="EpiSortarr WebUI", version="0.1.0")

MAX_STORED_JOBS = 15

# Job storage
jobs: dict[str, dict[str, Any]] = {}
job_events_queues: dict[str, list[asyncio.Queue]] = {}


def log_job(job_id: str, message: str, level: str = "info"):
    timestamp = datetime.now().strftime("%H:%M:%S")
    entry = {"time": timestamp, "message": message, "level": level}
    if job_id in jobs:
        jobs[job_id]["logs"].append(entry)
    
    # Broadcast to SSE queues
    queues = job_events_queues.get(job_id, [])
    for q in list(queues):
        try:
            q.put_nowait({"type": "log", "data": entry})
        except Exception:
            pass


def update_job_status(job_id: str, status: str, step: str = "", progress: dict | None = None):
    if job_id in jobs:
        jobs[job_id]["status"] = status
        if step:
            jobs[job_id]["step"] = step
        if progress:
            jobs[job_id]["progress"] = progress

    queues = job_events_queues.get(job_id, [])
    for q in list(queues):
        try:
            q.put_nowait({
                "type": "status",
                "data": {
                    "status": status,
                    "step": step,
                    "progress": progress,
                }
            })
        except Exception:
            pass


def parse_episode_ranges(range_str: str) -> list[int]:
    """Parse page-style episode range string like '1-6', '1, 3-5, 7', 'E01-E06'."""
    if not range_str or not range_str.strip():
        return []
    import re
    clean = re.sub(r'[eE]', '', range_str.strip())
    result = set()
    for part in clean.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            subparts = [p.strip() for p in part.split('-') if p.strip()]
            if len(subparts) == 2 and subparts[0].isdigit() and subparts[1].isdigit():
                start, end = int(subparts[0]), int(subparts[1])
                if start <= end:
                    result.update(range(start, end + 1))
                else:
                    result.update(range(end, start + 1))
        elif part.isdigit():
            result.add(int(part))
    return sorted(list(result))


class JobRequest(BaseModel):
    folders: list[str] = []
    folder: str | None = None
    series: str
    season: int
    min_duration: int = config.MIN_DURATION
    max_duration: int = config.MAX_DURATION
    min_bitrate: float = config.MIN_BITRATE_MBPS
    min_audio_tracks: int = config.MIN_AUDIO_TRACKS
    min_audio_channels: int = config.MIN_AUDIO_CHANNELS
    exclude_keywords: str = config.EXCLUDE_KEYWORDS
    selected_files: list[str] = []
    start_min: float = config.AUDIO_START_MIN
    duration_min: float = config.AUDIO_DURATION_MIN
    whisper_model: str = config.WHISPER_MODEL
    reranker_model: str = config.RERANKER_MODEL
    device: str = config.DEVICE
    concurrency: int = config.DEFAULT_CONCURRENCY
    block_diagonal: bool = config.DEFAULT_BLOCK_DIAGONAL
    dual_window: bool = config.DEFAULT_DUAL_WINDOW
    w1_start_min: float = config.WINDOW_1_START_MIN
    w1_duration_min: float = config.WINDOW_1_DURATION_MIN
    w2_start_min: float = config.WINDOW_2_START_MIN
    w2_duration_min: float = config.WINDOW_2_DURATION_MIN
    ocr_credits: bool = config.DEFAULT_OCR_CREDITS
    ocr_tail_seconds: float = config.OCR_TAIL_SECONDS
    ocr_sample_interval: float = config.OCR_SAMPLE_INTERVAL
    disc_ranges: dict[str, str] = {}

    @property
    def folder_list(self) -> list[str]:
        if self.folders:
            return [f.strip() for f in self.folders if f.strip()]
        if self.folder:
            if "," in self.folder:
                return [f.strip() for f in self.folder.split(",") if f.strip()]
            return [self.folder.strip()]
        return []


class AssignmentItem(BaseModel):
    file_path: str
    episode_number: int
    custom_name: str | None = None


class ApplyRequest(BaseModel):
    series: str
    season: int
    mode: str = "rename"  # rename, hardlink, symlink
    output_dir: str | None = None
    assignments: list[AssignmentItem]


def parse_series_season_from_name(folder_name: str) -> tuple[str, int]:
    """Helper to detect series name and season number from folder string."""
    name = folder_name.strip()
    m = re.search(r"^(.*?)(?:\s*[-_.]?\s*(?:season|s)\s*(\d+))", name, re.IGNORECASE)
    if m:
        series = m.group(1).replace(".", " ").strip()
        season = int(m.group(2))
        return series, season
    m_disc = re.search(r"^(.*?)(?:\s*[-_.]?\s*(?:disc|cd)\s*\d+)", name, re.IGNORECASE)
    if m_disc:
        return m_disc.group(1).replace(".", " ").strip(), 1
    return name, 1


def run_identification_job(job_id: str, req: JobRequest):
    """Execute identification in a dedicated subprocess so 100% of ML/GPU RAM is freed on exit."""
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "episode_sorter.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(req.model_dump_json())
        proc.stdin.close()

        worker_error: str | None = None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                logger.info(f"[worker] {line}")
                continue

            ev_type = ev.get("type")
            if ev_type == "log":
                log_job(job_id, ev.get("message", ""), level=ev.get("level", "info"))
            elif ev_type == "status":
                update_job_status(
                    job_id,
                    ev.get("status", "running"),
                    step=ev.get("step", ""),
                    progress=ev.get("progress"),
                )
            elif ev_type == "job_data":
                key = ev.get("key")
                if key and job_id in jobs:
                    jobs[job_id][key] = ev.get("value")
            elif ev_type == "error":
                worker_error = ev.get("error", "Unknown worker error")

        stderr_tail = proc.stderr.read().strip() if proc.stderr is not None else ""
        ret = proc.wait()

        if worker_error or ret != 0:
            err_msg = worker_error or (stderr_tail.splitlines()[-1] if stderr_tail else f"Worker exited with code {ret}")
            if stderr_tail:
                logger.error(f"Worker stderr for job {job_id}:\n{stderr_tail}")
            jobs[job_id]["error"] = err_msg
            update_job_status(job_id, "error", step="error", progress={"percent": 100, "text": f"Error: {err_msg}"})
            log_job(job_id, f"Error: {err_msg}", level="error")

    except Exception as e:
        logger.exception("Error launching worker job")
        jobs[job_id]["error"] = str(e)
        update_job_status(job_id, "error", step="error", progress={"percent": 100, "text": f"Error: {e}"})
        log_job(job_id, f"Error: {e}", level="error")
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()


@app.get("/api/config")
async def get_config():
    return {
        "host": config.HOST,
        "port": config.PORT,
        "data_dir": str(config.DATA_DIR),
        "whisper_model": config.WHISPER_MODEL,
        "reranker_model": config.RERANKER_MODEL,
        "audio_start_min": config.AUDIO_START_MIN,
        "audio_duration_min": config.AUDIO_DURATION_MIN,
        "min_duration": config.MIN_DURATION,
        "max_duration": config.MAX_DURATION,
        "min_bitrate": config.MIN_BITRATE_MBPS,
        "min_audio_tracks": config.MIN_AUDIO_TRACKS,
        "min_audio_channels": config.MIN_AUDIO_CHANNELS,
        "exclude_keywords": config.EXCLUDE_KEYWORDS,
        "device": config.DEVICE,
        "default_concurrency": config.DEFAULT_CONCURRENCY,
        "default_block_diagonal": config.DEFAULT_BLOCK_DIAGONAL,
        "default_dual_window": config.DEFAULT_DUAL_WINDOW,
        "w1_start_min": config.WINDOW_1_START_MIN,
        "w1_duration_min": config.WINDOW_1_DURATION_MIN,
        "w2_start_min": config.WINDOW_2_START_MIN,
        "w2_duration_min": config.WINDOW_2_DURATION_MIN,
        "default_ocr_credits": config.DEFAULT_OCR_CREDITS,
        "ocr_tail_seconds": config.OCR_TAIL_SECONDS,
        "ocr_sample_interval": config.OCR_SAMPLE_INTERVAL,
        "has_tmdb_key": bool(config.TMDB_API_KEY),
    }


@app.get("/api/browse")
async def browse_folders(path: str = ""):
    """Browse directories inside the remuxes data dir."""
    base_dir = config.DATA_DIR
    target_dir = (base_dir / path).resolve() if path else base_dir.resolve()

    if not target_dir.exists() or not target_dir.is_dir():
        target_dir = base_dir

    entries = []
    try:
        for item in sorted(target_dir.iterdir()):
            if item.is_dir() and not item.name.startswith("."):
                mkv_count = len(list(item.glob("*.mkv")))
                series, season = parse_series_season_from_name(item.name)
                entries.append({
                    "name": item.name,
                    "path": str(item),
                    "relative_path": str(item.relative_to(base_dir)) if item != base_dir else "",
                    "mkv_count": mkv_count,
                    "detected_series": series,
                    "detected_season": season,
                })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "current_dir": str(target_dir),
        "base_dir": str(base_dir),
        "entries": entries,
    }


@app.get("/api/folder-files")
async def get_folder_files(
    folder: list[str] = Query(default=[]),
    min_duration: int = config.MIN_DURATION,
    max_duration: int = config.MAX_DURATION,
    min_bitrate: float = config.MIN_BITRATE_MBPS,
    min_audio_tracks: int = config.MIN_AUDIO_TRACKS,
    min_audio_channels: int = config.MIN_AUDIO_CHANNELS,
    exclude_keywords: str = config.EXCLUDE_KEYWORDS,
):
    """Scan video files in one or more specified folders with duration, bitrate, and audio heuristics."""
    raw_folders: list[str] = []
    for f in folder:
        if "," in f:
            raw_folders.extend([x.strip() for x in f.split(",") if x.strip()])
        elif f.strip():
            raw_folders.append(f.strip())

    if not raw_folders:
        raise HTTPException(status_code=400, detail="No folders specified")

    all_files_info = []
    detected_series = ""
    detected_season = 1
    folder_summaries = []

    for f_str in raw_folders:
        p = Path(f_str).resolve()
        if not p.is_dir():
            continue

        series_guess, season_guess = parse_series_season_from_name(p.name)
        if not detected_series and series_guess:
            detected_series = series_guess
            detected_season = season_guess

        mkv_files = sorted(list(p.glob("*.mkv")))
        folder_candidates = 0
        for f in mkv_files:
            try:
                info = get_video_info(f)
                dur = info["duration_min"]
                br = info["bitrate_mbps"]
                size_gb = info["size_gb"]
                a_tracks = info.get("audio_tracks", 1)
                a_channels = info.get("audio_channels", 2)
                sub_tracks = info.get("subtitle_tracks", 0)

                is_candidate = True
                exclude_reason = None

                # 1. Keyword filter
                if exclude_keywords:
                    kw_list = [kw.strip().lower() for kw in exclude_keywords.split(",") if kw.strip()]
                    matched_kw = next((kw for kw in kw_list if kw in f.name.lower()), None)
                    if matched_kw:
                        is_candidate = False
                        exclude_reason = f"Keyword: {matched_kw}"

                # 2. Duration filter
                if is_candidate and dur < min_duration:
                    is_candidate = False
                    exclude_reason = f"< {min_duration}m"
                elif is_candidate and max_duration > 0 and dur > max_duration:
                    is_candidate = False
                    exclude_reason = f"> {max_duration}m"

                # 3. Bitrate filter
                elif is_candidate and min_bitrate > 0 and br < min_bitrate:
                    is_candidate = False
                    exclude_reason = f"< {min_bitrate} Mbps"

                # 4. Audio tracks filter
                elif is_candidate and min_audio_tracks > 1 and a_tracks < min_audio_tracks:
                    is_candidate = False
                    exclude_reason = f"< {min_audio_tracks} tracks ({a_tracks})"

                # 5. Audio channels filter
                elif is_candidate and min_audio_channels > 2 and a_channels < min_audio_channels:
                    is_candidate = False
                    exclude_reason = f"Stereo ({a_channels}ch)"

                if is_candidate:
                    folder_candidates += 1

                all_files_info.append({
                    "folder_name": p.name,
                    "folder_path": str(p),
                    "name": f.name,
                    "path": str(f),
                    "duration_min": dur,
                    "bitrate_mbps": br,
                    "size_gb": size_gb,
                    "audio_tracks": a_tracks,
                    "audio_channels": a_channels,
                    "subtitle_tracks": sub_tracks,
                    "is_candidate": is_candidate,
                    "exclude_reason": exclude_reason,
                })
            except Exception:
                pass

        folder_summaries.append({
            "folder": str(p),
            "folder_name": p.name,
            "total_files": len(mkv_files),
            "candidate_count": folder_candidates,
        })

    primary_folder = raw_folders[0] if raw_folders else ""
    primary_name = Path(primary_folder).name if primary_folder else ""

    return {
        "folder": primary_folder,
        "folder_name": primary_name,
        "folders": folder_summaries,
        "detected_series": detected_series,
        "detected_season": detected_season,
        "files": all_files_info,
        "candidate_count": sum(1 for f in all_files_info if f["is_candidate"]),
    }


@app.get("/api/tmdb/search")
async def search_tmdb(query: str):
    """Search TMDB for TV series."""
    if not query.strip():
        return {"results": []}

    try:
        tmdb = TmdbClient(config.TMDB_API_KEY)
        import httpx
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(
                f"{tmdb.base_url}/search/tv",
                params={"api_key": tmdb.api_key, "query": query},
            )
            resp.raise_for_status()
            data = resp.json()
            results = []
            for item in data.get("results", [])[:8]:
                poster_path = item.get("poster_path")
                poster_url = f"https://image.tmdb.org/t/p/w200{poster_path}" if poster_path else None
                results.append({
                    "id": item.get("id"),
                    "name": item.get("name"),
                    "first_air_date": item.get("first_air_date", ""),
                    "overview": item.get("overview", ""),
                    "poster_url": poster_url,
                })
            return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/tmdb/season")
async def get_tmdb_season(series: str, season: int, series_id: int | None = None):
    """Get season details from TMDB."""
    try:
        tmdb = TmdbClient(config.TMDB_API_KEY)
        if not series_id:
            series_id = tmdb.search_series(series)
        season_data = tmdb.get_season(series_id, series, season)
        return {
            "series_name": series,
            "season_number": season,
            "episodes": [ep.model_dump() for ep in season_data.episodes],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/jobs")
async def create_job(req: JobRequest, background_tasks: BackgroundTasks):
    # Prune oldest completed jobs so memory remains bounded across runs
    if len(jobs) >= MAX_STORED_JOBS:
        finished_ids = [jid for jid, j in jobs.items() if j.get("status") in ("completed", "error")]
        for old_id in finished_ids[: max(1, len(jobs) - MAX_STORED_JOBS + 1)]:
            jobs.pop(old_id, None)
            job_events_queues.pop(old_id, None)

    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {
        "id": job_id,
        "request": req.model_dump(),
        "status": "pending",
        "step": "initializing",
        "progress": {"percent": 0, "text": "Queued..."},
        "logs": [],
        "results": [],
        "season_episodes": [],
        "skipped_files": [],
        "error": None,
        "created_at": datetime.now().isoformat(),
    }
    job_events_queues[job_id] = []

    background_tasks.add_task(run_identification_job, job_id, req)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


class ReassignRequest(BaseModel):
    excluded_files: list[str] = []
    overrides: dict[str, int] = {}  # file_path -> episode_number
    reset_overrides: bool = False


@app.post("/api/jobs/{job_id}/reassign")
async def reassign_job_episodes(job_id: str, req: ReassignRequest):
    """Reassign episodes using Quantum Wavefunction Collapse and Pauli Exclusion Principle.
    
    When a user manually pins a file to an episode:
    1. The measured state for that file collapses to 100% certainty (1.0).
    2. Exclusion Principle: The probability of ANY other file being that episode drops to 0.0.
    3. Amplitude Rescaling: For every unpinned file, its surviving probabilities across remaining
       available episodes scale up proportionally so they renormalize to 1.0.
    4. The Hungarian algorithm reruns on the surviving unpinned files and available episodes.
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    all_candidates = job.get("all_candidates")
    if not all_candidates:
        all_candidates = list(job.get("results", []))
        job["all_candidates"] = all_candidates

    season_episodes = job.get("season_episodes", [])
    req_meta = job.get("request", {})
    series = req_meta.get("series", "")
    season = req_meta.get("season", 1)

    ep_map = {ep["episode_number"]: ep for ep in season_episodes}
    all_season_ep_nums = sorted(ep_map.keys())

    # Filter active candidates
    active_candidates = [c for c in all_candidates if c["file_path"] not in req.excluded_files]
    excluded_items = [c for c in all_candidates if c["file_path"] in req.excluded_files]

    if not active_candidates:
        job["results"] = []
        job["excluded_candidates"] = excluded_items
        return {
            "results": [],
            "excluded": excluded_items,
            "season_episodes": season_episodes,
            "user_overrides": {},
        }

    # Clean overrides to strictly enforce Pauli exclusion (one-to-one mapping):
    # If the user assigns a file to an episode already occupied by another pinned file,
    # the newest pin claims it and unpins the old file.
    clean_overrides: dict[str, int] = {}
    ep_to_file: dict[int, str] = {}
    if not req.reset_overrides:
        for fp, ep_num in req.overrides.items():
            if any(c["file_path"] == fp for c in active_candidates):
                ep_int = int(ep_num)
                if ep_int in ep_to_file:
                    old_fp = ep_to_file[ep_int]
                    clean_overrides.pop(old_fp, None)
                clean_overrides[fp] = ep_int
                ep_to_file[ep_int] = fp

    pinned_ep_nums = set(clean_overrides.values())
    unpinned_candidates = [c for c in active_candidates if c["file_path"] not in clean_overrides]
    available_ep_nums = [e for e in all_season_ep_nums if e not in pinned_ep_nums]

    # Quantum wavefunction collapse & amplitude rescaling:
    collapsed_scores: dict[str, dict[int, float]] = {}

    # 1. Measured / Pinned files: 100% on target episode, 0% elsewhere
    for c in active_candidates:
        fp = c["file_path"]
        if fp in clean_overrides:
            target_ep = clean_overrides[fp]
            collapsed_scores[fp] = {e: (1.0 if e == target_ep else 0.0) for e in all_season_ep_nums}

    # 2. Unmeasured files: Exclusion on pinned episodes (0.0), scale up surviving amplitudes
    for c in unpinned_candidates:
        fp = c["file_path"]
        # Use original uncollapsed priors to avoid cumulative degradation
        prior_dict = c.get("original_all_scores") or c.get("all_scores", {})

        # Extract surviving probabilities across available unpinned episodes
        surviving = {e: float(prior_dict.get(str(e), prior_dict.get(e, 0.0))) for e in available_ep_nums}
        sum_surviving = sum(surviving.values())

        c_scores: dict[int, float] = {e: 0.0 for e in all_season_ep_nums}
        if sum_surviving > 1e-9:
            for e in available_ep_nums:
                c_scores[e] = surviving[e] / sum_surviving
        else:
            # Fallback uniform over available episodes if priors were all zero
            uniform_prob = 1.0 / len(available_ep_nums) if available_ep_nums else 0.0
            for e in available_ep_nums:
                c_scores[e] = uniform_prob

        collapsed_scores[fp] = c_scores

    # 3. Hungarian algorithm for unpinned candidates against available episodes
    assignments: dict[str, int] = dict(clean_overrides)
    if unpinned_candidates and available_ep_nums:
        cost_matrix: list[list[float]] = []

        for c in unpinned_candidates:
            fp = c["file_path"]
            f_dur = c.get("duration_min")
            has_comp = bool(
                f_dur is not None
                and f_dur > 0
                and any(
                    ep_map.get(e, {}).get("runtime") is not None
                    and ep_map[e].get("runtime", 0) > 0
                    and abs(f_dur - ep_map[e]["runtime"]) < 2.0
                    for e in available_ep_nums
                )
            )
            row: list[float] = []
            for ep_num in available_ep_nums:
                ep_rt = ep_map.get(ep_num, {}).get("runtime")
                if (
                    has_comp
                    and f_dur is not None
                    and ep_rt is not None
                    and ep_rt > 0
                    and abs(f_dur - ep_rt) >= 2.0
                ):
                    row.append(1e6)
                else:
                    row.append(-collapsed_scores[fp].get(ep_num, 0.0))
            cost_matrix.append(row)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        for r, c_idx in zip(row_ind, col_ind):
            fp = unpinned_candidates[r]["file_path"]
            assignments[fp] = available_ep_nums[c_idx]

    # 4. Construct updated results payload
    updated_results = []
    for c in active_candidates:
        fp = c["file_path"]
        ep_num = assignments.get(fp, c.get("episode_number", 1))
        ep_info = ep_map.get(ep_num, {"name": f"Episode {ep_num}"})
        ep_title = ep_info.get("name", f"Episode {ep_num}")

        file_scores = collapsed_scores.get(fp, {})
        is_pinned = (fp in clean_overrides)
        conf = 1.0 if is_pinned else file_scores.get(ep_num, 0.0)

        # Calculate margin among available surviving episodes
        scores_sorted = sorted([v for e, v in file_scores.items() if e in available_ep_nums], reverse=True)
        top1 = scores_sorted[0] if len(scores_sorted) > 0 else float(conf)
        top2 = scores_sorted[1] if len(scores_sorted) > 1 else 0.0
        margin = round(float(top1 - top2), 4)
        is_ambiguous = (margin < 0.05) and not is_pinned

        ext = Path(fp).suffix
        safe_title = sanitize_filename(ep_title)
        new_name = f"{series} - S{season:02d}E{ep_num:02d} - {safe_title}{ext}"

        updated_item = dict(c)
        updated_item["episode_number"] = ep_num
        updated_item["episode_title"] = ep_title
        updated_item["confidence"] = round(float(conf), 4)
        updated_item["margin"] = margin
        updated_item["is_ambiguous"] = is_ambiguous
        updated_item["is_pinned"] = is_pinned
        updated_item["proposed_name"] = new_name
        updated_item["all_scores"] = {str(k): round(float(v), 4) for k, v in file_scores.items()}
        if "original_all_scores" not in updated_item:
            updated_item["original_all_scores"] = dict(c.get("all_scores", {}))

        if is_pinned:
            updated_item["credit_evidence"] = ["⚛️ Measured State (Pinned 100%)"]

        updated_results.append(updated_item)

    # Sort results by episode number
    updated_results.sort(key=lambda x: x["episode_number"])

    job["results"] = updated_results
    job["excluded_candidates"] = excluded_items

    return {
        "results": updated_results,
        "excluded": excluded_items,
        "season_episodes": season_episodes,
        "user_overrides": clean_overrides,
    }


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    queue: asyncio.Queue = asyncio.Queue()
    if job_id not in job_events_queues:
        job_events_queues[job_id] = []
    job_events_queues[job_id].append(queue)

    async def event_generator():
        try:
            # Yield initial snapshot
            initial_data = {
                "type": "init",
                "data": {
                    "status": jobs[job_id]["status"],
                    "step": jobs[job_id]["step"],
                    "progress": jobs[job_id]["progress"],
                    "logs": jobs[job_id]["logs"],
                    "results": jobs[job_id]["results"],
                }
            }
            yield f"data: {json.dumps(initial_data)}\n\n"

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=2.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("type") == "status" and event.get("data", {}).get("status") in ("completed", "error"):
                        break
                except asyncio.TimeoutError:
                    # Keep-alive heartbeat
                    yield ": heartbeat\n\n"
                    if jobs.get(job_id, {}).get("status") in ("completed", "error"):
                        break
        finally:
            if job_id in job_events_queues and queue in job_events_queues[job_id]:
                job_events_queues[job_id].remove(queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/apply")
async def apply_assignments(req: ApplyRequest):
    """Execute renaming or hardlinking based on reviewed assignments."""
    actions = []
    out_dir = Path(req.output_dir).resolve() if req.output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Fetch season info to get accurate episode titles if needed
    tmdb = TmdbClient(config.TMDB_API_KEY)
    series_id = tmdb.search_series(req.series)
    season_data = tmdb.get_season(series_id, req.series, req.season)
    ep_map = {ep.episode_number: ep for ep in season_data.episodes}

    for item in req.assignments:
        src = Path(item.file_path).resolve()
        if not src.exists():
            actions.append({
                "source": str(src),
                "destination": "",
                "status": "error",
                "error": "Source file does not exist",
            })
            continue

        if item.custom_name:
            target_name = item.custom_name
        else:
            ep = ep_map.get(item.episode_number)
            ep_title = ep.name if ep else f"Episode {item.episode_number}"
            clean_series = sanitize_filename(req.series)
            clean_title = sanitize_filename(ep_title)
            target_name = f"{clean_series} - S{req.season:02d}E{item.episode_number:02d} - {clean_title}{src.suffix}"

        dest_folder = out_dir if out_dir else src.parent
        dest = dest_folder / target_name

        try:
            if req.mode == "rename":
                src.rename(dest)
            elif req.mode == "hardlink":
                os.link(src, dest)
            elif req.mode == "symlink":
                dest.symlink_to(src)

            actions.append({
                "source": str(src),
                "destination": str(dest),
                "target_name": target_name,
                "status": "success",
                "error": None,
            })
        except Exception as e:
            actions.append({
                "source": str(src),
                "destination": str(dest),
                "target_name": target_name,
                "status": "error",
                "error": str(e),
            })

    return {"mode": req.mode, "actions": actions}


# Static files and root UI route
static_dir = Path(__file__).parent / "static"
if static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def serve_index():
    index_file = static_dir / "index.html"
    if index_file.is_file():
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))
    return HTMLResponse("<h2>EpiSortarr WebUI is running! (static/index.html missing)</h2>")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="EpiSortarr WebUI Server")
    parser.add_argument("--host", default=config.HOST, help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=config.PORT, help="Port to listen on (default: 9921)")
    args = parser.parse_args()

    print(f"Starting EpiSortarr WebUI on http://{args.host}:{args.port}")
    uvicorn.run("episode_sorter.web:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
