import os
from pathlib import Path
from episode_sorter.matcher import MatchResult


def sanitize_filename(name: str) -> str:
    """Sanitize string for safe filenames across Linux/Windows."""
    keepcharacters = (" ", ".", "_", "-")
    return "".join(c for c in name if c.isalnum() or c in keepcharacters).rstrip()


def generate_target_name(
    series_name: str,
    season_number: int,
    result: MatchResult,
    extension: str = ".mkv",
) -> str:
    """Generate standard format: Series - S01E01 - Title.mkv"""
    clean_series = sanitize_filename(series_name)
    clean_title = sanitize_filename(result.episode.name)
    return f"{clean_series} - S{season_number:02d}E{result.episode.episode_number:02d} - {clean_title}{extension}"


def apply_renaming(
    results: list[MatchResult],
    series_name: str,
    season_number: int,
    mode: str = "rename",  # "rename", "hardlink", "symlink"
    output_dir: Path | None = None,
) -> list[tuple[Path, Path]]:
    """Execute renaming or linking."""
    actions: list[tuple[Path, Path]] = []

    for res in results:
        target_name = generate_target_name(series_name, season_number, res, extension=res.video_path.suffix)
        dest_dir = output_dir or res.video_path.parent
        target_path = dest_dir / target_name

        if mode == "rename":
            res.video_path.rename(target_path)
        elif mode == "hardlink":
            os.link(res.video_path, target_path)
        elif mode == "symlink":
            target_path.symlink_to(res.video_path)

        actions.append((res.video_path, target_path))

    return actions
