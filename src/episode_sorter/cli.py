import argparse
import sys
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from episode_sorter import config
from episode_sorter.audio import extract_audio_slice, extract_dual_audio_slices, get_video_duration, get_video_info
from episode_sorter.tmdb import TmdbClient
from episode_sorter.transcriber import Transcriber
from episode_sorter.matcher import DiscriminativeMatcher
from episode_sorter.renamer import generate_target_name, apply_renaming

console = Console()


def parse_args():
    parser = argparse.ArgumentParser(
        prog="episortarr",
        description="EpiSortarr: Identify and organize MakeMKV TV rips using Whisper & BGE Reranker.",
    )
    parser.add_argument("folders", nargs="+", type=Path, help="One or more directories containing the ripped .mkv files (e.g. disc folders)")
    parser.add_argument("--series", required=True, help="Series name as known on TMDB (e.g. 'Breaking Bad')")
    parser.add_argument("--season", required=True, type=int, help="Season number")
    parser.add_argument("--min-duration", type=int, default=config.MIN_DURATION, help=f"Minimum file duration in minutes to consider as episode (default: {config.MIN_DURATION})")
    parser.add_argument("--max-duration", type=int, default=config.MAX_DURATION, help=f"Maximum file duration in minutes to consider as episode (default: {config.MAX_DURATION}, 0 for unlimited)")
    parser.add_argument("--min-bitrate", type=float, default=config.MIN_BITRATE_MBPS, help=f"Minimum bitrate in Mbps to consider as episode (default: {config.MIN_BITRATE_MBPS}, 0 for unlimited)")
    parser.add_argument("--start-min", type=float, default=config.AUDIO_START_MIN, help=f"Audio slice start minute (default: {config.AUDIO_START_MIN})")
    parser.add_argument("--duration-min", type=float, default=config.AUDIO_DURATION_MIN, help=f"Audio slice duration in minutes (default: {config.AUDIO_DURATION_MIN})")
    parser.add_argument("--dual-window", action=argparse.BooleanOptionalAction, default=config.DEFAULT_DUAL_WINDOW, help="Sample two distinct audio windows (Act I + Mid-Episode) for richer matching")
    parser.add_argument("--whisper-model", default=config.WHISPER_MODEL, help="Whisper model size (default: base.en)")
    parser.add_argument("--reranker-model", default=config.RERANKER_MODEL, help="Cross-encoder model (default: BAAI/bge-reranker-v2-m3)")
    parser.add_argument("--device", default=config.DEVICE, choices=["auto", "cpu", "gpu", "cuda"], help="Inference device")
    parser.add_argument("--apply", action="store_true", help="Apply renaming (default: dry-run only)")
    parser.add_argument("--mode", choices=["rename", "hardlink", "symlink"], default="rename", help="Action mode when --apply is set")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output folder if using hardlink/symlink")

    return parser.parse_args()


def main():
    args = parse_args()
    valid_folders = [f.resolve() for f in args.folders if f.resolve().is_dir()]

    if not valid_folders:
        console.print(f"[red]Error:[/red] None of the specified folders exist.")
        sys.exit(1)

    console.rule(f"[bold cyan]EpiSortarr[/bold cyan] — {args.series} (Season {args.season:02d})")

    # 1. Fetch TMDB episodes
    with console.status("[yellow]Fetching season data from TMDB...[/yellow]"):
        try:
            tmdb = TmdbClient(config.TMDB_API_KEY)
            series_id = tmdb.search_series(args.series)
            season_data = tmdb.get_season(series_id, args.series, args.season)
        except Exception as e:
            console.print(f"[red]TMDB Error:[/red] {e}")
            sys.exit(1)

    console.print(f"✓ Found [green]{len(season_data.episodes)} episodes[/green] for {args.series} Season {args.season}\n")

    # 2. Discover video files across all folders
    candidate_files: list[Path] = []
    for folder in valid_folders:
        all_files = sorted(list(folder.glob("*.mkv")))
        for f in all_files:
            info = get_video_info(f)
            dur = info["duration_min"]
            br = info["bitrate_mbps"]

            is_cand = True
            reason = ""
            if dur < args.min_duration:
                is_cand = False
                reason = f"duration < {args.min_duration}m"
            elif args.max_duration > 0 and dur > args.max_duration:
                is_cand = False
                reason = f"duration > {args.max_duration}m"
            elif args.min_bitrate > 0 and br < args.min_bitrate:
                is_cand = False
                reason = f"bitrate < {args.min_bitrate} Mbps"

            if is_cand:
                candidate_files.append(f)
            else:
                console.print(f"[dim]Skipping extra / excluded track ({dur:.1f}m, {br:.1f} Mbps, {reason}) in {folder.name}: {f.name}[/dim]")

    if not candidate_files:
        console.print("[red]No video files found matching duration criteria in specified folders.[/red]")
        sys.exit(1)

    console.print(f"\nProcessing [cyan]{len(candidate_files)}[/cyan] candidate episode files across [cyan]{len(valid_folders)}[/cyan] folders...")

    # 3. Audio extraction & Whisper transcription
    transcripts: dict[Path, str] = {}
    transcriber = Transcriber(model_size=args.whisper_model, device=args.device)
    transcriber._init_model()
    console.print(f"✓ Whisper backend active: [bold green]{transcriber.device_name}[/bold green]\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        for idx, file_path in enumerate(candidate_files, start=1):
            task = progress.add_task(f"[{idx}/{len(candidate_files)}] Slicing audio & transcribing: {file_path.name}...", total=None)
            
            if args.dual_window:
                w1_dur = min(args.duration_min / 2.0 if args.duration_min > 0 else 7.5, 8.0)
                wav1, wav2 = extract_dual_audio_slices(
                    file_path,
                    w1_start_min=args.start_min,
                    w1_duration_min=w1_dur,
                    w2_start_min=config.WINDOW_2_START_MIN,
                    w2_duration_min=w1_dur,
                )
                try:
                    text1 = transcriber.transcribe(wav1, initial_prompt=f"{args.series}, Season {args.season}.")
                    text2 = transcriber.transcribe(wav2, initial_prompt=f"{args.series}, Season {args.season}.")
                    transcripts[file_path] = [text1, text2]
                finally:
                    if wav1.is_file():
                        wav1.unlink()
                    if wav2.is_file():
                        wav2.unlink()
            else:
                wav_path = extract_audio_slice(
                    file_path,
                    start_min=args.start_min,
                    duration_min=args.duration_min,
                )
                try:
                    text = transcriber.transcribe(wav_path, initial_prompt=f"{args.series}, Season {args.season}.")
                    transcripts[file_path] = [text]
                finally:
                    if wav_path.is_file():
                        wav_path.unlink()
            
            progress.remove_task(task)

    # 4. Discriminative Matching
    with console.status("[yellow]Running discriminative reranker & Hungarian optimization...[/yellow]"):
        matcher = DiscriminativeMatcher(model_name=args.reranker_model, device=args.device)
        matcher._init_model()
        console.print(f"✓ Reranker backend active: [bold green]{matcher.device_name}[/bold green]\n")
        matches = matcher.match_batch(transcripts, season_data.episodes)

    # 5. Display Results Table
    table = Table(title=f"Match Results — {args.series} Season {args.season}", show_header=True, header_style="bold magenta")
    table.add_column("Ripped File", style="dim", width=36)
    table.add_column("Assigned Episode", style="cyan")
    table.add_column("Confidence", justify="right")
    table.add_column("Proposed New Name", style="green")

    for m in matches:
        conf_pct = f"{m.confidence * 100:.1f}%"
        color = "green" if m.confidence > 0.8 else ("yellow" if m.confidence > 0.5 else "red")
        new_name = generate_target_name(args.series, args.season, m, extension=m.video_path.suffix)
        file_label = f"{m.video_path.parent.name}/{m.video_path.name}" if len(valid_folders) > 1 else m.video_path.name
        table.add_row(
            file_label,
            f"S{args.season:02d}E{m.episode.episode_number:02d} - {m.episode.name}",
            f"[{color}]{conf_pct}[/{color}]",
            new_name,
        )

    console.print()
    console.print(table)
    console.print()

    # 6. Apply or Dry-Run
    if args.apply:
        with console.status(f"[yellow]Applying {args.mode}...[/yellow]"):
            actions = apply_renaming(
                matches,
                args.series,
                args.season,
                mode=args.mode,
                output_dir=args.output_dir,
            )
        console.print(f"[bold green]Successfully applied {args.mode} to {len(actions)} files![/bold green]")
    else:
        console.print("[bold yellow]DRY-RUN COMPLETE[/bold yellow]. To apply these changes, rerun with [bold green]--apply[/bold green].")


if __name__ == "__main__":
    main()
