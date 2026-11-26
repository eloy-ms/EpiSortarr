import re
from typing import Any
import httpx
from pydantic import BaseModel


def clean_html(raw_html: str) -> str:
    """Remove HTML tags and clean up whitespace."""
    clean = re.sub(r"<[^>]+>", " ", raw_html)
    return " ".join(clean.split()).strip()


def fetch_tvmaze_summaries(series_name: str, season_number: int) -> dict[int, str]:
    """Fetch detailed episode summaries from TVmaze to enrich candidate matching.
    
    TVmaze summaries contain rich character names, relationship dynamics,
    and episode-specific plot events that align closely with spoken dialogue.
    """
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(
                "https://api.tvmaze.com/singlesearch/shows",
                params={"q": series_name, "embed": "episodes"},
            )
            if resp.status_code != 200:
                return {}
            data = resp.json()
            episodes = data.get("_embedded", {}).get("episodes", [])
            summaries: dict[int, str] = {}
            for ep in episodes:
                if ep.get("season") == season_number and ep.get("number"):
                    summary = ep.get("summary") or ""
                    cleaned = clean_html(summary)
                    if cleaned:
                        summaries[ep["number"]] = cleaned
            return summaries
    except Exception:
        # Graceful fallback if TVmaze is unreachable or show is not found
        return {}


class EpisodeInfo(BaseModel):
    episode_number: int
    name: str
    overview: str
    tvmaze_summary: str = ""
    runtime: int | None = None
    guest_stars: list[str] = []
    guest_star_roles: list[str] = []
    crew: list[str] = []

    @property
    def candidate_text(self) -> str:
        parts = [f"Episode {self.episode_number}: {self.name}"]
        if self.overview:
            parts.append(f"Synopsis: {self.overview}")
        if self.tvmaze_summary:
            # Normalize smart quotes and whitespace to avoid duplicate synopses
            norm_ov = re.sub(r"[\u2018\u2019\u201b\u2032'\"]+", "'", self.overview)
            norm_ov = " ".join(norm_ov.split()).strip()
            norm_tv = re.sub(r"[\u2018\u2019\u201b\u2032'\"]+", "'", self.tvmaze_summary)
            norm_tv = " ".join(norm_tv.split()).strip()
            if norm_tv != norm_ov:
                parts.append(f"Detailed Plot: {self.tvmaze_summary}")
        if self.guest_star_roles:
            parts.append(f"Featured Characters & Guest Stars: {', '.join(self.guest_star_roles[:8])}")
        elif self.guest_stars:
            parts.append(f"Featured Guest Stars: {', '.join(self.guest_stars[:8])}")
        return "\n".join(parts)


class SeriesSeason(BaseModel):
    series_name: str
    season_number: int
    episodes: list[EpisodeInfo]


class TmdbClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.themoviedb.org/3"

    def search_series(self, name: str) -> int:
        """Search for series by title and return its TMDB ID."""
        if not self.api_key:
            raise ValueError("TMDB_API_KEY is not set. Add your free TMDB API key to .env.")
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"{self.base_url}/search/tv",
                params={"api_key": self.api_key, "query": name},
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            if not results:
                raise ValueError(f"No series found on TMDB matching '{name}'")
            return results[0]["id"]

    def get_season(self, series_id: int, series_name: str, season_number: int) -> SeriesSeason:
        """Fetch all episode details for a season, enriched with TVmaze detailed plots."""
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"{self.base_url}/tv/{series_id}/season/{season_number}",
                params={"api_key": self.api_key},
            )
            resp.raise_for_status()
            data = resp.json()

            tvmaze_plots = fetch_tvmaze_summaries(series_name, season_number)

            episodes: list[EpisodeInfo] = []
            for ep in data.get("episodes", []):
                ep_num = ep.get("episode_number", 0)
                guest_stars: list[str] = []
                guest_star_roles: list[str] = []
                for g in ep.get("guest_stars", []):
                    name = g.get("name", "").strip()
                    char = g.get("character", "").strip()
                    if name:
                        guest_stars.append(name)
                        if char:
                            guest_star_roles.append(f"{name} as {char}")
                        else:
                            guest_star_roles.append(name)
                crew = [
                    f"{c.get('job', 'Crew')}: {c.get('name', '')}"
                    for c in ep.get("crew", [])
                    if c.get("job") in ("Director", "Writer") and c.get("name")
                ]
                episodes.append(
                    EpisodeInfo(
                        episode_number=ep_num,
                        name=ep.get("name", ""),
                        overview=ep.get("overview", ""),
                        tvmaze_summary=tvmaze_plots.get(ep_num, ""),
                        runtime=ep.get("runtime"),
                        guest_stars=guest_stars,
                        guest_star_roles=guest_star_roles,
                        crew=crew,
                    )
                )

            return SeriesSeason(
                series_name=series_name,
                season_number=season_number,
                episodes=episodes,
            )
