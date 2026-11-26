from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path

from episode_sorter.config import release_memory
from episode_sorter.hungarian import linear_sum_assignment
from episode_sorter.tmdb import EpisodeInfo

logger = logging.getLogger("episode_sorter.matcher")


@dataclass
class MatchResult:
    video_path: Path
    episode: EpisodeInfo
    confidence: float
    all_scores: dict[int, float]  # episode_number -> probability
    credit_evidence: list[str] | None = None


# Pre-exported OpenVINO IR models on HuggingFace:
# These models bypass TorchDynamo compilation, avoiding high RAM allocations and OOM crashes.
OPENVINO_IR_MAP = {
    "BAAI/bge-reranker-v2-m3": "sridhariyer/bge-reranker-v2-m3-openvino",
    "bge-reranker-v2-m3": "sridhariyer/bge-reranker-v2-m3-openvino",
    "BAAI/bge-reranker-base": "OpenVINO/bge-reranker-base-fp16-ov",
    "bge-reranker-base": "OpenVINO/bge-reranker-base-fp16-ov",
}


class _FastRustTokenizerWrapper:
    """Zero-Torch, zero-Transformers tokenizer wrapper backed by HuggingFace `tokenizers` (Rust).

    Saves ~500 MB RSS by avoiding importing `transformers` and `torch` during OpenVINO inference.
    """

    def __init__(self, model_dir: Path, default_max_len: int = 1500):
        from tokenizers import Tokenizer
        import numpy as np

        self._np = np
        tok_path = model_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")

        pad_token = "<pad>"
        pad_id = 1
        max_len = default_max_len

        tok_cfg_path = model_dir / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            if isinstance(tok_cfg.get("pad_token"), str):
                pad_token = tok_cfg["pad_token"]
            cfg_max = tok_cfg.get("model_max_length")
            if isinstance(cfg_max, int) and 0 < cfg_max < max_len:
                max_len = cfg_max

        cfg_path = model_dir / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg.get("pad_token_id"), int):
                pad_id = cfg["pad_token_id"]

        tok = Tokenizer.from_file(str(tok_path))
        tok.enable_truncation(max_length=max_len)
        tok.enable_padding(pad_id=pad_id, pad_token=pad_token)
        self._tok = tok

    def encode_np(self, pairs: list[list[str]]) -> dict[str, "np.ndarray"]:
        encodings = self._tok.encode_batch(pairs)
        return {
            "input_ids": self._np.array([e.ids for e in encodings], dtype=self._np.int64),
            "attention_mask": self._np.array([e.attention_mask for e in encodings], dtype=self._np.int64),
        }


class DiscriminativeMatcher:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self.tokenizer = None
        self.compiled_model = None
        self.device_name: str = "CPU"
        self._backend: str = "openvino"
        self._input_names: set[str] = set()

    def _init_model(self):
        if self.compiled_model is not None:
            return

        target_device = "CPU"
        if self.device in ("auto", "gpu", "cuda"):
            try:
                import openvino as ov
                core = ov.Core()
                if "GPU" in core.available_devices:
                    target_device = "GPU"
            except Exception:
                pass

        try:
            import openvino as ov
            from huggingface_hub import snapshot_download

            core = ov.Core()
            cache_dir = os.getenv("OPENVINO_CACHE_DIR", "/root/.cache/openvino_cache")
            os.makedirs(cache_dir, exist_ok=True)
            core.set_property({"CACHE_DIR": cache_dir})

            repo_id = OPENVINO_IR_MAP.get(self.model_name, "sridhariyer/bge-reranker-v2-m3-openvino")
            logger.info(f"Loading OpenVINO IR reranker '{repo_id}' on {target_device}...")
            model_dir = Path(snapshot_download(repo_id))

            try:
                self.tokenizer = _FastRustTokenizerWrapper(model_dir, default_max_len=1500)
            except Exception:
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(model_dir)

            xml_path = model_dir / "openvino_model.xml"
            self.compiled_model = core.compile_model(str(xml_path), target_device)
            self._input_names = {inp.get_any_name() for inp in self.compiled_model.inputs}

            if target_device == "GPU":
                gpu_name = core.get_property("GPU", "FULL_DEVICE_NAME")
                self.device_name = f"Intel Arc GPU ({gpu_name})"
            else:
                self.device_name = "CPU (OpenVINO IR)"

            logger.info(f"Reranker successfully compiled on {self.device_name} (native OpenVINO IR)")
            self._backend = "openvino"
            return
        except Exception as e:
            logger.warning(f"Could not load OpenVINO IR model ({e}), falling back to PyTorch CPU...")

        # Ultimate fallback: PyTorch CPU
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logger.info(f"Loading standard PyTorch CPU model for: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.compiled_model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.compiled_model.eval()
        self.device_name = "CPU (PyTorch)"
        self._backend = "torch"

    def unload(self):
        """Release compiled reranker weights and reclaim heap memory."""
        self.compiled_model = None
        self.tokenizer = None
        self._input_names = set()
        release_memory()

    def _compute_logits(self, text: str, episodes: list[EpisodeInfo]) -> list[float]:
        """Compute raw cross-encoder logits for a single text against candidate episodes."""
        import numpy as np

        pairs = [[text, ep.candidate_text] for ep in episodes]

        if self._backend == "openvino":
            if isinstance(self.tokenizer, _FastRustTokenizerWrapper):
                features = self.tokenizer.encode_np(pairs)
            else:
                raw_feats = self.tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=1500,
                    return_tensors="np",
                )
                features = {k: raw_feats[k] for k in raw_feats}

            inputs = {k: v for k, v in features.items() if not self._input_names or k in self._input_names}
            outputs = self.compiled_model(inputs)
            logits = outputs[0].squeeze(-1)
        else:
            import torch

            features = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=1500,
                return_tensors="pt",
            )
            with torch.no_grad():
                out = self.compiled_model(**features)
                logits = out.logits.squeeze(-1).cpu().numpy()

        if np.ndim(logits) == 0:
            return [float(logits)]
        return [float(x) for x in logits]

    def score_candidates(
        self,
        transcript: str | list[str],
        episodes: list[EpisodeInfo],
        credit_boost: dict[int, float] | None = None,
    ) -> dict[int, float]:
        """Compute softmax probability distribution over episode candidates from raw logits."""
        self._init_model()

        if isinstance(transcript, str):
            chunks = [transcript]
        else:
            chunks = [c for c in transcript if c and c.strip()]
            if not chunks:
                chunks = [""]

        if len(chunks) == 1:
            logits = self._compute_logits(chunks[0], episodes)
        else:
            chunk_logits = [self._compute_logits(c, episodes) for c in chunks]
            n_eps = len(episodes)
            n_chunks = len(chunk_logits)
            logits = [
                0.75 * max(cl[j] for cl in chunk_logits) + 0.25 * (sum(cl[j] for cl in chunk_logits) / n_chunks)
                for j in range(n_eps)
            ]

        # Apply OCR credit logit boosts prior to softmax
        if credit_boost:
            for j, ep in enumerate(episodes):
                boost = credit_boost.get(ep.episode_number, 0.0)
                if boost > 0.0:
                    logits[j] += boost

        # Softmax over raw logits
        max_l = max(logits)
        exp_logits = [math.exp(l - max_l) for l in logits]
        sum_exp = sum(exp_logits)
        return {ep.episode_number: (e / sum_exp) for ep, e in zip(episodes, exp_logits)}

    def match_batch(
        self,
        transcripts: dict[Path, str | list[str]],
        episodes: list[EpisodeInfo],
        full_season_episodes: list[EpisodeInfo] | None = None,
        credit_boosts: dict[Path, dict[int, float]] | None = None,
        credit_evidence: dict[Path, list[str]] | None = None,
        file_durations: dict[Path, float] | None = None,
    ) -> list[MatchResult]:
        """Globally match multiple ripped files to unique episodes using Hungarian algorithm."""
        file_paths = list(transcripts.keys())
        n_files = len(file_paths)
        n_episodes = len(episodes)

        if n_files == 0 or n_episodes == 0:
            return []

        prob_matrix: list[list[float]] = [[0.0] * n_episodes for _ in range(n_files)]
        all_prob_dicts: list[dict[int, float]] = []

        for i, file_path in enumerate(file_paths):
            file_boost = (credit_boosts or {}).get(file_path, {})
            prob_dict = self.score_candidates(transcripts[file_path], episodes, credit_boost=file_boost)
            all_prob_dicts.append(prob_dict)
            for j, ep in enumerate(episodes):
                prob_matrix[i][j] = prob_dict.get(ep.episode_number, 0.0)

        # Apply delta >= 2 min duration constraint
        if file_durations:
            for i, file_path in enumerate(file_paths):
                f_dur = file_durations.get(file_path)
                if f_dur is not None and f_dur > 0:
                    has_compatible = any(
                        ep.runtime is not None and ep.runtime > 0 and abs(f_dur - ep.runtime) < 2.0
                        for ep in episodes
                    )
                    if has_compatible:
                        for j, ep in enumerate(episodes):
                            if ep.runtime is not None and ep.runtime > 0 and abs(f_dur - ep.runtime) >= 2.0:
                                prob_matrix[i][j] = 0.0
                                all_prob_dicts[i][ep.episode_number] = 0.0
                        row_sum = sum(prob_matrix[i])
                        if row_sum > 1e-9:
                            for j, ep in enumerate(episodes):
                                prob_matrix[i][j] /= row_sum
                                all_prob_dicts[i][ep.episode_number] = prob_matrix[i][j]

        cost_matrix = [[-p for p in row] for row in prob_matrix]
        if file_durations:
            for i, file_path in enumerate(file_paths):
                f_dur = file_durations.get(file_path)
                if f_dur is not None and f_dur > 0:
                    for j, ep in enumerate(episodes):
                        if ep.runtime is not None and ep.runtime > 0 and abs(f_dur - ep.runtime) >= 2.0:
                            cost_matrix[i][j] = 1e6

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        full_eps = full_season_episodes or episodes

        results: list[MatchResult] = []
        for r, c in zip(row_ind, col_ind):
            file_p = file_paths[r]
            assigned_ep_num = episodes[c].episode_number
            raw_ev = (credit_evidence or {}).get(file_p, [])
            evidence = [ev for ev in raw_ev if f"E{assigned_ep_num:02d}" in ev]
            full_scores = {ep.episode_number: all_prob_dicts[r].get(ep.episode_number, 0.0) for ep in full_eps}
            results.append(
                MatchResult(
                    video_path=file_p,
                    episode=episodes[c],
                    confidence=prob_matrix[r][c],
                    all_scores=full_scores,
                    credit_evidence=evidence if evidence else None,
                )
            )

        results.sort(key=lambda x: x.episode.episode_number)
        return results
