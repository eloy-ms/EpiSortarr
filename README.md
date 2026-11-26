# EpiSortarr

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![OpenVINO](https://img.shields.io/badge/OpenVINO-2024.4-0072C6.svg)](https://docs.openvino.ai/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**EpiSortarr** is a lightweight, self-contained, and unopinionated tool designed to identify and organize scrambled MakeMKV TV episode rips. 

Unlike heavy, cloud-dependent tools or black-box LLM wrappers, EpiSortarr runs **100% offline and locally** (requiring only a free TMDB API key for season metadata). It combines **staged mathematical priors**, **hardware-accelerated OCR**, and **bipartite combinatorial optimization** to deliver high-accuracy episode matching while consuming as little compute as possible.

Includes an interactive, reactive **WebUI** running on port **9921** with real-time probability density matrices and non-destructive hardlink support.

---

## Quickstart (Up in 60 Seconds)

EpiSortarr is completely self-contained in Docker. It does not require external databases, Redis, or cloud accounts.

### 1. Configure
Create a `.env` file in the project directory:
```bash
cp .env.example .env
```
Edit `.env` and set your free [TheMovieDB API Key](https://www.themoviedb.org/settings/api) and media path:
```env
TMDB_API_KEY=your_tmdb_api_key_here
MEDIA_DIR=/path/to/your/ripped/tv-shows
PORT=9921
```

### 2. Launch
```bash
docker compose up -d
```

### 3. Open WebUI
Navigate to:
```
http://localhost:9921
```

---

## Core Philosophy

* **Unopinionated & Safe**: EpiSortarr does not force a specific folder structure on you. It works with raw multi-disc MakeMKV rips (e.g. `Disc 1/title_t00.mkv`), provides dry-run previews, and supports **non-destructive hardlinks** so your raw rips remain bit-for-bit intact for seeding or archival cold storage.
* **Minimal Compute by Design**: For a machine learning project, it is architected so that heavy neural models are a **last resort**, not the default. Physical duration checks and lightweight OCR resolve obvious episodes in milliseconds, skipping heavy speech-to-text models entirely.
* **Zero Black-Box LLM Prompting**: Disambiguation is grounded in deterministic metadata and exact mathematical optimization (Kuhn-Munkres bipartite matching), guaranteeing zero duplicate assignments and predictable, explainable results.

---

## How It Works: Mathematical Rigor & Design Rationale

When physical media is ripped, disc tracks are often deliberately scrambled or indexed arbitrarily without metadata. EpiSortarr recovers the true episode ordering through a 5-stage staged pipeline:

```
[Raw MKVs] ──► [1. Duration Outliers (Δ ≥ 2m)] ──► [2. Closing Credits GPU OCR] ──► [3. Dual-Window Audio] ──► [4. Kuhn-Munkres (Hungarian)] ──► [Organized Files]
                      │                                    │
               (Pre-Lock Outlier)                   (Pre-Lock Credits)
                      └─────────────► [Skip Neural Models] ◄┘
```

### 1. Physical Runtime Monotonicity Constraint ($\Delta \ge 2\text{ min}$)
* **The Insight**: Video files contain a physical property that no obfuscation can alter: exact stream duration. Empirical analysis across 175+ season episode pairs demonstrated that when canonical runtimes differ by $\ge 2.0$ minutes, runtime monotonicity between metadata and actual video files is **100% concordant (zero discordance)**.
* **The Optimization**: Before touching any neural network, EpiSortarr scans candidate blocks (discs) for runtime outliers. If an episode runtime differs by $\ge 2.0$ minutes from all other candidates (e.g. a 40-minute episode among 43-minute episodes), and exactly one file matches within $1.0$ minute, that file is **immediately locked at 100% certainty**. Costly Whisper transcription is completely bypassed for that file.
* **The Constraint**: In subsequent Hungarian matching, any pairing $(f_i, e_j)$ where $|D(f_i) - R(e_j)| \ge 2.0\text{ min}$ is masked with a prohibitive cost penalty ($c_{i,j} = 10^6$), mathematically barring impossible duration mismatches.

### 2. Optical Signal Extraction & Cross-File Frequency De-Noising
* **The Insight**: The final 60–90 seconds of television episodes feature closing credits rolls that list episodic guest stars.
* **Hardware Acceleration**: A custom `GpuOcrEngine` compiles DBNet detection and SVTR text recognition models to your GPU via **Intel Arc OpenVINO Level Zero** or **NVIDIA CUDA**, processing frames in **~40–100ms** with persistent disk caching.
* **The De-Noising Problem**: In television production, staff writers, story editors, and directors almost always hold season-long corporate titles (e.g. *Executive Story Editor*, *Producer*) in the closing crawl of **every single episode**, even though TMDB only credits them on the specific script they authored. Naive matching causes severe false-positive locks.
* **Cross-File Frequency Analysis**: EpiSortarr analyzes name frequencies across *all* files in a disc batch. Any person name appearing in $> 1$ file is automatically recognized as recurring crew and stripped from exclusive consideration. Only genuine episodic guest stars unique to a single episode within the block can trigger an exclusive lock.

### 3. Dual-Window Acoustic Sampling
* **The Insight**: Transcribing an entire 45-minute episode is slow, compute-heavy, and counter-productive (cold-open recaps from previous episodes and intro themes inject false dialogue signals).
* **Targeted Slicing**: EpiSortarr slices two strategic windows:
  * **Window 1 (Act I)**: Minute 3.0 to 11.0 (captures initial narrative setup).
  * **Window 2 (Mid-Episode)**: Minute 16.0 to 24.0 (captures unique plot developments).
* **Speech-to-Text**: Dialogue is extracted locally via parallel Whisper workers (`faster-whisper` / `whisper-base.en-fp16-ov`), completing in seconds.

### 4. Discriminative Cross-Encoder & Kuhn-Munkres Optimization
* **Semantic Scoring**: Dialogue transcripts are cross-checked against canonical episode profiles (enriched with TVmaze character plot dynamics) using a cross-encoder (`BAAI/bge-reranker-v2-m3`). Scores are combined via weighted pooling ($0.75 \cdot \max + 0.25 \cdot \text{mean}$) to produce calibrated logit distributions.
* **Global Optimization**: Independent argmax classification fails because two files might weakly share keywords with the same episode. We formulate the final mapping as a **Maximum Weight Bipartite Matching** problem:
  $$\max_{\pi \in S_n} \sum_{i=1}^n P(f_i \to e_{\pi(i)})$$
  Solved in $O(n^3)$ via the Kuhn-Munkres (Hungarian) algorithm, guaranteeing globally optimal, non-duplicate 1-to-1 episode assignments.

### 5. Interactive State Conditioning (Wavefunction Collapse UI)
* **The Matrix**: The WebUI displays a 2D **Probability Density Matrix** (Confusion Heatmap) showing the exact probability of every file against every season candidate.
* **Observation / Measurement**: If a user inspects the matrix and manually pins a file to an episode:
  1. The measured state for that file collapses to **100% certainty** ($P=1.0$).
  2. **Pauli Exclusion**: The probability of ANY other candidate file claiming that episode immediately drops to **0.0**.
  3. **Amplitude Rescaling**: Marginal probabilities across surviving unassigned episodes rescale proportionally, renormalizing to $1.0$.
  4. The Hungarian algorithm re-executes dynamically on the surviving sub-matrix, instantly repairing all downstream assignments.

---

## Interactive WebUI

Launch via Docker Compose and open `http://localhost:9921`:

* **Multi-Disc Season Browser**: Select individual ripped folders or click **💿 Select All Season Discs** to automatically bundle sibling folders (e.g. Discs 1 through 4).
* **Smart Heuristic Pre-Filtering**: Automatically filters out audiobooks (e.g. ~6 Mbps commentary tracks vs ~20+ Mbps episodes) and short featurettes using configurable duration and bitrate floors.
* **Probability Density Heatmap**: Inspect model confidence cell-by-cell. Easily spot low-margin ambiguities before renaming.
* **One-Click Pin / Exclusion**: Click any matrix cell to pin an episode, or click `✕ Exclude` to drop extras and re-solve Hungarian assignments dynamically.
* **Live SSE Telemetry**: Real-time progress bar and log stream with zero client polling.
* **Atomic Rename or Hardlink**: Apply in-place or generate clean Sonarr-ready hardlinks (`Series - S01E01 - Title.mkv`).

---

## Headless CLI Usage

EpiSortarr is fully scriptable for automated pipelines and headless servers:

```bash
# Dry-run identification on a disc folder:
docker compose run --rm episode-sorter episortarr \
  --series "Marvel's Daredevil" \
  --season 1 \
  "/data/remuxes/Marvel's Daredevil Season 1 Disc 1"

# Apply in-place renaming:
docker compose run --rm episode-sorter episortarr \
  --series "Marvel's Daredevil" \
  --season 1 \
  --apply \
  "/data/remuxes/Marvel's Daredevil Season 1 Disc 1"

# Safe hardlink mode (preserves original remuxes for seeding):
docker compose run --rm episode-sorter episortarr \
  --series "Marvel's Daredevil" \
  --season 1 \
  --apply \
  --mode hardlink \
  --output-dir "/data/media/TV-Shows/Marvel's Daredevil/Season 01" \
  "/data/remuxes/Marvel's Daredevil Season 1 Disc 1"
```

---

## Hardware Acceleration

EpiSortarr is optimized to run efficiently on low-power servers, mini-PCs, and standard desktops:

* **CPU**: Multi-threaded CTranslate2 / OpenVINO execution (consumes < 800 MB RAM peak).
* **Intel Arc dGPU / iGPU**: Fully supported out-of-the-box via `/dev/dri` pass-through using Level Zero and OpenVINO 2024+.
* **NVIDIA GPU**: Automatic CUDA acceleration for Whisper and PyTorch reranker when available.

---

## Configuration Reference (`.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TMDB_API_KEY` | *(Required)* | Free API key from themoviedb.org |
| `PORT` | `9921` | WebUI listening port |
| `HOST` | `0.0.0.0` | WebUI listening host |
| `DATA_DIR` | `/data/remuxes` | Host media path mounted inside container |
| `WHISPER_MODEL` | `base.en` | Whisper speech model (`tiny.en`, `base.en`, `small.en`) |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder semantic model |
| `DEFAULT_DUAL_WINDOW` | `true` | Enables dual-window audio extraction (Act I + Mid-Episode) |
| `DEFAULT_OCR_CREDITS` | `true` | Enables GPU closing credits OCR pre-identification |
| `OCR_TAIL_SECONDS` | `60.0` | Credits window duration in seconds |
| `OCR_SAMPLE_INTERVAL` | `1.0` | OCR frame sampling interval in seconds (how often frames are captured) |
| `MIN_DURATION` | `20` | Minimum video duration in minutes (filters extras) |
| `MAX_DURATION` | `70` | Maximum video duration in minutes (filters movie bonuses) |
| `MIN_BITRATE_MBPS` | `10.0` | Minimum bitrate in Mbps (filters low-bitrate audiobooks) |
| `DEVICE` | `auto` | Inference device (`auto`, `gpu`, `cpu`) |

---

## License

MIT License. Free and open source for personal and community use.
