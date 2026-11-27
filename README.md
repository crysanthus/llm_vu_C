<div align="center">

# NeuroMap 3D

**Interactive 3D Architecture, Weight Terrain, Neuron Lattice & Training Diff Studio for Physical AI Model Files**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](backend/requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](backend/server.py)
[![React Three Fiber](https://img.shields.io/badge/Three.js-React%20Three%20Fiber-000000?logo=threedotjs&logoColor=white)](frontend/package.json)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
[![Formats](https://img.shields.io/badge/Formats-.pt%20%7C%20.gguf%20%7C%20.safetensors-8b5cf6)](#supported-physical-formats)

<br />

![NeuroMap 3D Multi-Branch Architecture Overview](docs/screenshots/01-architecture-overview.png)

*Inspecting a 54.37M-parameter multi-branch Vision + FPN + Multi-Head checkpoint (`207.6 MB`) parsed directly from disk in milliseconds—without installing PyTorch.*

</div>

---

## Why NeuroMap 3D?

Traditional 2D node-graph tools show operator lists, while loading multi-gigabyte checkpoints in PyTorch just to inspect layers wastes VRAM, disk space, and time. **NeuroMap 3D** reads physical model files directly off disk using lightweight header parsers and turns them into an interactive 3D studio:

- **Zero-PyTorch, Sub-Second Parsing:** Reads `.pt` / `.pth`, `.gguf`, and `.safetensors` headers directly in pure Python + NumPy (parses a `208 MB` checkpoint's 476 tensors and metadata in **~7–30 ms**, and never executes arbitrary pickle code).
- **On-Demand Disk Slicing:** Full weights are never loaded into RAM. Clicking a tensor streams only that single tensor's byte slice from disk to render 2D heatmaps, histograms, 3D relief terrains, and 3D neuron graphs.
- **Architecture-Aware 3D Layouts:** Automatically recognizes multi-branch Vision+FPN networks, Heterogeneous Graph Transformers (HGT), GGUF Transformer LLMs, LoRA adapters, and falls back gracefully to hierarchical 3D layouts for any arbitrary checkpoint.

---

## Visual Tour

### 1. GGUF Quantized Transformer Spine (`sample_1.gguf`)
Parse `.gguf` v2/v3 headers directly (including `Q8_0`, `Q4_0`, `Q4_K`–`Q6_K`, `F16`, `BF16`, `F32`) to inspect token embeddings, decoder blocks, residual highways, quantization breakdown, and embedded GGUF metadata.

![GGUF Transformer Spine](docs/screenshots/02-gguf-transformer-spine.png)

---

### 2. 3D Checkpoint Diff X-Ray (`sample_2.pt → sample_3.pt`)
Compare any two physical checkpoints tensor-by-tensor (`ΔL2%` and cosine similarity). Unchanged or anchored layers stay cool teal while heavily trained layers ignite along a thermal plasma ramp and extrude upward in **`Δ Drift`** height mode—complete with a clickable **Biggest Layer Shifts** leaderboard and live **`ΔW` heatmaps**.

![3D Checkpoint Diff X-Ray](docs/screenshots/03-checkpoint-diff-xray.png)

---

### 3. 3D Holographic Weight Terrain & Live Distribution Inspector
Select any stage and switch to **Terrain** (`T`) to project a displaced, vertex-colored 3D relief surface + topological contour wireframe directly above the slab (or a **3D `ΔW` Shift Terrain** in Diff mode), paired with a 2D slice heatmap, 28-bin P1–P99 histogram, L2 norm, and sparsity readout.

![3D Holographic Weight Terrain](docs/screenshots/04-weight-terrain-3d.png)

---

### 4. 3D Neuron & Synapse Lattice
Switch any selected stage to **Neurons** (`N`) to visualize volumetric **Input (cyan)** and **Output (violet)** neuron planes sized by L2 norm, linked by curved **excitatory (amber)** and **inhibitory (cyan)** synaptic filaments with animated firing pulses and a live **Top-K 3D Synapses** density slider. Works on Linear matrices, Conv2d kernels (signed kernel energy), and quantized GGUF weights.

![3D Neuron and Synapse Lattice](docs/screenshots/05-neuron-lattice-3d.png)

---

## Supported Physical Formats

| Format | Extensions | Header Parsing Strategy | On-Demand Weight Sampling |
| :--- | :--- | :--- | :--- |
| **PyTorch** | `.pt`, `.pth` | Safe restricted ZIP + pickle reader (no PyTorch dependency, extracts `model_config` & `val_metrics`) | `float32`, `float16`, `bfloat16`, `float64`, `int8/16/32/64`, `uint8` |
| **GGUF** | `.gguf` | Pure Python GGUF v2/v3 binary metadata & tensor directory reader | `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0` (+ packed preview for K-quants) |
| **Safetensors** | `.safetensors` | 8-byte length prefix + JSON header seek (auto-detects LoRA `A/B` adapters) | `F32`, `F16`, `BF16`, `F64`, integer dtypes |

---

## Included Sample Models

Three compact sample models (~12 MB total) are committed in [`sample_models/`](sample_models/) so you can test every feature—including **GGUF LLMs**, **PyTorch Graph Transformers**, **3D Weight Terrain**, **3D Neuron Lattices**, and **3D Checkpoint Diff X-Ray**—immediately after cloning. Larger checkpoints and browser uploads (`sample_models/_uploads/`) are gitignored by default.

| File | Format | Size | Parameters | Purpose |
| :--- | :--- | ---: | ---: | :--- |
| `sample_models/sample_1.gguf` | GGUF v3 (`Q8_0`/`F16`/`F32`) | 1.8 MB | 1.61M | 8-layer Transformer LLM spine + quantized weight & neuron inspection |
| `sample_models/sample_2.pt` | PyTorch (`float32`) | 5.1 MB | 1.31M | 4-layer Heterogeneous Graph Transformer (base checkpoint for Diff X-Ray) |
| `sample_models/sample_3.pt` | PyTorch (`float32`) | 5.1 MB | 1.31M | Fine-tuned Heterogeneous Graph Transformer (target checkpoint for `Sample 2 → Sample 3` Diff) |

> [!TIP]
> Drop any `.pt`, `.pth`, `.gguf`, or `.safetensors` file into `sample_models/` (or click **Open File** in the top bar to open a local disk path directly without copying gigabytes).

---

## Architecture

```mermaid
flowchart LR
    Disk["Physical Model Files\n(.pt · .gguf · .safetensors)"]
    subgraph Backend ["FastAPI Container (Python 3.12 · No PyTorch)"]
        Parsers["Safe Header Parsers\n& Byte-Slice Samplers"]
        GraphIR["Architecture Detector &\n3D Visual Graph IR"]
        Diff["Checkpoint Diff Engine\n& Neuron Graph Extractor"]
    end
    subgraph Frontend ["Nginx Container (React Three Fiber)"]
        Proxy["Nginx Reverse Proxy\n(4 GB upload streaming)"]
        Canvas["3D Studio Canvas\nSlabs · Terrain · Neurons · Diff"]
        HUD["Glassmorphic Inspector HUD\n2D Heatmaps · Histograms"]
    end

    Disk --> Parsers
    Parsers --> GraphIR
    Parsers --> Diff
    GraphIR --> Proxy
    Diff --> Proxy
    Proxy --> Canvas
    Proxy --> HUD
```

---

## Quick Start (Docker Compose)

> **Prerequisites:** Docker Engine + Docker Compose v2.

```bash
# 1. Clone and enter the repository
git clone <your-repo-url>
cd llm_vu_C

# 2. Build and launch both containers (backend + Nginx frontend)
docker compose up -d --build

# 3. Verify both containers are healthy
docker compose ps
```

Open **http://localhost:5173** in your browser.

| Service | Container | Default Port | Image Size | Role |
| :--- | :--- | :--- | ---: | :--- |
| `frontend` | `neuromap-frontend` | `5173` → `80` | ~75 MB | Compiled React Three Fiber bundle + Nginx `/api` reverse proxy |
| `backend` | `neuromap-backend` | `8010` → `8010` | ~324 MB | FastAPI zero-PyTorch parser, Diff X-Ray engine & tensor sampler |

### Mounting External Host Checkpoint Folders
Copy [`.env.example`](.env.example) to `.env` to customize ports or mount your own model directory (for example, a training server's checkpoints folder or local GGUF library):

```bash
cp .env.example .env
```

In [`docker-compose.yml`](docker-compose.yml), uncomment or add a read-only bind mount under `backend.volumes`:

```yaml
volumes:
  - ${MODELS_DIR_HOST:-./sample_models}:/models
  - /path/to/your/checkpoints:/external_models:ro
```

And set `EXTRA_MODELS_DIRS=/external_models` in `.env`, then restart with `docker compose up -d`.

### Managing the Stack
```bash
docker compose logs -f      # Stream backend + Nginx logs
docker compose down         # Stop and remove containers
```

---

## Local Development (Without Docker)

> **Prerequisites:** Python 3.12+ (with `uv` or `pip`) and Node.js 22+ (with `pnpm`).

```bash
# 1. Backend virtualenv
cd backend
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt

# 2. Frontend dependencies
cd ../frontend
pnpm install

# 3. Run both servers together
cd ..
./start.sh
```

- Frontend (Vite HMR): `http://localhost:5173`
- Backend API: `http://127.0.0.1:8010`

---

## Interactive Controls & Shortcuts

| Action | Control / Shortcut |
| :--- | :--- |
| **Orbit / Pan / Zoom** | Left-drag / Right-drag / Scroll wheel |
| **Select & Focus Stage** | Click any 3D slab or item in the left **Stages** panel |
| **Cycle 3D Stage Mode** | Double-click any 3D stage (`Solid` → `Explode` → `Terrain` → `Neurons`) |
| **Toggle Explode 3D** | `E` (floats internal sub-blocks in 3D above the stage) |
| **Toggle 3D Weight Terrain** | `T` (renders displaced 3D weight or `ΔW` relief surface) |
| **Toggle 3D Neuron Lattice** | `N` (renders volumetric input/output neurons & top-K synapses) |
| **Reset Camera to 3D Overview** | `R` (or click **3D / Top / Front / Side** in the bottom dock) |
| **Clear Selection** | `Esc` or click empty canvas space |

---

## REST API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Service status, version, and active model directories |
| `/api/models` | `GET` | Lists discovered models across `MODELS_DIR`, `_uploads/`, and `EXTRA_MODELS_DIRS` |
| `/api/model/load?path=...` | `GET` | Parses a physical model file and returns its 3D Visual Graph IR |
| `/api/model/upload` | `POST` | Streams an uploaded `.pt`/`.pth`/`.gguf`/`.safetensors` file (up to 4 GB via Nginx) |
| `/api/model/tensor-stats?path=...&tensor=...` | `GET` | Samples one tensor slice from disk (stats, 28-bin histogram, normalized 2D heatmap) |
| `/api/model/diff?base=...&target=...` | `GET` | Computes tensor-by-tensor and stage-aggregated `ΔL2%` and cosine drift |
| `/api/model/diff-tensor?base=...&target=...&tensor=...` | `GET` | Computes live `ΔW = W_target − W_base` heatmap & drift metrics for a single tensor |
| `/api/model/neuron-graph?path=...&tensor=...&top_k=120` | `GET` | Extracts volumetric input/output neuron norms and top-K excitatory/inhibitory synapses |

---

## Project Structure

```text
.
├── backend/
│   ├── Dockerfile              # Slim Python 3.12 non-root API image
│   ├── server.py               # FastAPI endpoints & in-memory caching
│   ├── graph_builder.py        # Architecture detector & 3D Visual Graph IR layouts
│   ├── diff_engine.py          # Checkpoint Diff X-Ray & ΔW tensor sampler
│   ├── neuron_graph.py         # Linear/Conv/GGUF neuron & top-K synapse extractor
│   ├── parsers/                # Zero-PyTorch .pt, .gguf, and .safetensors readers
│   └── scripts/                # Synthetic GGUF fixture generator (make_sample_gguf.py)
├── frontend/
│   ├── Dockerfile              # Multi-stage Vite build → Nginx alpine runtime
│   ├── nginx.conf              # SPA routing + 4 GB streaming /api reverse proxy
│   └── src/
│       ├── components/
│       │   ├── Scene3D.tsx             # React Three Fiber studio, slabs, ribbons & pulses
│       │   ├── WeightTerrain3D.tsx     # 3D displaced weight / ΔW heightfield surface
│       │   ├── NeuronLattice3D.tsx     # 3D instanced neuron planes & synaptic filaments
│       │   ├── InspectorPanel.tsx      # Overview, Diff leaderboard, sub-blocks & tables
│       │   ├── WeightVisualizer.tsx    # 2D heatmap canvas & P1–P99 histogram SVG
│       │   └── FileLoaderDialog.tsx    # Native <dialog> disk path & drag-and-drop loader
│       └── styles/app.css
├── docs/screenshots/           # README visual tour captures
├── sample_models/              # 3 small tracked samples (sample_1..3); larger files gitignored
├── docker-compose.yml          # Full-stack Compose orchestration
├── .env.example                # Configurable ports, mount paths, and host UID/GID
└── start.sh                    # Bare-metal dev launcher
```
