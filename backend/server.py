from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from diff_engine import compute_checkpoint_diff, sample_tensor_diff_stats
from graph_builder import build_visual_graph
from neuron_graph import extract_neuron_graph
from parsers import SUPPORTED_EXTENSIONS, ParsedModel, parse_model_file, sample_tensor_stats

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(ROOT_DIR / "sample_models"))).expanduser().resolve()
UPLOAD_DIR = SAMPLE_MODELS_DIR / "_uploads"
SAMPLE_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _get_extra_model_dirs() -> list[Path]:
    raw = os.environ.get("EXTRA_MODELS_DIRS", "").strip()
    if not raw:
        return []
    dirs: list[Path] = []
    for chunk in re.split(r"[,:]", raw):
        c = chunk.strip()
        if not c:
            continue
        p = Path(c).expanduser().resolve()
        if p.exists() and p.is_dir():
            dirs.append(p)
    return dirs


app = FastAPI(
    title="NeuroMap 3D — AI Model Visualizer API",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple in-memory caches keyed by file identity (path, mtime_ns, size)
_PARSE_CACHE: dict[tuple[str, int, int], tuple[ParsedModel, dict[str, Any]]] = {}
_STATS_CACHE: dict[tuple[str, int, int, str, int], dict[str, Any]] = {}
_DIFF_CACHE: dict[tuple[str, int, int, str, int, int], dict[str, Any]] = {}
_NEURON_CACHE: dict[tuple[str, int, int, str, int, int, int], dict[str, Any]] = {}


def _resolve_model_path(raw_path: str) -> Path:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        in_samples = (SAMPLE_MODELS_DIR / raw_path).resolve()
        if in_samples.exists():
            return in_samples
        in_uploads = (UPLOAD_DIR / raw_path).resolve()
        if in_uploads.exists():
            return in_uploads
        for extra_dir in _get_extra_model_dirs():
            in_extra = (extra_dir / raw_path).resolve()
            if in_extra.exists():
                return in_extra
        candidate = (ROOT_DIR / raw_path).resolve()
    else:
        candidate = candidate.resolve()

    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Model file not found: {raw_path}")
    return candidate


def _get_parsed_and_graph(path: Path) -> tuple[ParsedModel, dict[str, Any]]:
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key in _PARSE_CACHE:
        return _PARSE_CACHE[key]
    try:
        parsed = parse_model_file(path)
        graph = build_visual_graph(parsed)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse {path.name}: {exc}") from exc

    if len(_PARSE_CACHE) > 24:
        _PARSE_CACHE.pop(next(iter(_PARSE_CACHE)))
    _PARSE_CACHE[key] = (parsed, graph)
    return parsed, graph


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "0.2.0",
        "sample_dir": str(SAMPLE_MODELS_DIR),
        "extra_dirs": [str(d) for d in _get_extra_model_dirs()],
    }


def _iter_model_files(base_dir: Path, max_depth: int = 1) -> list[Path]:
    found: list[Path] = []
    if not base_dir.exists():
        return found
    base_parts = len(base_dir.parts)
    for root, dirs, files in os.walk(base_dir):
        root_p = Path(root)
        depth = len(root_p.parts) - base_parts
        # Prune caches, virtualenvs, and hidden dirs
        dirs[:] = [
            d
            for d in sorted(dirs)
            if not d.startswith(".")
            and d not in ("_uploads", "__pycache__", "node_modules")
            and not d.startswith("cache")
            and depth < max_depth
        ]
        for fname in sorted(files):
            fp = root_p / fname
            if fp.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(fp)
    return found


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    candidates: list[tuple[Path, bool]] = []

    for p in _iter_model_files(SAMPLE_MODELS_DIR, max_depth=1):
        candidates.append((p, False))
    if UPLOAD_DIR.exists():
        for p in sorted(UPLOAD_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                candidates.append((p, True))
    for extra_dir in _get_extra_model_dirs():
        for p in _iter_model_files(extra_dir, max_depth=2):
            candidates.append((p, False))

    seen: set[str] = set()
    for p, is_uploaded in candidates:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        st = p.stat()
        cache_key = (rp, st.st_mtime_ns, st.st_size)
        quick: dict[str, Any] = {}
        if cache_key in _PARSE_CACHE:
            s = _PARSE_CACHE[cache_key][1]["summary"]
            quick = {
                "architecture_family": s["architecture_family"],
                "total_params": s["total_params"],
                "total_tensors": s["total_tensors"],
                "layer_count": s["layer_count"],
            }
        items.append(
            {
                "id": f"_uploads/{p.name}" if is_uploaded else p.name,
                "name": p.name,
                "path": rp,
                "format": p.suffix.lower().lstrip("."),
                "size_bytes": st.st_size,
                "is_uploaded": is_uploaded,
                **quick,
            }
        )

    def _sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
        nm = item["name"].lower()
        if item["is_uploaded"]:
            return (2, 0, nm)
        m = re.match(r"^sample[_-]?(\d+)", nm)
        if m:
            return (0, int(m.group(1)), nm)
        return (1, 0, nm)

    items.sort(key=_sort_key)
    return {"models": items, "sample_dir": str(SAMPLE_MODELS_DIR)}


@app.get("/api/model/load")
def load_model(path: str = Query(..., description="Sample filename or absolute path on disk")) -> dict[str, Any]:
    resolved = _resolve_model_path(path)
    _, graph = _get_parsed_and_graph(resolved)
    return graph


@app.post("/api/model/upload")
async def upload_model(file: UploadFile = File(...)) -> dict[str, Any]:
    orig_name = file.filename or "uploaded_model.pt"
    ext = Path(orig_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported extension '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(orig_name).stem).strip("._") or "model"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / f"{safe_stem}{ext}"

    try:
        with open(dest, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f, length=1024 * 1024)
    finally:
        await file.close()

    _, graph = _get_parsed_and_graph(dest.resolve())
    return graph


@app.get("/api/model/tensor-stats")
def get_tensor_stats(
    path: str = Query(...),
    tensor: str = Query(...),
    grid_size: int = Query(36, ge=8, le=80),
) -> dict[str, Any]:
    resolved = _resolve_model_path(path)
    st = resolved.stat()
    skey = (str(resolved), st.st_mtime_ns, st.st_size, tensor, grid_size)
    if skey in _STATS_CACHE:
        return _STATS_CACHE[skey]

    parsed, _ = _get_parsed_and_graph(resolved)
    try:
        result = sample_tensor_stats(parsed, tensor, grid_size=grid_size)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not sample tensor '{tensor}': {exc}") from exc

    if len(_STATS_CACHE) > 128:
        _STATS_CACHE.pop(next(iter(_STATS_CACHE)))
    _STATS_CACHE[skey] = result
    return result


@app.get("/api/model/diff")
def diff_models(
    base: str = Query(..., description="Base checkpoint path (before)"),
    target: str = Query(..., description="Target checkpoint path (after)"),
) -> dict[str, Any]:
    base_p = _resolve_model_path(base)
    target_p = _resolve_model_path(target)
    sb, st = base_p.stat(), target_p.stat()
    dkey = (str(base_p), sb.st_mtime_ns, sb.st_size, str(target_p), st.st_mtime_ns, st.st_size)
    if dkey in _DIFF_CACHE:
        return _DIFF_CACHE[dkey]

    base_model, _ = _get_parsed_and_graph(base_p)
    target_model, target_graph = _get_parsed_and_graph(target_p)
    try:
        result = compute_checkpoint_diff(base_model, target_model, target_graph)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Checkpoint diff failed: {exc}") from exc

    if len(_DIFF_CACHE) > 16:
        _DIFF_CACHE.pop(next(iter(_DIFF_CACHE)))
    _DIFF_CACHE[dkey] = result
    return result


@app.get("/api/model/diff-tensor")
def diff_tensor(
    base: str = Query(...),
    target: str = Query(...),
    tensor: str = Query(...),
    grid_size: int = Query(36, ge=8, le=80),
) -> dict[str, Any]:
    base_p = _resolve_model_path(base)
    target_p = _resolve_model_path(target)
    base_model, _ = _get_parsed_and_graph(base_p)
    target_model, _ = _get_parsed_and_graph(target_p)
    try:
        return sample_tensor_diff_stats(base_model, target_model, tensor, grid_size=grid_size)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/model/neuron-graph")
def get_neuron_graph(
    path: str = Query(...),
    tensor: str = Query(...),
    max_in: int = Query(18, ge=4, le=32),
    max_out: int = Query(18, ge=4, le=32),
    top_k: int = Query(120, ge=10, le=360),
) -> dict[str, Any]:
    resolved = _resolve_model_path(path)
    st = resolved.stat()
    nkey = (str(resolved), st.st_mtime_ns, st.st_size, tensor, max_in, max_out, top_k)
    if nkey in _NEURON_CACHE:
        return _NEURON_CACHE[nkey]

    parsed, _ = _get_parsed_and_graph(resolved)
    try:
        result = extract_neuron_graph(parsed, tensor, max_in=max_in, max_out=max_out, top_k=top_k)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not extract neuron graph: {exc}") from exc

    if len(_NEURON_CACHE) > 96:
        _NEURON_CACHE.pop(next(iter(_NEURON_CACHE)))
    _NEURON_CACHE[nkey] = result
    return result
