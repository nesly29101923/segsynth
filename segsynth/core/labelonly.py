"""Label only: save the source images with the defects picked on them, no synthetic images.

Every source image is copied unchanged into images/. Its label is the union of the pieces
picked on it that are labeled as defects; an image without such pieces is labeled good.
The result uses the same staging layout as a generation run, so export_dataset writes it
as a plain folder or as an AI tool workspace (DATA/images, META/<name>.sqlite).
"""
from __future__ import annotations

import datetime as _dt
import json
import shutil
from pathlib import Path
from typing import Callable

import numpy as np

from .. import __version__
from .export import label_path
from .generator import overlay
from .imageio import read_image, write_image
from .project import Project

IMAGES_DIR = "images"


def _unique_names(paths: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for p in paths:
        name = Path(p).name
        key = name.lower()
        if key in seen:
            seen[key] += 1
            stem, suffix = Path(name).stem, Path(name).suffix
            name = f"{stem}_{seen[key]}{suffix}"
            key = name.lower()
        seen[key] = seen.get(key, 1)
        out.append(name)
    return out


def summary(project: Project) -> tuple[int, int]:
    """(images with labeled defects, images without)."""
    with_defects = {d.image_id for d in project.defects if d.label == "defect" and d.mask is not None and d.mask.any()}
    n = len(project.images)
    bad = sum(1 for e in project.images if e.id in with_defects)
    return bad, n - bad


def stage_labels(
    project: Project,
    out: str | Path,
    save_masks: bool = False,
    save_overlays: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    out = Path(out)
    (out / IMAGES_DIR).mkdir(parents=True, exist_ok=True)
    if save_masks:
        (out / "masks").mkdir(parents=True, exist_ok=True)
    if save_overlays:
        (out / "overlays").mkdir(parents=True, exist_ok=True)

    entries = list(project.images)
    names = _unique_names([e.path for e in entries])
    files, samples = [], []
    for i, (entry, name) in enumerate(zip(entries, names)):
        src = Path(entry.path)
        if not src.is_file():
            raise FileNotFoundError(f"Image not found: {src}")
        img = read_image(src)
        mask = project.marked_mask(entry.id, img.shape[:2]).astype(np.uint8)
        rel = f"{IMAGES_DIR}/{name}"
        shutil.copy2(src, out / rel)
        write_image(label_path(out, rel), mask * 255)
        stem = Path(name).stem
        record = {"file": rel, "source": str(src), "defect_pixels": int(mask.sum()),
                  "defects": [d.name for d in project.defects_of(entry.id) if d.label == "defect"]}
        if save_masks:
            write_image(out / "masks" / f"{stem}.png", mask * 255)
            record["mask"] = f"masks/{stem}.png"
        if save_overlays:
            write_image(out / "overlays" / f"{stem}.jpg", overlay(img, mask))
            record["overlay"] = f"overlays/{stem}.jpg"
        label = "bad" if mask.any() else "good"
        files.append({"file": rel, "kind": "real", "label": label})
        samples.append(record)
        if progress:
            progress(i + 1, len(entries))

    manifest = {
        "tool": "SegSynth",
        "version": __version__,
        "mode": "label_only",
        "project": project.name,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "completed": True,
        "count": len(files),
        "files": files,
        "samples": samples,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
