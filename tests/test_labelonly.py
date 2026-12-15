"""Label only: source images saved unchanged with their picked defects as labels."""
from __future__ import annotations

import sqlite3

import cv2
import numpy as np

from segsynth.core.export import export_dataset, label_path
from segsynth.core.imageio import read_image, read_mask, write_image
from segsynth.core.labelonly import stage_labels, summary
from segsynth.core.labeltool import decode_rle
from segsynth.core.project import LABEL_GOOD, Project


def _project(tmp_path):
    rng = np.random.default_rng(0)
    p = Project(name="Label test")
    for name in ("a.png", "b.png", "c.png", "sub/a.png"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        write_image(tmp_path / name, rng.integers(60, 120, (80, 100), dtype=np.uint8))
        p.add_image(tmp_path / name)
    a, b = p.images[0], p.images[1]
    m = np.zeros((80, 100), np.uint8)
    cv2.line(m, (10, 10), (60, 40), 1, 3)
    p.add_defect(a.id, m, "scratch")
    g = np.zeros((80, 100), np.uint8)
    cv2.circle(g, (70, 60), 6, 1, -1)
    p.add_defect(a.id, g, "ok mark").label = LABEL_GOOD
    p.add_defect(b.id, g, "dent")
    return p, m, g


def test_stage_copies_images_and_labels(tmp_path):
    p, m, g = _project(tmp_path)
    assert summary(p) == (2, 2)
    out = tmp_path / "stage"
    man = stage_labels(p, out, save_masks=True, save_overlays=True)
    assert [f["file"] for f in man["files"]] == ["images/a.png", "images/b.png", "images/c.png", "images/a_2.png"]
    assert [f["label"] for f in man["files"]] == ["bad", "bad", "good", "good"]
    assert (out / "images/a.png").read_bytes() == (tmp_path / "a.png").read_bytes()
    label_a = read_mask(label_path(out, "images/a.png"))
    assert np.array_equal(label_a > 0, m > 0)
    assert (out / "masks/a.png").is_file() and (out / "overlays/a.jpg").is_file()


def test_workspace_with_database(tmp_path):
    p, m, g = _project(tmp_path)
    with_db = tmp_path / "ws"
    stage = tmp_path / "stage"
    man = stage_labels(p, stage)
    out = export_dataset(stage, with_db, man, p.name, True, "scratch", "#ff0000", 50, 1)
    assert out["count"] == 4 and out["labeltool_db"] == "META/Label_test.sqlite"
    assert (with_db / "DATA/images/c.png").is_file()
    db = sqlite3.connect(with_db / "META/Label_test.sqlite")
    rows = db.execute("""SELECT s.SampleFilePath, a.SemanticSegmentationRunLengthCode FROM Samples s
                         JOIN SemanticSegmentationAnnotations a ON a.LinkSampleId = s.SampleId""").fetchall()
    masks = {path: decode_rle(blob) for path, blob in rows}
    assert set(masks) == {"images\\a.png", "images\\b.png", "images\\c.png", "images\\a_2.png"}
    assert np.array_equal(masks["images\\a.png"] == 2, m > 0)
    assert not (masks["images\\c.png"] == 2).any()
    anomalies = dict(db.execute("""SELECT s.SampleFilePath, a.LinkAnnotationLabelId FROM Samples s
                                   JOIN AnomalyDetectionAnnotations a ON a.LinkSampleId = s.SampleId"""))
    assert anomalies["images\\a.png"] == -2 and anomalies["images\\c.png"] == -1
    db.close()
    assert read_image(with_db / "DATA/images/b.png").shape == (80, 100)


def test_cli(tmp_path, monkeypatch, capsys):
    import sys

    from segsynth.__main__ import main

    p, *_ = _project(tmp_path)
    p.save(tmp_path / "proj")
    monkeypatch.setattr(sys, "argv", ["segsynth", "label", str(tmp_path / "proj"), str(tmp_path / "o"), "--sqlite"])
    assert main() == 0
    assert "Saved 4 images (2 with defects)" in capsys.readouterr().out
    assert (tmp_path / "o/META/Label_test.sqlite").is_file()


def test_pixel_label_images(tmp_path):
    from segsynth.core.export import pixel_label_name, write_pixel_labels

    p, m, g = _project(tmp_path)
    stage = tmp_path / "stage"
    man = stage_labels(p, stage)
    out = write_pixel_labels(stage, man, tmp_path / "pix")
    assert out == {"written": 4, "renamed": []}
    names = sorted(f.name for f in (tmp_path / "pix").iterdir())
    assert names == ["a.png", "a_2.png", "b.png", "c.png"]
    a = cv2.imread(str(tmp_path / "pix/a.png"), cv2.IMREAD_UNCHANGED)
    assert a.dtype == np.uint8 and a.ndim == 2 and a.shape == (80, 100)
    assert set(np.unique(a)) == {0, 2}
    assert np.array_equal(a == 2, m > 0)
    assert not (cv2.imread(str(tmp_path / "pix/c.png"), cv2.IMREAD_UNCHANGED) > 0).any()
    assert pixel_label_name("x.tif.png") == "x.tif.png"
    assert pixel_label_name("x.TIFF") == "x.TIFF"
    assert pixel_label_name("x.jpg") == "x.png"


def test_cli_pixel_labels(tmp_path, monkeypatch):
    import sys

    from segsynth.__main__ import main

    p, *_ = _project(tmp_path)
    p.save(tmp_path / "proj")
    monkeypatch.setattr(sys, "argv", ["segsynth", "label", str(tmp_path / "proj"), str(tmp_path / "o"),
                                      "--pixel-labels"])
    assert main() == 0
    assert (tmp_path / "o/pixel_labels/b.png").is_file()
