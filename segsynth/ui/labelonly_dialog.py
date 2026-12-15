"""Dialog: save the source images with their picked defects as labels (no synthetic data)."""
from __future__ import annotations

import tempfile
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QColorDialog, QDialog, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLineEdit,
    QMessageBox, QProgressBar, QPushButton, QVBoxLayout,
)

from ..core.export import DATA_DIR, META_DIR, PIXEL_LABELS_DIR, db_file_name, export_dataset, write_pixel_labels
from ..core.labelonly import IMAGES_DIR, stage_labels, summary
from .qt_utils import label
from .state import AppState

SETTINGS_KEY = "label_only_dir"
PIXEL_TIP = ("One image per image with the same file name; pixel value 0 = Background, 2 = defect.\n"
             "In the label tool: Import Data → Pixel Label Images, select this folder, untick Gapless Indices.")


def _safe_name(text: str) -> str:
    keep = "".join(c if c.isalnum() or c in " -_" else "_" for c in text).strip()
    return keep or "labels"


class LabelOnlyDialog(QDialog):
    def __init__(self, state: AppState, settings, parent=None):
        super().__init__(parent)
        self.state = state
        self.settings = settings
        self.saved_to: Path | None = None
        self.setWindowTitle("Save labels only")
        self.setMinimumWidth(620)
        s = state.project.settings

        v = QVBoxLayout(self)
        v.setContentsMargins(22, 18, 22, 18)
        v.setSpacing(10)
        v.addWidget(label("SAVE LABELS ONLY", "SectionLabel"))
        intro = label(
            "Saves your source images unchanged, labeled with the defects you picked on them. "
            "No synthetic images are created.\n"
            "Pieces marked “Good part” are not labeled. An image without picked defects is saved as "
            "good, so pick every defect on every image you include.", "Muted", wrap=True)
        intro.setMinimumHeight(intro.heightForWidth(560) + 4)
        v.addWidget(intro)
        bad, good = summary(state.project)
        self.summary = label(f"<b>{bad + good}</b> images · {bad} with defects (not good) · "
                             f"{good} without (good)", wrap=True)
        self.summary.setTextFormat(Qt.RichText)
        v.addWidget(self.summary)

        v.addSpacing(4)
        v.addWidget(label("DESTINATION", "SectionLabel"))
        row = QHBoxLayout()
        self.path = QLineEdit(settings.value(SETTINGS_KEY, "", type=str) if settings else "")
        self.path.setPlaceholderText("Choose a folder…")
        browse = QPushButton("Browse…")
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        v.addLayout(row)
        self.subfolder = QCheckBox("Create a subfolder named after the dataset")
        self.subfolder.setChecked(True)
        v.addWidget(self.subfolder)

        v.addSpacing(4)
        v.addWidget(label("LABEL TOOL", "SectionLabel"))
        self.sqlite = QCheckBox("Generate a .sqlite file (ready for the AI tool)")
        self.sqlite.setChecked(True)
        v.addWidget(self.sqlite)
        crow = QHBoxLayout()
        crow.setSpacing(8)
        crow.addWidget(label("Defect class", "Muted"))
        self.class_name = QLineEdit(s.labeltool_class_name)
        self.class_name.setPlaceholderText("defect")
        self.class_name.setMaximumWidth(220)
        self.color = s.labeltool_class_color
        self.color_btn = QPushButton()
        self.color_btn.setFixedWidth(44)
        self.color_btn.setToolTip("Colour of the defect class in the label tool.")
        crow.addWidget(self.class_name)
        crow.addWidget(self.color_btn)
        crow.addSpacing(16)
        crow.addWidget(label("Validation", "Muted"))
        self.validate = QDoubleSpinBox()
        self.validate.setRange(0, 50)
        self.validate.setDecimals(0)
        self.validate.setSingleStep(5)
        self.validate.setSuffix(" %")
        self.validate.setValue(s.labeltool_validate_percent)
        self.validate.setToolTip("Share of images marked VALIDATE. The AI tool needs validation images to train.")
        crow.addWidget(self.validate)
        crow.addStretch(1)
        v.addLayout(crow)
        self.pixel = QCheckBox("Pixel label images for the label tool import (pixel_labels/)")
        self.pixel.setChecked(s.save_pixel_labels)
        self.pixel.setToolTip(PIXEL_TIP)
        v.addWidget(self.pixel)
        self.masks = QCheckBox("Also save black/white masks (masks/)")
        self.overlays = QCheckBox("Also save overlays to check the labels (overlays/)")
        self.overlays.setChecked(True)
        v.addWidget(self.masks)
        v.addWidget(self.overlays)

        self.preview = label("", "Muted", wrap=True)
        v.addWidget(self.preview)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        v.addWidget(self.bar)
        self.result = label("", "Muted", wrap=True)
        v.addWidget(self.result)

        buttons = QHBoxLayout()
        self.open_btn = QPushButton("Open folder")
        self.open_btn.setEnabled(False)
        close = QPushButton("Close")
        self.save_btn = QPushButton("Save labels")
        self.save_btn.setObjectName("Primary")
        self.save_btn.setMinimumWidth(140)
        buttons.addWidget(self.open_btn)
        buttons.addStretch(1)
        buttons.addWidget(close)
        buttons.addWidget(self.save_btn)
        v.addLayout(buttons)

        browse.clicked.connect(self._browse)
        close.clicked.connect(self.reject)
        self.save_btn.clicked.connect(self.save)
        self.open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.saved_to))))
        self.color_btn.clicked.connect(self._pick_color)
        for sig in (self.path.textChanged, self.subfolder.toggled, self.sqlite.toggled, self.class_name.textChanged,
                    self.pixel.toggled):
            sig.connect(self._update)
        self._show_color()
        self._update()

    def _show_color(self) -> None:
        self.color_btn.setStyleSheet(
            f"QPushButton {{ background: {self.color}; border: 1px solid #3d4554; border-radius: 6px; }}"
            f"QPushButton:disabled {{ background: #2c323d; }}")

    def _pick_color(self) -> None:
        c = QColorDialog.getColor(QColor(self.color), self, "Defect class colour")
        if c.isValid():
            self.color = c.name()
            self._show_color()

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Save labels to", self.path.text())
        if d:
            self.path.setText(d)

    def destination(self) -> Path | None:
        text = self.path.text().strip()
        if not text:
            return None
        base = Path(text)
        return base / _safe_name(self.state.project.name) if self.subfolder.isChecked() else base

    def _update(self, *_) -> None:
        on = self.sqlite.isChecked()
        for w in (self.class_name, self.color_btn, self.validate):
            w.setEnabled(on)
        dest = self.destination()
        if dest:
            layout = (f"{DATA_DIR}\\{IMAGES_DIR}\\   {META_DIR}\\{db_file_name(self.state.project.name)}"
                      if on else f"{IMAGES_DIR}\\")
            if self.pixel.isChecked():
                layout += f"   {PIXEL_LABELS_DIR}\\"
            self.preview.setText(f"Will be saved to: {dest}\n    {layout}   manifest.json")
        else:
            self.preview.setText("")
        self.save_btn.setEnabled(dest is not None and bool(self.state.project.images))

    def save(self) -> None:
        dest = self.destination()
        if dest is None:
            return
        proj = self.state.project
        bad, _ = summary(proj)
        if bad == 0:
            r = QMessageBox.question(self, "No defects picked",
                                     "No image has a picked defect, so every image will be labeled good. Continue?")
            if r != QMessageBox.Yes:
                return
        if dest.exists() and any(dest.iterdir()):
            r = QMessageBox.question(self, "Folder not empty",
                                     f"{dest}\nalready contains files. Files with the same name will be "
                                     "overwritten. Continue?")
            if r != QMessageBox.Yes:
                return
        s = proj.settings
        s.labeltool_class_name = self.class_name.text().strip() or "defect"
        s.labeltool_class_color = self.color
        s.labeltool_validate_percent = self.validate.value()
        s.save_pixel_labels = self.pixel.isChecked()
        self.state.mark_dirty()
        if self.settings is not None:
            self.settings.setValue(SETTINGS_KEY, self.path.text().strip())

        self.bar.setRange(0, len(proj.images))
        self.bar.setValue(0)
        self.bar.setVisible(True)
        self.save_btn.setEnabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            with tempfile.TemporaryDirectory(prefix="segsynth_labels_") as tmp:
                def step(i, n):
                    self.bar.setValue(i)
                    QApplication.processEvents()

                manifest = stage_labels(proj, tmp, self.masks.isChecked(), self.overlays.isChecked(), step)
                out = export_dataset(tmp, dest, manifest, proj.name, self.sqlite.isChecked(),
                                     s.labeltool_class_name, s.labeltool_class_color,
                                     s.labeltool_validate_percent, s.seed)
                pix = write_pixel_labels(tmp, manifest, dest / PIXEL_LABELS_DIR) if self.pixel.isChecked() else None
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
            self.bar.setVisible(False)
            self._update()
        text = f"Saved {out['count']:,} images to {dest}"
        if out["labeltool_db"]:
            sp = out["splits"]
            text += f" · database {out['labeltool_db']} ({sp['TRAIN']:,} train, {sp['VALIDATE']:,} validate)"
        if pix:
            text += f" · {pix['written']:,} pixel label images in {PIXEL_LABELS_DIR}"
            if pix["renamed"]:
                text += f" ({len(pix['renamed'])} saved as .png because the image is a JPEG)"
        self.result.setText(text)
        self.saved_to = dest
        self.open_btn.setEnabled(True)

