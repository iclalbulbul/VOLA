"""
Ana interaktif arayüz — hocanın MATLAB kontrol panelinin Python/PyQt karşılığı.

Farkı: hocanın demosu sabit/prosedürel bir anatomi çiziyor. Bu arayüz,
kullanıcının seçtiği GERÇEK bir BT dosyasını modele verip, o hastaya özel
tahmini üretip görselleştiriyor.

Çalıştırma:
    python -m src.gui.app
"""

import sys
import os
import yaml
import torch
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from src.inference.predict_and_visualize import predict_from_filepath, postprocess_tumor_mask, predict_with_probability
from src.visualization.combine_full_scene import build_combined_scene
from src.visualization.lung_context import get_lung_context_mask
from src.visualization.mesh_export import label_to_mesh
from PyQt5.QtCore import QThread, pyqtSignal, QEvent, QPointF
from PyQt5.QtWidgets import QProgressDialog
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QPainter, QColor, QPen
from PyQt5.QtWidgets import QDialog
from PyQt5.QtWidgets import QSizePolicy
import pyvista as pv
from pyvistaqt import QtInteractor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSlider, QLabel, QPushButton, QColorDialog, QFileDialog, QTabWidget,
    QGroupBox, QMessageBox, QScrollArea, QCheckBox, QFrame, QSplitter,
    QStackedWidget
)
from PyQt5.QtCore import Qt

class Worker(QThread):
    """Ağır işlemleri (model tahmini, TotalSegmentator vb.) arayüzü
    dondurmadan arka planda çalıştırmak için genel amaçlı yardımcı thread.
    """
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.fn(*self.args, **self.kwargs)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))

class SpinnerWidget(QWidget):
    """QPainter ile çizilen, döner noktalardan oluşan özel yükleniyor animasyonu."""
    def __init__(self, parent=None, size=64, dot_count=10, color="#4a90ff"):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.dot_count = dot_count
        self.color = QColor(color)
        self.angle = 0

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._rotate)
        self.timer.start(60)  # ms -- animasyon hızı

    def _rotate(self):
        self.angle = (self.angle + 12) % 360
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        radius = min(w, h) / 2 - 6
        cx, cy = w / 2, h / 2
        dot_radius = radius / 6

        for i in range(self.dot_count):
            dot_angle = self.angle + i * (360 / self.dot_count)
            import math
            rad = math.radians(dot_angle)
            x = cx + radius * math.cos(rad)
            y = cy + radius * math.sin(rad)

            # Kuyruk efekti: dönüş yönündeki noktalar daha soluk
            opacity = 255 - int((i / self.dot_count) * 200)
            color = QColor(self.color)
            color.setAlpha(max(30, opacity))

            painter.setBrush(color)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(int(x - dot_radius), int(y - dot_radius), int(dot_radius * 2), int(dot_radius * 2))

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)


class BusyDialog(QDialog):
    """Ortasında dönen spinner ve altında açıklama metni olan, modal yükleniyor penceresi."""
    def __init__(self, parent, text: str):
        super().__init__(parent)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setModal(True)
        self.setFixedSize(240, 160)
        self.setStyleSheet("""
            QDialog { background-color: #1a1f28; border: 1px solid #34456b; border-radius: 14px; }
            QLabel { color: #cdd6e6; font-size: 12px; }
        """)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)

        self.spinner = SpinnerWidget(self)
        layout.addWidget(self.spinner, alignment=Qt.AlignCenter)

        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.label)

    def closeEvent(self, event):
        self.spinner.timer.stop()
        super().closeEvent(event)


class SlicePanel(QFrame):
    state_changed = pyqtSignal()

    def __init__(self, view_name: str, title: str, parent=None):
        super().__init__(parent)
        self.view_name = view_name
        self._wheel_accumulator = 0.0
        self._pan_active = False
        self._pan_start = None
        self._base_xlim = None
        self._base_ylim = None
        self._display_xlim = None
        self._display_ylim = None
        self._zoom = 1.0
        self._pan_offset_x = 0.0
        self._pan_offset_y = 0.0
        self._render_zoom = 1.0
        self._contrast = 1.0
        self._brightness = 0.0
        self._tool_mode = "browse"
        self._measure_start = None
        self._measure_current = None
        self._spacing_xy = (1.0, 1.0)
        self._annotations = []
        self._markers = []
        self._last_render_args = None
        self._base_shape = None
        self._render_rotation = 0
        self.setObjectName("slicePanel")
        self.setFrameShape(QFrame.StyledPanel)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.figure = Figure(facecolor="#12161c", constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(220)
        self.canvas.installEventFilter(self)
        self.canvas.setMouseTracking(True)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor("#12161c")
        self.ax.axis("off")

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(6)

        self.title_label = QLabel(title)
        self.title_label.setAlignment(Qt.AlignCenter)
        root_layout.addWidget(self.title_label)
        root_layout.addWidget(self.canvas, stretch=1)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(100)
        self.slider.setValue(50)

        controls = QHBoxLayout()
        controls.setSpacing(6)
        controls.addWidget(QLabel("Ayarlar"))
        controls.addWidget(self.slider, stretch=1)

        self.fit_btn = QPushButton("⌂")
        self.fit_btn.setToolTip("Görüntüyü pencereye sığdır")
        controls.addWidget(self.fit_btn)

        self.reset_btn = QPushButton("↺")
        self.reset_btn.setToolTip("Görüntüyü sıfırla")
        controls.addWidget(self.reset_btn)

        self.rot_btn = QPushButton("↻")
        self.rot_btn.setToolTip("90° döndür")
        controls.addWidget(self.rot_btn)

        self.zoom_in_btn = QPushButton("＋")
        controls.addWidget(self.zoom_in_btn)

        self.zoom_out_btn = QPushButton("－")
        controls.addWidget(self.zoom_out_btn)

        self.expand_btn = QPushButton("⤢")
        self.expand_btn.setToolTip("Bu paneli büyüt")
        controls.addWidget(self.expand_btn)

        root_layout.addLayout(controls)

        
        tone_row = QHBoxLayout()
        tone_row.setSpacing(6)
        tone_row.addWidget(QLabel("Kontrast"))
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setMinimum(25)
        self.contrast_slider.setMaximum(250)
        self.contrast_slider.setValue(100)
        tone_row.addWidget(self.contrast_slider, stretch=1)
        tone_row.addWidget(QLabel("Parlaklık"))
        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setMinimum(-100)
        self.brightness_slider.setMaximum(100)
        self.brightness_slider.setValue(0)
        tone_row.addWidget(self.brightness_slider, stretch=1)
        root_layout.addLayout(tone_row)

        self.fit_btn.clicked.connect(self.fit_to_window)
        self.reset_btn.clicked.connect(self.reset_view)
        self.contrast_slider.valueChanged.connect(self._on_tone_changed)
        self.brightness_slider.valueChanged.connect(self._on_tone_changed)

    def set_tool_mode(self, mode: str):
        self._tool_mode = mode
        self._measure_start = None
        self._measure_current = None

    def set_plane_spacing(self, spacing_xy):
        self._spacing_xy = spacing_xy

    def clear_overlays(self):
        self._annotations = []
        self._markers = []
        self._measure_start = None
        self._measure_current = None
        self._redraw_from_cache()

    def eventFilter(self, watched, event):
        if watched is self.canvas and event.type() == QEvent.Wheel:
            delta = event.angleDelta().y()
            if delta:
                if event.modifiers() & Qt.ControlModifier:
                    self._apply_zoom(1.12 if delta > 0 else 1 / 1.12)
                else:
                    self._wheel_accumulator += delta / 120.0
                    steps = int(self._wheel_accumulator)
                    if steps:
                        self._wheel_accumulator -= steps
                        step_size = max(1, abs(steps))
                        new_value = self.slider.value() + (step_size if steps > 0 else -step_size)
                        self.slider.setValue(max(self.slider.minimum(), min(self.slider.maximum(), new_value)))
                event.accept()
                return True
        if watched is self.canvas and event.type() == QEvent.MouseButtonPress:
            if event.button() == Qt.LeftButton:
                if self._tool_mode == "measure":
                    point = self._image_point_from_event(event)
                    if point is None:
                        return True
                    self._measure_start = point
                    self._measure_current = point
                    self._redraw_from_cache()
                    event.accept()
                    return True
                if self._tool_mode == "marker":
                    point = self._image_point_from_event(event)
                    if point is not None:
                        self._markers.append(point)
                        self._redraw_from_cache()
                    event.accept()
                    return True
                self._pan_active = True
                self._pan_start = event.pos()
                self._display_xlim = self.ax.get_xlim()
                self._display_ylim = self.ax.get_ylim()
                self.canvas.setCursor(Qt.ClosedHandCursor)
                event.accept()
                return True
        if watched is self.canvas and event.type() == QEvent.MouseMove and self._pan_active:
            if self._pan_start is not None and self._display_xlim is not None and self._display_ylim is not None:
                dx = event.pos().x() - self._pan_start.x()
                dy = event.pos().y() - self._pan_start.y()
                width = max(1.0, float(self.canvas.width()))
                height = max(1.0, float(self.canvas.height()))
                x0, x1 = self._display_xlim
                y0, y1 = self._display_ylim
                x_shift = -(dx / width) * (x1 - x0)
                y_shift = (dy / height) * (y0 - y1)
                new_x0 = x0 + x_shift
                new_x1 = x1 + x_shift
                new_y0 = y0 + y_shift
                new_y1 = y1 + y_shift
                self._pan_offset_x = 0.0 if self._base_xlim is None else new_x0 - self._base_xlim[0]
                self._pan_offset_y = 0.0 if self._base_ylim is None else new_y0 - self._base_ylim[0]
                self.ax.set_xlim(new_x0, new_x1)
                self.ax.set_ylim(new_y0, new_y1)
                self.canvas.draw_idle()
                event.accept()
                return True
        if watched is self.canvas and event.type() == QEvent.MouseMove and self._tool_mode == "measure" and self._measure_start is not None:
            point = self._image_point_from_event(event)
            if point is not None:
                self._measure_current = point
                self._redraw_from_cache()
            event.accept()
            return True
        if watched is self.canvas and event.type() == QEvent.MouseButtonRelease:
            if self._tool_mode == "measure" and event.button() == Qt.LeftButton and self._measure_start is not None:
                end_point = self._image_point_from_event(event)
                if end_point is not None:
                    self._annotations.append((self._measure_start, end_point))
                self._measure_start = None
                self._measure_current = None
                self._redraw_from_cache()
                event.accept()
                return True
            if self._pan_active and event.button() == Qt.LeftButton:
                self._pan_active = False
                self._pan_start = None
                self.canvas.unsetCursor()
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def _event_to_data(self, event):
        # Qt'nin y ekseni yukarıdan aşağı, matplotlib'in piksel uzayı ise
        # aşağıdan yukarı artıyor. Bu farkı düzeltmezsek tıklanan nokta
        # dikeyde ters bir yere denk geliyor (180 derece/90 derece ters
        # görünmenin asıl sebebi budur).
        dpr = self.canvas.devicePixelRatioF() if hasattr(self.canvas, "devicePixelRatioF") else 1.0
        x_px = event.pos().x() * dpr
        y_px = (self.canvas.height() - event.pos().y()) * dpr
        try:
            mapped = self.ax.transData.inverted().transform((x_px, y_px))
        except Exception:
            return None
        return float(mapped[0]), float(mapped[1])

    def _image_point_from_event(self, event):
        base_point = self._display_to_base_point(self._event_to_data(event))
        if base_point is None or self._base_shape is None:
            return None
        x, y = base_point
        height, width = self._base_shape
        if 0.0 <= x < float(width) and 0.0 <= y < float(height):
            return x, y
        return None

    def _display_to_base_point(self, point):
        if point is None or self._base_shape is None:
            return point
        x, y = point
        h, w = self._base_shape
        k = (self._render_rotation // 90) % 4
        if k == 0:
            return float(x), float(y)
        if k == 1:
            return float(w - 1 - y), float(x)
        if k == 2:
            return float(w - 1 - x), float(h - 1 - y)
        return float(y), float(h - 1 - x)

    def _base_to_display_point(self, point):
        if point is None or self._base_shape is None:
            return point
        x, y = point
        h, w = self._base_shape
        k = (self._render_rotation // 90) % 4
        if k == 0:
            return float(x), float(y)
        if k == 1:
            return float(y), float(w - 1 - x)
        if k == 2:
            return float(w - 1 - x), float(h - 1 - y)
        return float(h - 1 - y), float(x)

    def _on_tone_changed(self):
        self._contrast = self.contrast_slider.value() / 100.0
        self._brightness = self.brightness_slider.value() / 100.0
        self.state_changed.emit()

    def _apply_zoom(self, factor):
        self._zoom = max(0.2, min(self._zoom * factor, 12.0))
        if self._base_xlim is not None and self._base_ylim is not None:
            self._apply_view_limits()

    def _apply_view_limits(self):
        if self._base_xlim is None or self._base_ylim is None:
            return
        x0, x1 = self._base_xlim
        y0, y1 = self._base_ylim
        cx = (x0 + x1) / 2
        cy = (y0 + y1) / 2
        effective_zoom = max(0.2, self._zoom * self._render_zoom)
        half_w = (x1 - x0) / 2 / effective_zoom
        half_h = (y1 - y0) / 2 / effective_zoom
        self.ax.set_xlim(cx - half_w + self._pan_offset_x, cx + half_w + self._pan_offset_x)
        self.ax.set_ylim(cy + half_h + self._pan_offset_y, cy - half_h + self._pan_offset_y)
        self.canvas.draw_idle()

    def fit_to_window(self):
        self._zoom = 1.0
        self._pan_offset_x = 0.0
        self._pan_offset_y = 0.0
        self._pan_start = None
        self._pan_active = False
        self.canvas.unsetCursor()
        if self._base_xlim is not None and self._base_ylim is not None:
            self.ax.set_xlim(*self._base_xlim)
            self.ax.set_ylim(*self._base_ylim)
            self.canvas.draw_idle()

    def _redraw_from_cache(self):
        if self._last_render_args is not None:
            self.render(*self._last_render_args)

    def reset_view(self):
        self._zoom = 1.0
        self._contrast = 1.0
        self._brightness = 0.0
        self.contrast_slider.setValue(100)
        self.brightness_slider.setValue(0)
        self.fit_to_window()

    def render(self, img_slice, prob_slice, title: str, rotation: int, zoom: float):
        self._last_render_args = (img_slice, prob_slice, title, rotation, zoom)
        self._base_shape = img_slice.shape
        self._render_rotation = rotation % 360
        k = rotation // 90
        img_rot = np.rot90(img_slice, k=k)
        prob_rot = np.rot90(prob_slice, k=k)

        self.ax.clear()
        disp = img_rot.astype(np.float32)
        if disp.size:
            disp = disp - np.min(disp)
            max_val = float(np.max(disp)) or 1.0
            disp = disp / max_val
        disp = np.clip((disp - 0.5) * self._contrast + 0.5 + self._brightness, 0.0, 1.0)
        self.ax.imshow(disp, cmap="gray", aspect="equal")
        self.ax.imshow(prob_rot, cmap="jet", alpha=0.4 * (prob_rot > 0.1), aspect="equal")
        self.ax.set_title(title, color="#8fb8ff", fontsize=10)
        self.ax.axis("off")

        h_img, w_img = img_rot.shape
        cx, cy = w_img / 2, h_img / 2
        half_w, half_h = (w_img / 2) / zoom, (h_img / 2) / zoom
        self._base_xlim = (cx - half_w, cx + half_w)
        self._base_ylim = (cy + half_h, cy - half_h)
        self._render_zoom = zoom
        self._apply_view_limits()
        self._draw_overlays()
        self.canvas.draw_idle()

    def _draw_overlays(self):
        for start_point, end_point in self._annotations:
            display_start = self._base_to_display_point(start_point)
            display_end = self._base_to_display_point(end_point)
            self.ax.plot([display_start[0], display_end[0]], [display_start[1], display_end[1]], color="#ffd166", linewidth=2.0)
            distance_mm = self._measurement_length_mm(start_point, end_point)
            text_x = (display_start[0] + display_end[0]) / 2
            text_y = (display_start[1] + display_end[1]) / 2
            self.ax.text(text_x, text_y, f"{distance_mm:.1f} mm", color="#ffd166", fontsize=9,
                         bbox=dict(facecolor="#12161c", alpha=0.8, edgecolor="#ffd166", boxstyle="round,pad=0.2"))

        for index, point in enumerate(self._markers, start=1):
            display_point = self._base_to_display_point(point)
            self.ax.scatter([display_point[0]], [display_point[1]], color="#ff5c7a", s=42)
            self.ax.text(display_point[0] + 2, display_point[1] + 2, str(index), color="#ff5c7a", fontsize=9,
                         bbox=dict(facecolor="#12161c", alpha=0.75, edgecolor="#ff5c7a", boxstyle="round,pad=0.2"))

        if self._measure_start is not None and self._measure_current is not None:
            display_start = self._base_to_display_point(self._measure_start)
            display_current = self._base_to_display_point(self._measure_current)
            self.ax.plot([display_start[0], display_current[0]],
                         [display_start[1], display_current[1]],
                         color="#ffd166", linestyle="--", linewidth=1.8)

    def _measurement_length_mm(self, start_point, end_point):
        dx = (end_point[0] - start_point[0]) * self._spacing_xy[0]
        dy = (end_point[1] - start_point[1]) * self._spacing_xy[1]
        return float((dx * dx + dy * dy) ** 0.5)

class LungViewerApp(QMainWindow):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None

        self.tumor_color = (1.0, 0.0, 0.0)
        self.actors = {}
        self.structure_actors = {}
        self.slice_tool_mode = "browse"

        # 2B kesit döndürme/zoom durumları
        self.slice_rotation = {"axial": 0, "coronal": 0, "sagittal": 0}
        self.slice_zoom = {"axial": 1.0, "coronal": 1.0, "sagittal": 1.0}

        self.setWindowTitle("Akciğer BT — Otonom Tümör Tespiti ve 3B Görselleştirme")
        self.resize(1600, 950)

        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        self.app_stack = QStackedWidget()
        root_layout.addWidget(self.app_stack)

        main_page = QWidget()
        main_layout = QVBoxLayout(main_page)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(10)

        ribbon = QFrame()
        ribbon.setObjectName("topRibbon")
        ribbon_layout = QHBoxLayout(ribbon)
        ribbon_layout.setContentsMargins(12, 10, 12, 10)
        ribbon_layout.setSpacing(10)

        title_block = QVBoxLayout()
        title_label = QLabel("BT / MR Görüntüleyici")
        title_label.setObjectName("appTitle")
        subtitle_label = QLabel("Pan, zoom, fit-to-window, wheel slice browsing ve modern çoklu panel görünüm")
        subtitle_label.setObjectName("appSubtitle")
        title_block.addWidget(title_label)
        title_block.addWidget(subtitle_label)
        ribbon_layout.addLayout(title_block, stretch=1)

        self.global_fit_btn = QPushButton("Tümünü Sığdır")
        self.global_fit_btn.clicked.connect(self._fit_all_slices)
        ribbon_layout.addWidget(self.global_fit_btn)

        self.reset_layout_btn = QPushButton("Varsayılan Görünüm")
        self.reset_layout_btn.clicked.connect(self._reset_modern_view)
        ribbon_layout.addWidget(self.reset_layout_btn)

        self.expand_slices_btn = QPushButton("Kesitleri Büyüt")
        self.expand_slices_btn.clicked.connect(self._show_slice_screen)
        ribbon_layout.addWidget(self.expand_slices_btn)

        self.help_screen_btn = QPushButton("Yardım")
        self.help_screen_btn.clicked.connect(self._show_help_screen)
        ribbon_layout.addWidget(self.help_screen_btn)

        main_layout.addWidget(ribbon)

        self.tools_tabs = QTabWidget()
        self.tools_tabs.setObjectName("toolsTabs")
        self._build_tool_tabs()
        main_layout.addWidget(self.tools_tabs)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(10)

        # ================= SOL KONTROL PANELİ =================
        control_panel = QWidget()
        control_panel.setFixedWidth(300)
        control_layout = QVBoxLayout(control_panel)

        file_group = QGroupBox("BT Görüntüsü")
        file_layout = QVBoxLayout(file_group)
        self.load_btn = QPushButton("📁 BT Dosyası Seç (.nii.gz)")
        self.load_btn.clicked.connect(self.on_load_ct)
        self.status_label = QLabel("Henüz bir görüntü yüklenmedi.")
        self.status_label.setWordWrap(True)
        file_layout.addWidget(self.load_btn)
        file_layout.addWidget(self.status_label)

        self.load_slices_btn = QPushButton("🩻 2B Kesit Analizi")
        self.load_slices_btn.clicked.connect(self.on_load_slices)
        file_layout.addWidget(self.load_slices_btn)

        self.load_raw_btn = QPushButton("🖼️ Ham Görüntüyü Görüntüle (analiz yapmadan)")
        self.load_raw_btn.clicked.connect(self.on_load_raw_volume)
        file_layout.addWidget(self.load_raw_btn)

        control_layout.addWidget(file_group)

        lung_group = QGroupBox("Akciğer")
        lung_layout = QVBoxLayout(lung_group)
        lung_layout.addWidget(QLabel("Saydamlık"))
        self.lung_opacity_slider = self._make_slider(0, 100, 25, self.on_lung_opacity_changed)
        lung_layout.addWidget(self.lung_opacity_slider)
        control_layout.addWidget(lung_group)

        vessel_group = QGroupBox("Damarlar (yakında)")
        vessel_layout = QVBoxLayout(vessel_group)
        vessel_layout.addWidget(QLabel("Saydamlık"))
        self.vessel_opacity_slider = self._make_slider(0, 100, 70, lambda v: None)
        self.vessel_opacity_slider.setEnabled(False)
        vessel_layout.addWidget(self.vessel_opacity_slider)
        vessel_layout.addWidget(QLabel("Damar segmentasyon modeli henüz eklenmedi."))
        control_layout.addWidget(vessel_group)

        tumor_group = QGroupBox("Tümör")
        tumor_layout = QVBoxLayout(tumor_group)
        tumor_layout.addWidget(QLabel("Saydamlık"))
        self.tumor_opacity_slider = self._make_slider(0, 100, 100, self.on_tumor_opacity_changed)
        tumor_layout.addWidget(self.tumor_opacity_slider)
        self.tumor_color_btn = QPushButton("🎨 Tümör Rengini Seç")
        self.tumor_color_btn.clicked.connect(self.on_pick_tumor_color)
        tumor_layout.addWidget(self.tumor_color_btn)
        control_layout.addWidget(tumor_group)

        adv_group = QGroupBox("Gelişmiş Sahne (TotalSegmentator)")
        adv_layout = QVBoxLayout(adv_group)
        self.load_advanced_btn = QPushButton("🫁 Detaylı Sahne Oluştur")
        self.load_advanced_btn.clicked.connect(self.on_load_advanced_scene)
        adv_layout.addWidget(self.load_advanced_btn)
        control_layout.addWidget(adv_group)

        self.structure_controls_area = QScrollArea()
        self.structure_controls_area.setWidgetResizable(True)
        self.structure_controls_widget = QWidget()
        self.structure_controls_layout = QVBoxLayout(self.structure_controls_widget)
        self.structure_controls_area.setWidget(self.structure_controls_widget)
        control_layout.addWidget(self.structure_controls_area)

        control_layout.addStretch()
        content_layout.addWidget(control_panel)

        # ================= SAĞ TARAF: SEKMELER =================
        self.tabs = QTabWidget()

        # --- TEK EKRAN: 3B sahne + 2B kesitler, yan yana, sürüklenebilir ---
        self.dashboard_tab = QWidget()
        dashboard_layout = QVBoxLayout(self.dashboard_tab)

        self.main_splitter = QSplitter(Qt.Horizontal)

        # --- Sol panel içinde: 3B sahne ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.addWidget(QLabel("3B Görünüm"))
        self.plotter = QtInteractor(left_panel)
        self.plotter.set_background("black")
        self.plotter.enable_anti_aliasing("msaa")
        left_layout.addWidget(self.plotter.interactor)

        view_btn_layout = QHBoxLayout()
        for label, cam_args in [
            ("Ön", (0, 0)), ("Üst", (0, 90)), ("Sol", (90, 0)), ("Sağ", (-90, 0)), ("3B", (45, 30))
        ]:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _, a=cam_args: self._set_camera_view(*a))
            view_btn_layout.addWidget(btn)
        reset_btn = QPushButton("↺ Sıfırla")
        reset_btn.clicked.connect(lambda: self.plotter.reset_camera())
        view_btn_layout.addWidget(reset_btn)
        left_layout.addLayout(view_btn_layout)

        self.main_splitter.addWidget(left_panel)

        # --- Sağ panel içinde: 2B kesitler ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.setSpacing(4)

        self.slice_splitter = QSplitter(Qt.Vertical)
        self.slice_splitter.setChildrenCollapsible(False)

        self.slice_panels = {
            "axial": SlicePanel("axial", "Axial"),
            "coronal": SlicePanel("coronal", "Coronal"),
            "sagittal": SlicePanel("sagittal", "Sagittal"),
        }

        for view_name, panel in self.slice_panels.items():
            panel.slider.valueChanged.connect(self._update_slice_views)
            panel.state_changed.connect(self._update_slice_views)
            panel.rot_btn.clicked.connect(lambda _, v=view_name: self._rotate_slice(v))
            panel.zoom_in_btn.clicked.connect(lambda _, v=view_name: self._zoom_slice(v, 1.2))
            panel.zoom_out_btn.clicked.connect(lambda _, v=view_name: self._zoom_slice(v, 1 / 1.2))
            panel.expand_btn.clicked.connect(lambda _, v=view_name: self._toggle_expand_panel(v))
            self.slice_splitter.addWidget(panel)

        self.slice_splitter.setStretchFactor(0, 1)
        self.slice_splitter.setStretchFactor(1, 1)
        self.slice_splitter.setStretchFactor(2, 1)

        right_layout.addWidget(self.slice_splitter, stretch=1)

        self.main_splitter.addWidget(right_panel)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 2)
        self.main_splitter.setSizes([500, 1100])

        self.main_slice_host = QWidget()
        self.main_slice_host_layout = QVBoxLayout(self.main_slice_host)
        self.main_slice_host_layout.setContentsMargins(0, 0, 0, 0)
        self.main_slice_host_layout.addWidget(self.main_splitter)

        dashboard_layout.addWidget(self.main_slice_host)
        self.tabs.addTab(self.dashboard_tab, "Görüntüleme Paneli")

        # --- VR sekmesi ---
        self.vr_tab = QWidget()
        vr_layout = QVBoxLayout(self.vr_tab)
        vr_layout.addWidget(QLabel(
            "VR modu henüz entegre edilmedi.\n\n"
            "Bu sekme, ileride bir VR başlığı ile bağlantı kurulduğunda kullanılacak."
        ))
        self.tabs.addTab(self.vr_tab, "VR (Yakında)")

        content_layout.addWidget(self.tabs)
        main_layout.addLayout(content_layout)

        self.slice_page = self._build_slice_page()
        self.help_page = self._build_help_page()
        self.single_panel_page = self._build_single_panel_page()
        self.app_stack.addWidget(main_page)
        self.app_stack.addWidget(self.slice_page)
        self.app_stack.addWidget(self.help_page)
        self.app_stack.addWidget(self.single_panel_page)
        self.app_stack.setCurrentWidget(main_page)

        self._expanded_panel = None
        self._expanded_index = None
        self._expand_return_page = None

    def _build_tool_tabs(self):
        view_tab = QWidget()
        view_layout = QHBoxLayout(view_tab)
        view_layout.setContentsMargins(10, 10, 10, 10)

        fit_btn = QPushButton("Tüm Panelleri Sığdır")
        fit_btn.clicked.connect(self._fit_all_slices)
        view_layout.addWidget(fit_btn)

        reset_btn = QPushButton("Varsayılan Görünüm")
        reset_btn.clicked.connect(self._reset_modern_view)
        view_layout.addWidget(reset_btn)

        overlay_reset_btn = QPushButton("İşaretleri Temizle")
        overlay_reset_btn.clicked.connect(self._clear_all_overlays)
        view_layout.addWidget(overlay_reset_btn)

        view_layout.addStretch()

        measure_tab = QWidget()
        measure_layout = QHBoxLayout(measure_tab)
        measure_layout.setContentsMargins(10, 10, 10, 10)

        browse_btn = QPushButton("Gezinme")
        browse_btn.clicked.connect(lambda: self._set_slice_tool_mode("browse"))
        measure_layout.addWidget(browse_btn)

        measure_btn = QPushButton("Cetvel")
        measure_btn.clicked.connect(lambda: self._set_slice_tool_mode("measure"))
        measure_layout.addWidget(measure_btn)

        mark_btn = QPushButton("İşaretleme")
        mark_btn.clicked.connect(lambda: self._set_slice_tool_mode("marker"))
        measure_layout.addWidget(mark_btn)

        clear_btn = QPushButton("Cetvel / İşaretleri Sil")
        clear_btn.clicked.connect(self._clear_all_overlays)
        measure_layout.addWidget(clear_btn)

        measure_layout.addStretch()

        image_tab = QWidget()
        image_layout = QHBoxLayout(image_tab)
        image_layout.setContentsMargins(10, 10, 10, 10)
        image_layout.addWidget(QLabel("Kontrast ve parlaklık ayarları her panelin altında ayrı durur. Değiştirdiğinde anında yeniden çizilir."))
        image_layout.addStretch()

        self.tools_tabs.addTab(view_tab, "Görünüm")
        self.tools_tabs.addTab(measure_tab, "Ölçüm / İşaret")
        self.tools_tabs.addTab(image_tab, "Görüntü Ayarları")

    def _build_help_page(self):
        help_page = QWidget()
        help_layout = QVBoxLayout(help_page)
        help_layout.setContentsMargins(10, 10, 10, 10)
        help_layout.setSpacing(10)

        top_bar = QFrame()
        top_bar.setObjectName("helpHeader")
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(14, 14, 14, 14)
        top_bar_layout.setSpacing(12)

        back_btn = QPushButton("← Geri")
        back_btn.clicked.connect(self._show_main_screen)
        top_bar_layout.addWidget(back_btn)

        header_icon = QLabel("❔")
        header_icon.setObjectName("helpHeaderIcon")
        top_bar_layout.addWidget(header_icon)

        header_text_block = QVBoxLayout()
        header_title = QLabel("Yardım Merkezi")
        header_title.setObjectName("helpHeaderTitle")
        header_subtitle = QLabel("Tuşlar, ölçüm araçları ve iletişim bilgileri tek sayfada")
        header_subtitle.setObjectName("helpHeaderSubtitle")
        header_text_block.addWidget(header_title)
        header_text_block.addWidget(header_subtitle)
        top_bar_layout.addLayout(header_text_block, stretch=1)

        help_layout.addWidget(top_bar)

        help_scroll = QScrollArea()
        help_scroll.setWidgetResizable(True)
        help_scroll_body = QWidget()
        help_scroll_layout = QVBoxLayout(help_scroll_body)
        help_scroll_layout.setSpacing(10)

        guide_box = QGroupBox("Kılavuz")
        guide_layout = QVBoxLayout(guide_box)
        guide_text = QLabel(
            "• BT / MR dosyasını sol panelden açın.\n"
            "• 2B kesitler üzerinde mouse wheel ile dilim değiştirin.\n"
            "• Ctrl + mouse wheel ile yakınlaştırın / uzaklaştırın.\n"
            "• Sol tık sürükleme ile görüntüyü kaydırın.\n"
            "• Cetvel modunda iki nokta seçerek mm cinsinden ölçüm alın.\n"
            "• İşaretleme modunda tıklayarak anotasyon noktaları ekleyin.\n"
            "• Görünüm araçlarıyla panelleri sığdırın veya sıfırlayın.\n"
            "• Her panelin altındaki kontrast ve parlaklık sürgüleri anlık olarak uygulanır."
        )
        guide_text.setWordWrap(True)
        guide_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        guide_layout.addWidget(guide_text)
        help_scroll_layout.addWidget(guide_box)

        tools_box = QGroupBox("Araçlar")
        tools_layout = QVBoxLayout(tools_box)
        tools_text = QLabel(
            "Cetvel: iki nokta seçerek mm cinsinden uzunluk ölçün.\n"
            "İşaretleme: tıklanan noktalara numara vererek anotasyon yapın.\n"
            "Görünüm: tüm panelleri sığdırın veya varsayılan düzene dönün.\n"
            "Temizle: cetvel ve işaretleri tek tuşla silin."
        )
        tools_text.setWordWrap(True)
        tools_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        tools_layout.addWidget(tools_text)
        help_scroll_layout.addWidget(tools_box)

        contact_box = QGroupBox("Bizimle İletişime Geçin")
        contact_layout = QVBoxLayout(contact_box)
        contact_text = QLabel(
            "E-posta: iclalblbl55@gmail.com\n"
            "Sorun bildirimi: GitHub Issues / kurum içi takip sistemi\n"
            "Dokümantasyon: yardım sayfası ve kullanım kılavuzu\n"
            "Destek: yeni özellik talepleri için ekip ile iletişime geçin."
        )
        contact_text.setWordWrap(True)
        contact_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        contact_layout.addWidget(contact_text)
        help_scroll_layout.addWidget(contact_box)

        help_scroll_layout.addStretch()
        help_scroll.setWidget(help_scroll_body)
        help_layout.addWidget(help_scroll, stretch=1)
        return help_page

    def _build_single_panel_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        header = QFrame()
        header.setObjectName("helpHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(14, 14, 14, 14)
        header_layout.setSpacing(12)

        back_btn = QPushButton("← Geri")
        back_btn.clicked.connect(self._restore_expanded_panel)
        header_layout.addWidget(back_btn)

        self.single_panel_title = QLabel("")
        self.single_panel_title.setObjectName("helpHeaderTitle")
        header_layout.addWidget(self.single_panel_title)
        header_layout.addStretch()

        layout.addWidget(header)

        self.single_panel_host = QWidget()
        self.single_panel_host_layout = QVBoxLayout(self.single_panel_host)
        self.single_panel_host_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.single_panel_host, stretch=1)
        return page

    def _build_slice_page(self):
        slice_page = QWidget()
        slice_layout = QVBoxLayout(slice_page)
        slice_layout.setContentsMargins(10, 10, 10, 10)
        slice_layout.setSpacing(10)

        header = QFrame()
        header.setObjectName("helpHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(14, 14, 14, 14)
        header_layout.setSpacing(12)

        back_btn = QPushButton("← Geri")
        back_btn.clicked.connect(self._show_main_screen)
        header_layout.addWidget(back_btn)

        title = QLabel("Büyütülmüş Kesit Ekranı")
        title.setObjectName("helpHeaderTitle")
        header_layout.addWidget(title)
        header_layout.addStretch()

        slice_layout.addWidget(header)

        tool_bar = QFrame()
        tool_layout = QHBoxLayout(tool_bar)
        tool_layout.setContentsMargins(10, 10, 10, 10)

        browse_btn = QPushButton("Gezinme")
        browse_btn.clicked.connect(lambda: self._set_slice_tool_mode("browse"))
        tool_layout.addWidget(browse_btn)

        measure_btn = QPushButton("Cetvel")
        measure_btn.clicked.connect(lambda: self._set_slice_tool_mode("measure"))
        tool_layout.addWidget(measure_btn)

        mark_btn = QPushButton("İşaretleme")
        mark_btn.clicked.connect(lambda: self._set_slice_tool_mode("marker"))
        tool_layout.addWidget(mark_btn)

        fit_btn = QPushButton("Sığdır")
        fit_btn.clicked.connect(self._fit_all_slices)
        tool_layout.addWidget(fit_btn)

        reset_btn = QPushButton("Sıfırla")
        reset_btn.clicked.connect(self._reset_modern_view)
        tool_layout.addWidget(reset_btn)

        clear_btn = QPushButton("Temizle")
        clear_btn.clicked.connect(self._clear_all_overlays)
        tool_layout.addWidget(clear_btn)

        tool_layout.addStretch()
        slice_layout.addWidget(tool_bar)

        self.slice_full_host = QWidget()
        self.slice_full_host_layout = QVBoxLayout(self.slice_full_host)
        self.slice_full_host_layout.setContentsMargins(0, 0, 0, 0)
        slice_layout.addWidget(self.slice_full_host, stretch=1)
        return slice_page

    def _show_help_screen(self):
        self.app_stack.setCurrentWidget(self.help_page)

    def _show_main_screen(self):
        if self.main_splitter.parentWidget() is self.slice_full_host:
            self.slice_full_host_layout.removeWidget(self.main_splitter)
            self.main_slice_host_layout.addWidget(self.main_splitter)
        self.app_stack.setCurrentIndex(0)

    def _show_slice_screen(self):
        if self.main_splitter.parentWidget() is self.main_slice_host:
            self.main_slice_host_layout.removeWidget(self.main_splitter)
            self.slice_full_host_layout.addWidget(self.main_splitter)
        self.app_stack.setCurrentWidget(self.slice_page)

    def _fit_all_slices(self):
        for panel in getattr(self, "slice_panels", {}).values():
            panel.fit_to_window()

    def _reset_modern_view(self):
        self.setStyleSheet(DARK_STYLESHEET)
        self.main_splitter.setSizes([500, 1100])
        self._fit_all_slices()

    def _set_slice_tool_mode(self, mode):
        self.slice_tool_mode = mode
        for panel in getattr(self, "slice_panels", {}).values():
            panel.set_tool_mode(mode)

    def _clear_all_overlays(self):
        for panel in getattr(self, "slice_panels", {}).values():
            panel.clear_overlays()
        self._update_slice_views()

    def _make_slider(self, minimum, maximum, default, callback):
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(minimum)
        slider.setMaximum(maximum)
        slider.setValue(default)
        slider.valueChanged.connect(callback)
        return slider

    def _start_busy(self, text: str):
        self.progress = BusyDialog(self, text)
        self.progress.show()
        QApplication.processEvents()

    def _stop_busy(self):
        if hasattr(self, "progress") and self.progress is not None:
            self.progress.close()
            self.progress = None

    def on_load_ct(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "BT Görüntüsü Seç", "", "NIfTI Dosyaları (*.nii.gz *.nii)"
        )
        if not filepath:
            return

        self._start_busy(f"Tahmin yapılıyor: {os.path.basename(filepath)} ...")

        self.worker = Worker(self._compute_inference, filepath)
        self.worker.finished.connect(self._on_inference_done)
        self.worker.error.connect(self._on_inference_error)
        self.worker.start()

    def _compute_inference(self, filepath: str):
        """Ağır kısım -- arka planda thread'de çalışır. Qt/plotter'a DOKUNMAZ."""
        tumor_mask, spacing, image_np, self.model = predict_from_filepath(
            self.cfg, filepath, self.device, self.model
        )
        lung_mask = get_lung_context_mask(
            image_np, self.cfg["preprocessing"]["hu_window_min"], self.cfg["preprocessing"]["hu_window_max"]
        )
        tumor_mask = postprocess_tumor_mask(tumor_mask, lung_mask)

        lung_mesh = label_to_mesh(lung_mask.astype('uint8'), 1, spacing)
        tumor_mesh = label_to_mesh(tumor_mask, 1, spacing)

        return {
            "filepath": filepath,
            "tumor_voxels": int((tumor_mask == 1).sum()),
            "lung_mesh": lung_mesh,
            "tumor_mesh": tumor_mesh,
        }

    def _on_inference_done(self, result: dict):
        """Hafif kısım -- ana thread'de çalışır, plotter'a burada dokunuyoruz."""
        self._stop_busy()

        self.status_label.setText(
            f"Yüklendi: {os.path.basename(result['filepath'])}\n"
            f"Tahmini tümör voxel sayısı: {result['tumor_voxels']}"
        )

        self.plotter.clear()
        self.actors = {}

        if result["lung_mesh"] is not None:
            self.actors["lung"] = self.plotter.add_mesh(
                result["lung_mesh"], color=(0.8, 0.8, 0.8), opacity=self.lung_opacity_slider.value() / 100
            )

        if result["tumor_mesh"] is not None:
            self.actors["tumor"] = self.plotter.add_mesh(
                result["tumor_mesh"], color=self.tumor_color, opacity=self.tumor_opacity_slider.value() / 100
            )
        else:
            QMessageBox.information(self, "Bilgi", "Bu görüntüde tümör tahmin edilmedi.")

        self.plotter.reset_camera()

    def _on_inference_error(self, message: str):
        self._stop_busy()
        QMessageBox.critical(self, "Hata", f"Tahmin sırasında hata oluştu:\n{message}")
        self.status_label.setText("Hata oluştu, tekrar deneyin.")

    def on_lung_opacity_changed(self, value):
        if "lung" in self.actors:
            self.actors["lung"].GetProperty().SetOpacity(value / 100)
            self.plotter.render()

    def on_tumor_opacity_changed(self, value):
        if "tumor" in self.actors:
            self.actors["tumor"].GetProperty().SetOpacity(value / 100)
            self.plotter.render()

    def on_pick_tumor_color(self):
        color = QColorDialog.getColor()
        if color.isValid():
            self.tumor_color = (color.redF(), color.greenF(), color.blueF())
            if "tumor" in self.actors:
                self.actors["tumor"].GetProperty().SetColor(*self.tumor_color)
            if "tumor" in self.structure_actors:
                self.structure_actors["tumor"].GetProperty().SetColor(*self.tumor_color)
            self.plotter.render()

    def on_load_advanced_scene(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "BT Görüntüsü Seç", "", "NIfTI Dosyaları (*.nii.gz *.nii)"
        )
        if not filepath:
            return

        self._start_busy("TotalSegmentator çalışıyor, bu birkaç dakika sürebilir...")

        self.worker = Worker(self._compute_advanced_scene, filepath)
        self.worker.finished.connect(self._on_advanced_scene_done)
        self.worker.error.connect(self._on_advanced_scene_error)
        self.worker.start()

    def _compute_advanced_scene(self, filepath: str):
        import subprocess
        totalseg_dir = "outputs/totalseg_temp"
        subprocess.run(
            ["TotalSegmentator", "-i", filepath, "-o", totalseg_dir, "-ta", "total"],
            check=True
        )
        subprocess.run(
            ["TotalSegmentator", "-i", filepath, "-o", totalseg_dir, "-ta", "lung_vessels"],
            check=True
        )
        structures_cfg, self.model = build_combined_scene(
            self.cfg, filepath, totalseg_dir, "outputs/meshes_combined", self.device, self.model
        )
        return {"structures_cfg": structures_cfg, "mesh_dir": "outputs/meshes_combined"}

    def _on_advanced_scene_done(self, result: dict):
        self._stop_busy()
        self._render_combined_scene(result["structures_cfg"], result["mesh_dir"])
        self.status_label.setText("Detaylı sahne yüklendi.")

    def _on_advanced_scene_error(self, message: str):
        self._stop_busy()
        QMessageBox.critical(self, "Hata", f"Detaylı sahne oluşturulurken hata:\n{message}")

    def _render_combined_scene(self, structures_cfg, mesh_dir):
        self.plotter.clear()
        self.actors = {}
        self.structure_actors = {}

        while self.structure_controls_layout.count():
            item = self.structure_controls_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for name, props in structures_cfg.items():
            mesh_path = os.path.join(mesh_dir, f"{name}.stl")
            if not os.path.exists(mesh_path):
                continue
            mesh = pv.read(mesh_path)
            actor = self.plotter.add_mesh(mesh, color=props["color"], opacity=props["opacity"])
            self.structure_actors[name] = actor

            row = QFrame()
            row_layout = QVBoxLayout(row)
            row_layout.setContentsMargins(2, 2, 2, 2)

            checkbox = QCheckBox(name)
            checkbox.setChecked(True)
            checkbox.stateChanged.connect(lambda state, n=name: self._toggle_structure(n, state))
            row_layout.addWidget(checkbox)

            slider = self._make_slider(0, 100, int(props["opacity"] * 100),
                                        lambda v, n=name: self._set_structure_opacity(n, v))
            row_layout.addWidget(slider)

            color_btn = QPushButton("🎨 Renk")
            color_btn.clicked.connect(lambda _, n=name: self._pick_structure_color(n))
            row_layout.addWidget(color_btn)

            self.structure_controls_layout.addWidget(row)

        self.plotter.reset_camera()

    def _toggle_structure(self, name, state):
        if name in self.structure_actors:
            self.structure_actors[name].SetVisibility(bool(state))
            self.plotter.render()

    def _set_structure_opacity(self, name, value):
        if name in self.structure_actors:
            self.structure_actors[name].GetProperty().SetOpacity(value / 100)
            self.plotter.render()

    def _pick_structure_color(self, name):
        color = QColorDialog.getColor()
        if color.isValid() and name in self.structure_actors:
            self.structure_actors[name].GetProperty().SetColor(color.redF(), color.greenF(), color.blueF())
            self.plotter.render()

    def _set_camera_view(self, azimuth, elevation):
        if azimuth == 45:
            self.plotter.view_isometric()
        else:
            self.plotter.camera_position = "xy"
            self.plotter.camera.azimuth = azimuth
            self.plotter.camera.elevation = elevation
        self.plotter.render()

    def on_load_raw_volume(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Ham BT/MR Görüntüsü Seç", "", "NIfTI Dosyaları (*.nii.gz *.nii)"
        )
        if not filepath:
            return
        import nibabel as nib
        img = nib.load(filepath)
        data = img.get_fdata()
        spacing = img.header.get_zooms()[:3]

        self.plotter.clear()
        self.actors = {}
        self.structure_actors = {}

        grid = pv.ImageData(dimensions=data.shape, spacing=spacing)
        grid.point_data["values"] = data.flatten(order="F")
        self.plotter.add_volume(grid, cmap="gray", opacity="sigmoid")
        self.plotter.reset_camera()
        self.status_label.setText(f"Ham görüntü yüklendi: {os.path.basename(filepath)}")

    def on_load_slices(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "BT Görüntüsü Seç", "", "NIfTI Dosyaları (*.nii.gz *.nii)"
        )
        if not filepath:
            return

        self._start_busy("2B kesit analizi yapılıyor...")

        self.worker = Worker(predict_with_probability, self.cfg, filepath, self.device, self.model)
        self.worker.finished.connect(lambda r: self._on_slices_done(r, filepath))
        self.worker.error.connect(self._on_slices_error)
        self.worker.start()

    def _on_slices_done(self, result, filepath):
        self._stop_busy()
        self.slice_image, self.slice_prob, self.slice_spacing, self.model = result
        if hasattr(self, "slice_panels"):
            self.slice_panels["axial"].set_plane_spacing((self.slice_spacing[0], self.slice_spacing[1]))
            self.slice_panels["coronal"].set_plane_spacing((self.slice_spacing[0], self.slice_spacing[2]))
            self.slice_panels["sagittal"].set_plane_spacing((self.slice_spacing[1], self.slice_spacing[2]))
            self._set_slice_tool_mode(self.slice_tool_mode)
        self._update_slice_views()
        self.status_label.setText(f"2B kesitler hazır: {os.path.basename(filepath)}")

    def _on_slices_error(self, message: str):
        self._stop_busy()
        QMessageBox.critical(self, "Hata", f"Kesit analizi sırasında hata:\n{message}")

    def _update_slice_views(self):
        if not hasattr(self, "slice_image"):
            return

        d, h, w = self.slice_image.shape
        axial_idx = int(self.slice_panels["axial"].slider.value() / 100 * (d - 1))
        coronal_idx = int(self.slice_panels["coronal"].slider.value() / 100 * (h - 1))
        sagittal_idx = int(self.slice_panels["sagittal"].slider.value() / 100 * (w - 1))

        self.slice_panels["axial"].render(
            self.slice_image[axial_idx, :, :],
            self.slice_prob[axial_idx, :, :],
            "Axial",
            self.slice_rotation["axial"],
            self.slice_zoom["axial"],
        )
        self.slice_panels["coronal"].render(
            self.slice_image[:, coronal_idx, :],
            self.slice_prob[:, coronal_idx, :],
            "Coronal",
            self.slice_rotation["coronal"],
            self.slice_zoom["coronal"],
        )
        self.slice_panels["sagittal"].render(
            self.slice_image[:, :, sagittal_idx],
            self.slice_prob[:, :, sagittal_idx],
            "Sagittal",
            self.slice_rotation["sagittal"],
            self.slice_zoom["sagittal"],
        )
        
    def _rotate_slice(self, view_name):
        self.slice_rotation[view_name] = (self.slice_rotation[view_name] + 90) % 360
        self._update_slice_views()

    def _toggle_expand_panel(self, view_name):
        if self._expanded_panel is not None:
            return  # zaten büyütülmüş bir panel varsa önce onu geri al

        panel = self.slice_panels[view_name]
        index = self.slice_splitter.indexOf(panel)
        if index == -1:
            return

        self._expanded_panel = view_name
        self._expanded_index = index
        self._expand_return_page = self.app_stack.currentWidget()

        panel.expand_btn.setVisible(False)  # başlıktaki "Geri" butonu zaten var
        panel.setParent(None)               # splitter'dan koparıyoruz, İÇİNDEKİ VERİ SİLİNMİYOR
        self.single_panel_host_layout.addWidget(panel)
        self.single_panel_title.setText(view_name.capitalize())

        self.app_stack.setCurrentWidget(self.single_panel_page)
        panel.canvas.draw_idle()

    def _restore_expanded_panel(self):
        if self._expanded_panel is None:
            self.app_stack.setCurrentIndex(0)
            return

        view_name = self._expanded_panel
        panel = self.slice_panels[view_name]

        panel.setParent(None)
        self.slice_splitter.insertWidget(self._expanded_index, panel)
        panel.expand_btn.setVisible(True)

        return_page = self._expand_return_page or self.app_stack.widget(0)
        self._expanded_panel = None
        self._expanded_index = None
        self._expand_return_page = None

        self.app_stack.setCurrentWidget(return_page)
        panel.canvas.draw_idle()

    def _zoom_slice(self, view_name, factor):
        self.slice_zoom[view_name] *= factor
        self.slice_zoom[view_name] = max(0.2, min(self.slice_zoom[view_name], 10.0))
        self._update_slice_views()


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #12161c;
    color: #e6e9ef;
    font-family: 'Segoe UI', sans-serif;
    font-size: 13px;
}

QGroupBox {
    background-color: #1a1f28;
    border: 1px solid #2a3140;
    border-radius: 10px;
    margin-top: 14px;
    padding: 10px;
    font-weight: 600;
    color: #8fb8ff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #8fb8ff;
}

QFrame#slicePanel {
    background-color: #161b22;
    border: 1px solid #2a3140;
    border-radius: 10px;
}

QFrame#topRibbon {
    background-color: #151a22;
    border: 1px solid #2a3140;
    border-radius: 14px;
}

QTabWidget#toolsTabs::pane {
    border: 1px solid #2a3140;
    border-radius: 12px;
    top: -1px;
}

QTabBar::tab {
    background: #18202c;
    color: #9da9bb;
    padding: 8px 14px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 2px;
}

QTabBar::tab:selected {
    background: #23314a;
    color: #f4f7fb;
}

QLabel#appTitle {
    color: #f4f7fb;
    font-size: 18px;
    font-weight: 700;
}

QLabel#appSubtitle {
    color: #8f99aa;
    font-size: 12px;
}

QPushButton {
    background-color: #1e2a3f;
    color: #e6e9ef;
    border: 1px solid #34456b;
    border-radius: 8px;
    padding: 8px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2a3c5c;
    border: 1px solid #4a6bb0;
}
QPushButton:pressed {
    background-color: #16202f;
}

QLabel {
    color: #b7c1d1;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #232b38;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #4a90ff;
    width: 16px;
    margin: -6px 0;
    border-radius: 8px;
}
QSlider::sub-page:horizontal {
    background: #3568c9;
    border-radius: 3px;
}

QCheckBox {
    color: #d7deea;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #4a6bb0;
    background: #1a1f28;
}
QCheckBox::indicator:checked {
    background: #4a90ff;
    border: 1px solid #4a90ff;
}

QTabWidget::pane {
    border: 1px solid #2a3140;
    border-radius: 8px;
    background-color: #0d1015;
}
QTabBar::tab {
    background: #1a1f28;
    color: #9aa6ba;
    padding: 9px 18px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background: #0d1015;
    color: #8fb8ff;
    border-bottom: 2px solid #4a90ff;
}

QScrollArea {
    border: none;
}
QScrollBar:vertical {
    background: #1a1f28;
    width: 10px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #34456b;
    border-radius: 5px;
    min-height: 20px;
}

QFrame {
    background-color: #161b24;
    border-radius: 6px;
}

QMessageBox {
    background-color: #1a1f28;
}
"""


def main():
    with open("configs/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)
    window = LungViewerApp(cfg)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()