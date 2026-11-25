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
import shutil
from datetime import datetime


def _get_base_dir():
    """Resolve application base directory for source and PyInstaller runs."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE_DIR = _get_base_dir()
# Three.js tabanlı 3B görüntüleyici. (Unity WebGL yaklaşımı terk edildi:
# QtWebEngine 5.15 = Chromium 83 ve Unity 6'nın ürettiği WebAssembly/JS
# bu motorda çalışmıyor.)

def _konsolu_utf8_yap():
    """stdout/stderr'i UTF-8'e sabitler.

    Turkce Windows'ta konsol kodlamasi cp1254 ve bu kod sayfasi '+' disindaki
    isaretleri (ok, onay, kutu cizgileri) kodlayamiyor; tek bir print cagrisi
    UnicodeEncodeError ile tum islemi dusurebiliyordu -- mesh uretimi tam da
    boyle cokmustu. pythonw altinda akislar None olabilecegi icin korumali.
    """
    for akis in (sys.stdout, sys.stderr):
        try:
            akis.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_konsolu_utf8_yap()

# Yapı adlarının panelde görünen Türkçe karşılıkları. Ham adlar
# (lung_upper_lobe_right, segment_sag_S1) tablo sütununda hem okunmuyor hem
# de dar sütunda kırpılıyordu.
# Yapi adi eslemesi notr bir modulde: PDF raporu da ayni adlari
# kullanmali ve rapor modulu Qt'ye bagimli olmamali.
from src.analysis.yapi_adlari import YAPI_GORUNEN_AD, yapi_gorunen_ad  # noqa: F401


APP_TITLE = "VOLA"
APP_SUBTITLE = "AI & 3D Respiratory Simulation"

# Logo ve simgeler. Yoksa uygulama yine çalışır, sadece varsayılan simge kullanılır.
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
LOGO_PATH = os.path.join(ASSETS_DIR, "vola_logo.png")
LOGO_MARK_PATH = os.path.join(ASSETS_DIR, "vola_mark.png")
ICON_PATH = os.path.join(ASSETS_DIR, "vola.ico")

VIEWER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "threejs_viewer")
VIEWER_INDEX = os.path.join(VIEWER_DIR, "index.html")

# .glb sahnesinin üretildiği klasör; görüntüleyici sunucusu bunu /model/ altında yayınlar.
SCENE_EXPORT_DIR = os.path.join(BASE_DIR, "outputs", "unity_export")
SCENE_GLB_NAME = "lung_scene.glb"

import yaml
import torch
import numpy as np
import threading
import http.server
import socketserver
import urllib.request
import urllib.error
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from src.inference.predict_and_visualize import predict_with_probability
from src.visualization.combine_full_scene import build_combined_scene
from src.visualization.mesh_export import export_scene_as_gltf
from PyQt5.QtCore import QThread, pyqtSignal, QEvent, QPointF, QUrl
from PyQt5.QtWidgets import QProgressDialog
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QPainter, QColor, QPen, QImage, QIcon, QPixmap
from PyQt5.QtWidgets import QDialog
from PyQt5.QtWidgets import QSizePolicy
from PyQt5.QtWebEngineWidgets import QWebEngineView, QWebEngineSettings
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSlider, QLabel, QPushButton, QColorDialog, QFileDialog, QTabWidget,
    QGroupBox, QMessageBox, QScrollArea, QCheckBox, QFrame, QSplitter,
    QStackedWidget, QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit, QButtonGroup,
    QDockWidget, QToolButton, QMenu, QComboBox,
    QTreeWidget, QTreeWidgetItem, QGridLayout
)
from PyQt5.QtCore import Qt, QSize, QSettings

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
        self._last_ct_filepath = None      # PDF raporunda gosterilir
        self._last_measurements = None     # son tumor olcumleri
        self._captured_images = []         # rapora girecek 3B goruntuler
        self.slice_tool_mode = "browse"

        # 2B kesit döndürme/zoom durumları
        # Coronal görünüm, ham NIfTI eksen sırasından dolayı doğal olarak
        # 180° ters geliyor -- bunu her seferinde manuel düzeltmek yerine
        # SABİT bir temel düzeltme olarak burada tanımlıyoruz. Kullanıcının
        # döndürme tuşu bu sabit değerin ÜZERİNE eklenir, sıfırlanmaz.
        self.slice_base_rotation = {"axial": 0, "coronal": 180, "sagittal": 0}
        self.slice_rotation = dict(self.slice_base_rotation)
        self.slice_zoom = {"axial": 1.0, "coronal": 1.0, "sagittal": 1.0}

        self.setWindowTitle(APP_TITLE)
        self._apply_app_icon()
        self.resize(1600, 950)

        self._build_ui()

    # Varsayılan panel yerleşimi değiştikçe artır (kayıtlı düzeni geçersiz kılar).
    LAYOUT_VERSION = 5

    # Panel tanımları: anahtar -> (başlık, oluşturucu, varsayılan alan)
    # Anahtarlar eski sayfa anahtarlarıyla AYNI bırakıldı; kodun başka
    # yerlerindeki _switch_page("structures") gibi çağrılar çalışmaya devam etsin.
    DOCK_SPECS = [
        ("file", "📁  İşlemler", "_build_file_page", Qt.LeftDockWidgetArea),
        ("structures", "🎨  Yapılar", "_build_structures_page", Qt.RightDockWidgetArea),
        ("slices2d", "🩻  2B Kesitler", "_build_slice_page", Qt.BottomDockWidgetArea),
        ("help", "❔  Yardım", "_build_help_page", Qt.LeftDockWidgetArea),
    ]

    def _build_ui(self):
        # 3B görünüm MERKEZ widget olarak kalır. Onu da dock yapmayı denedik
        # ama QWebEngineView bir dock içinde beyaz kalıyor ve yerleşim
        # bozuluyordu. Diğer paneller zaten merkezin dört bir yanına
        # sürüklenebildiği için pratik bir kayıp yok.
        self.setDockOptions(
            QMainWindow.AnimatedDocks
            | QMainWindow.AllowNestedDocks
            | QMainWindow.AllowTabbedDocks
            | QMainWindow.GroupedDragging
        )
        self.setTabPosition(Qt.AllDockWidgetAreas, QTabWidget.North)
        self.setCentralWidget(self._build_viewer_page())

        self.docks = {}
        for key, title, builder, area in self.DOCK_SPECS:
            dock = QDockWidget(title, self)
            dock.setObjectName("dock_" + key)   # saveState/restoreState için şart
            dock.setWidget(getattr(self, builder)())
            dock.setAllowedAreas(Qt.AllDockWidgetAreas)
            dock.setFeatures(
                QDockWidget.DockWidgetMovable
                | QDockWidget.DockWidgetFloatable
                | QDockWidget.DockWidgetClosable
            )
            self.addDockWidget(area, dock)
            self.docks[key] = dock

        self._build_toolbar()
        self._apply_default_layout()
        self._restore_layout()

        # Görüntüleyici artık MERKEZ widget; kullanıcı ona "geçmiyor", hep ekranda.
        # Bu yüzden yüklemeyi burada tetikliyoruz. singleShot(0) şart: doğrudan
        # __init__ içinden load() çağrılırsa Qt olay döngüsü henüz başlamadığı
        # için istek sessizce düşüyor ve panel bomboş (beyaz) kalıyor.
        QTimer.singleShot(0, self._ensure_viewer_loaded)

        self._expanded_panel = None
        self._expanded_index = None
        self._expand_return_page = None

    def _apply_app_icon(self):
        """Pencere ve görev çubuğu simgesini ayarlar."""
        icon = _load_app_icon()
        if icon is not None:
            self.setWindowIcon(icon)

    def showEvent(self, event):
        super().showEvent(event)
        # Başlık çubuğu ancak pencere gerçekten oluşturulduktan sonra
        # koyulaştırılabilir (winId() bir HWND döndürmeli).
        if not getattr(self, "_dark_titlebar_done", False):
            self._dark_titlebar_done = True
            self._apply_dark_titlebar()

    def _apply_dark_titlebar(self):
        """Windows'un beyaz başlık çubuğunu koyu temaya çevirir.

        Qt stylesheet'i pencere ÇERÇEVESİNİ boyayamaz -- o Windows'a ait.
        Koyu arayüzün üstünde parlak beyaz bir şerit kalıyordu. DWM'in
        immersive dark mode özniteliği bunu düzeltir (Windows 10 1809+ / 11).
        """
        if sys.platform != "win32":
            return
        try:
            import ctypes

            hwnd = int(self.winId())
            enabled = ctypes.c_int(1)
            # 20 = DWMWA_USE_IMMERSIVE_DARK_MODE (Win10 1903+ / Win11)
            # 19 = aynı özniteliğin Win10 1809-1903 arasındaki numarası
            for attribute in (20, 19):
                result = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, attribute, ctypes.byref(enabled), ctypes.sizeof(enabled)
                )
                if result == 0:
                    return
        except Exception as error:
            print(f"Koyu başlık çubuğu uygulanamadı: {error}")

    def _settings(self):
        return QSettings("VOLA", "VOLA")

    def _restore_layout(self):
        """Kullanıcının önceki oturumda düzenlediği panel yerleşimini geri yükler.

        LAYOUT_VERSION, varsayılan yerleşim her değiştiğinde artırılmalı; aksi
        halde kullanıcının kayıtlı eski düzeni yeni varsayılanı ezer ve
        değişiklikler hiç görünmez.
        """
        settings = self._settings()
        if settings.value("layoutVersion", 0, type=int) != self.LAYOUT_VERSION:
            return

        geometry = settings.value("windowGeometry")
        state = settings.value("windowState")
        if geometry is not None:
            self.restoreGeometry(geometry)
        if state is not None:
            self.restoreState(state)

    def closeEvent(self, event):
        settings = self._settings()
        settings.setValue("layoutVersion", self.LAYOUT_VERSION)
        settings.setValue("windowGeometry", self.saveGeometry())
        settings.setValue("windowState", self.saveState())
        super().closeEvent(event)

    def _build_toolbar(self):
        bar = self.addToolBar("Ana")
        bar.setObjectName("mainToolBar")
        bar.setMovable(False)
        bar.setIconSize(QSize(18, 18))

        # Araç çubuğunda küçük logo
        if os.path.exists(LOGO_MARK_PATH):
            mark = QLabel()
            mark.setPixmap(
                QPixmap(LOGO_MARK_PATH).scaled(
                    26, 26, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
            mark.setContentsMargins(8, 0, 4, 0)
            bar.addWidget(mark)

        title = QLabel(f"{APP_TITLE}  ")
        title.setObjectName("appTitle")
        title.setToolTip(APP_SUBTITLE)
        bar.addWidget(title)
        bar.addSeparator()

        # "Paneller" menüsü: kapatılan bir paneli geri getirmenin yolu.
        panels_btn = QToolButton()
        panels_btn.setText("Paneller ▾")
        panels_btn.setPopupMode(QToolButton.InstantPopup)
        panels_menu = QMenu(panels_btn)
        for key, dock in self.docks.items():
            # toggleViewAction, paneli aç/kapatan hazır bir QAction verir.
            action = dock.toggleViewAction()
            action.setText(dock.windowTitle())
            panels_menu.addAction(action)
        panels_btn.setMenu(panels_menu)
        bar.addWidget(panels_btn)

        bar.addSeparator()
        bar.addAction("Tümünü Sığdır", self._fit_all_slices)
        bar.addAction("Varsayılan Görünüm", self._reset_modern_view)
        bar.addAction("Yardım", self._show_help_screen)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        bar.addWidget(spacer)

        self.status_hint = QLabel("Panelleri başlıklarından sürükleyerek yeniden düzenleyebilirsiniz.  ")
        self.status_hint.setObjectName("navSubtitle")
        bar.addWidget(self.status_hint)

    def _apply_default_layout(self):
        """Varsayılan panel yerleşimi.

        SOL: 2B Kesitler (axial/coronal/sagittal ALT ALTA) ve altında İşlemler
        ORTA: 3B sahne
        SAĞ: Yapılar

        Kesitler önce altta, üç görüntü YAN YANA duruyordu. İki sorun vardı:
        alttaki şerit 3B sahneyi eziyordu ve yan yana dizilen üç kare pencere
        genişliğini paylaştığı için her biri küçük kalıyordu. Solda dikey
        sütunda alt alta dizilince her kesit panelin tam genişliğini kullanıyor.
        """
        for key, dock in self.docks.items():
            dock.setFloating(False)
            dock.show()

        self.addDockWidget(Qt.LeftDockWidgetArea, self.docks["slices2d"])
        self.addDockWidget(Qt.LeftDockWidgetArea, self.docks["file"])
        self.addDockWidget(Qt.RightDockWidgetArea, self.docks["structures"])
        self.addDockWidget(Qt.LeftDockWidgetArea, self.docks["help"])

        # Sol sütunda kesitler üstte, İşlemler altında.
        self.splitDockWidget(self.docks["slices2d"], self.docks["file"], Qt.Vertical)

        self.docks["help"].hide()

        # resizeDocks, panelin minimumSizeHint'ini aşamaz; kesit paneli üç
        # görüntü içerdiği için doğal olarak çok büyük geliyor ve merkezdeki
        # 3B sahneyi eziyordu. Alt sınırları burada düşürülüyor.
        slice_widget = self.docks["slices2d"].widget()
        if slice_widget is not None:
            slice_widget.setMinimumHeight(240)
            slice_widget.setMinimumWidth(330)
        for panel in getattr(self, "slice_panels", {}).values():
            panel.setMinimumHeight(140)
            panel.setMinimumWidth(200)

        self.resizeDocks(
            [self.docks["slices2d"], self.docks["structures"]], [400, 430], Qt.Horizontal
        )
        self.resizeDocks(
            [self.docks["slices2d"], self.docks["file"]], [700, 260], Qt.Vertical
        )

    def _build_file_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        file_group = QGroupBox("BT / MR Dosya Islemleri")
        file_layout = QVBoxLayout(file_group)
        file_layout.setSpacing(10)

        # TEK TUS. Daha once uc tus vardi: "DICOM -> NIfTI Donustur",
        # "Detayli Sahne Olustur" ve "2B Kesit Analizi" -- kullanici ayni
        # goruntu icin ucune sirayla basmak zorundaydi. Artik:
        #   - donusum gerekiyorsa sessizce yapilir (_nifti_ye_cevir)
        #   - 2B kesitler sahne bitince kendiliginden yuklenir
        self.load_advanced_btn = QPushButton("🫁 Detaylı Sahne Oluştur")
        self.load_advanced_btn.setToolTip(
            "BT görüntüsünü seçin: NIfTI, DICOM serisi (.dcm), NRRD veya MHA.\n"
            "Gereken dönüştürme kendiliğinden yapılır; 2B kesitler de üretilir."
        )
        self.load_advanced_btn.clicked.connect(self.on_load_advanced_scene)
        file_layout.addWidget(self.load_advanced_btn)

        self.report_btn = QPushButton("📄 PDF Rapor Oluştur")
        self.report_btn.clicked.connect(self.on_export_report)
        file_layout.addWidget(self.report_btn)

        self.status_label = QLabel("Henuz bir goruntu yuklenmedi.")
        self.status_label.setWordWrap(True)
        file_layout.addWidget(self.status_label)

        layout.addWidget(file_group)

        # NOT: Buradaki "Akciger / Damarlar / Tumor" saydamlık grupları kaldırıldı.
        # Aynı işi "Yapılar" paneli yapı bazında ve gerçek segmentasyon
        # sonuçlarıyla zaten yapıyor; bunlar eski, sabit ve kısmen işlevsiz
        # (Damarlar grubu hiç bağlı değildi) kontrollerdi.

        layout.addStretch()
        return page

    def _build_slice_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        layout.addWidget(self._create_slice_toolbar())

        self.slice_view_stack = QStackedWidget()

        normal_page = QWidget()
        normal_layout = QVBoxLayout(normal_page)
        normal_layout.setContentsMargins(0, 0, 0, 0)

        # DIKEY: kesitler sol sutunda alt alta dizilir. Yan yanayken uc kare
        # panel genisligini paylasiyor ve her biri kucuk kaliyordu.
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
        self.slice_splitter.setSizes([420, 420, 420])

        normal_layout.addWidget(self.slice_splitter, stretch=1)
        self.slice_view_stack.addWidget(normal_page)

        expanded_page = QWidget()
        expanded_layout = QVBoxLayout(expanded_page)
        expanded_layout.setContentsMargins(0, 0, 0, 0)
        expanded_layout.setSpacing(8)

        header = QFrame()
        header.setObjectName("helpHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 10, 12, 10)
        header_layout.setSpacing(10)

        back_btn = QPushButton("← Geri")
        back_btn.clicked.connect(self._restore_expanded_panel)
        header_layout.addWidget(back_btn)

        self.single_panel_title = QLabel("")
        self.single_panel_title.setObjectName("helpHeaderTitle")
        header_layout.addWidget(self.single_panel_title)
        header_layout.addStretch()

        expanded_layout.addWidget(header)

        self.single_panel_host = QWidget()
        self.single_panel_host_layout = QVBoxLayout(self.single_panel_host)
        self.single_panel_host_layout.setContentsMargins(0, 0, 0, 0)
        expanded_layout.addWidget(self.single_panel_host, stretch=1)

        self.slice_view_stack.addWidget(expanded_page)
        layout.addWidget(self.slice_view_stack, stretch=1)
        return page

    def _build_structures_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        actions_row = QHBoxLayout()
        actions_row.setSpacing(8)
        self.show_all_structures_btn = QPushButton("Tümünü Göster")
        self.show_all_structures_btn.clicked.connect(lambda: self._set_all_structures_visibility(True))
        actions_row.addWidget(self.show_all_structures_btn)
        self.hide_all_structures_btn = QPushButton("Tümünü Gizle")
        self.hide_all_structures_btn.clicked.connect(lambda: self._set_all_structures_visibility(False))
        actions_row.addWidget(self.hide_all_structures_btn)
        actions_row.addStretch()
        layout.addLayout(actions_row)

        hint = QLabel("Yapıları gruplar hâlinde yönetin: grup satırındaki göz ve sürgü, altındaki tüm yapılara uygulanır.")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # --- Tümör ölçümleri -------------------------------------------------
        self.measurement_box = QGroupBox("📏  Tümör Ölçümleri")
        self.measurement_box.setObjectName("measurementBox")
        measurement_layout = QVBoxLayout(self.measurement_box)
        measurement_layout.setContentsMargins(12, 8, 12, 10)
        measurement_layout.setSpacing(4)
        self.measurement_label = QLabel("Sahne oluşturulunca ölçümler burada görünecek.")
        self.measurement_label.setWordWrap(True)
        self.measurement_label.setTextFormat(Qt.RichText)
        measurement_layout.addWidget(self.measurement_label)
        layout.addWidget(self.measurement_box)

        # --- Kesit düzlemi ---------------------------------------------------
        clip_box = QGroupBox("🔪  Kesit Düzlemi")
        clip_layout = QVBoxLayout(clip_box)
        clip_layout.setContentsMargins(12, 8, 12, 10)
        clip_layout.setSpacing(6)

        axis_row = QHBoxLayout()
        axis_row.setSpacing(6)
        axis_row.addWidget(QLabel("Eksen"))
        self.clip_axis = QComboBox()
        # (görünen ad, JS'e gidecek eksen)
        for label, value in [
            ("Kapalı", "none"), ("Sagittal (X)", "x"),
            ("Axial (Y)", "y"), ("Coronal (Z)", "z"),
        ]:
            self.clip_axis.addItem(label, value)
        self.clip_axis.currentIndexChanged.connect(self._apply_clip_plane)
        axis_row.addWidget(self.clip_axis, stretch=1)

        self.clip_flip = QCheckBox("Ters")
        self.clip_flip.setToolTip("Kesilen tarafı değiştirir")
        self.clip_flip.stateChanged.connect(self._apply_clip_plane)
        axis_row.addWidget(self.clip_flip)
        clip_layout.addLayout(axis_row)

        self.clip_slider = QSlider(Qt.Horizontal)
        self.clip_slider.setMinimum(0)
        self.clip_slider.setMaximum(100)
        self.clip_slider.setValue(50)
        self.clip_slider.valueChanged.connect(self._apply_clip_plane)
        clip_layout.addWidget(self.clip_slider)

        layout.addWidget(clip_box)
        self._apply_clip_plane()   # kapalı başlar; slider/ters devre dışı kalsın

        # --- Görünüm önayarları ---------------------------------------------
        # NEDEN: yapı sayısı 9'dan 27'ye çıktı (5 lob + 3 yol + tümör +
        # 18 bronkopulmoner segment). Düz listede her satırı tek tek açıp
        # kapamak kullanılabilir değildi. Önayarlar asıl kullanım
        # senaryolarını tek tıkla kuruyor.
        preset_box = QGroupBox("👁  Görünüm Önayarları")
        preset_layout = QGridLayout(preset_box)
        preset_layout.setContentsMargins(10, 8, 10, 10)
        preset_layout.setSpacing(6)
        for i, (etiket, anahtar, ipucu) in enumerate([
            ("Genel bakış", "genel", "Loblar, hava yolu, arter ve tümör"),
            ("Sadece segmentler", "segmentler", "Segmentler opak, loblar kapalı"),
            ("Damarsız", "damarsiz", "Loblar ve tümör; damarlar kapalı"),
            ("Tümör odaklı", "tumor", "Tümör opak, çevresi soluk"),
        ]):
            btn = QPushButton(etiket)
            btn.setToolTip(ipucu)
            btn.clicked.connect(lambda _, a=anahtar: self._onayar_uygula(a))
            preset_layout.addWidget(btn, i // 2, i % 2)
        layout.addWidget(preset_box)

        self.structure_search = QLineEdit()
        self.structure_search.setPlaceholderText("Yapi ara...")
        self.structure_search.textChanged.connect(self._filter_structure_table)
        layout.addWidget(self.structure_search)

        # Düz tablo yerine AĞAÇ: yapılar kategoriye göre gruplanır, grup
        # satırındaki tek onay kutusu ve tek sürgü altındaki her şeye uygulanır.
        self.structure_tree = QTreeWidget()
        self.structure_tree.setColumnCount(4)
        self.structure_tree.setHeaderLabels(["Yapı", "Göz", "Saydamlık", ""])
        # Alternatif satir renklendirmesi KAPALI: koyu temada beyaz seritler
        # olusturup yazilari okunmaz hale getiriyordu.
        self.structure_tree.setAlternatingRowColors(False)
        self.structure_tree.setSelectionMode(QTreeWidget.NoSelection)
        self.structure_tree.setFocusPolicy(Qt.NoFocus)
        self.structure_tree.setRootIsDecorated(True)
        self.structure_tree.setUniformRowHeights(False)
        self.structure_tree.setIndentation(14)
        # Ad sutunu esner; digerleri dar ve sabit kalir ki panel genisletilmeden
        # de yapi adlari okunabilsin.
        self.structure_tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.structure_tree.header().setSectionResizeMode(1, QHeaderView.Fixed)
        self.structure_tree.header().setSectionResizeMode(2, QHeaderView.Fixed)
        self.structure_tree.header().setSectionResizeMode(3, QHeaderView.Fixed)
        self.structure_tree.header().resizeSection(1, 38)
        self.structure_tree.header().resizeSection(2, 132)
        self.structure_tree.header().resizeSection(3, 34)
        # Grup başlığındaki ▸/▾ oku açılıp kapandıkça güncellenir.
        self.structure_tree.itemExpanded.connect(self._agac_okunu_tazele)
        self.structure_tree.itemCollapsed.connect(self._agac_okunu_tazele)
        layout.addWidget(self.structure_tree, stretch=1)

        self.structure_opacity_labels = {}
        self.structure_opacity_sliders = {}
        self.structure_color_buttons = {}
        self.structure_visibility_checks = {}
        return page

    def _build_viewer_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        viewer_toolbar = QHBoxLayout()
        viewer_toolbar.setContentsMargins(0, 0, 0, 0)
        viewer_toolbar.setSpacing(4)
        # Kullanıcı modeli istediği açıya/ayara getirdikten sonra görüntü yakalar;
        # rapora bu yakalananlar girer.
        self.capture_btn = QPushButton("📷 Görüntü Yakala")
        self.capture_btn.setFixedHeight(28)
        self.capture_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.capture_btn.setToolTip("Sahnenin o anki görünümünü rapora eklemek üzere kaydeder")
        self.capture_btn.clicked.connect(self.on_capture_scene)
        viewer_toolbar.addWidget(self.capture_btn)

        self.capture_count_label = QLabel("0 görüntü")
        self.capture_count_label.setObjectName("navSubtitle")
        viewer_toolbar.addWidget(self.capture_count_label)

        self.vr_btn = QPushButton("🥽 VR'da Aç")
        self.vr_btn.setFixedHeight(28)
        self.vr_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.vr_btn.setToolTip(
            "Sahneyi sistem tarayıcısında WebXR ile açar (VR başlığı gerekir)"
        )
        self.vr_btn.clicked.connect(self.on_open_vr)
        viewer_toolbar.addWidget(self.vr_btn)

        self.clear_captures_btn = QPushButton("Temizle")
        self.clear_captures_btn.setFixedHeight(28)
        self.clear_captures_btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.clear_captures_btn.clicked.connect(self.on_clear_captures)
        viewer_toolbar.addWidget(self.clear_captures_btn)

        viewer_toolbar.addStretch()
        layout.addLayout(viewer_toolbar)
        self._update_capture_label()

        self.viewer_webview = QWebEngineView()
        self.viewer_webview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.viewer_webview.loadFinished.connect(
            lambda ok: self._on_viewer_load_finished(ok)
        )
        web_settings = self.viewer_webview.settings()
        for attribute in (
            QWebEngineSettings.WebGLEnabled,
            QWebEngineSettings.Accelerated2dCanvasEnabled,
            QWebEngineSettings.LocalContentCanAccessFileUrls,
            QWebEngineSettings.LocalContentCanAccessRemoteUrls,
        ):
            web_settings.setAttribute(attribute, True)
        self.viewer_webview.page().profile().clearHttpCache()

        # NOT: Sayfa burada YÜKLENMİYOR. __init__ içinden, yani Qt olay döngüsü
        # başlamadan önce load() çağrılırsa QtWebEngine isteği sessizce düşürüyor
        # (loadFinished=False, url boş). Yükleme, kullanıcı sekmeye ilk geçtiğinde
        # _ensure_viewer_loaded() ile yapılır; bu aynı zamanda uygulama açılışını
        # hızlandırır çünkü .glb ancak gerekince indirilir.
        self._viewer_load_started = False
        # Bu oturumda henüz sahne üretilmedi; diskteki eski .glb gösterilmez.
        self._scene_ready = False

        layout.addWidget(self.viewer_webview)
        return page

    def _ensure_viewer_loaded(self):
        """3B Görünüm sekmesine ilk geçişte sunucuyu başlatıp sayfayı yükler."""
        if self._viewer_load_started:
            return

        if not os.path.exists(VIEWER_INDEX):
            self.viewer_webview.setHtml(
                f"<h2 style='color:white; background:black; padding:20px;'>"
                f"3B görüntüleyici bulunamadı:<br>{VIEWER_INDEX}</h2>"
            )
            return

        # file:// yerine yerel HTTP sunucusu şart: ES module import'ları
        # ve .glb fetch'i file:// protokolünde CORS'a takılıyor.
        self._start_viewer_server(VIEWER_DIR, port=8766)
        self._viewer_load_started = True

        # Diskte önceki hastadan kalan bir lung_scene.glb olabilir. Onu
        # otomatik göstermek yanıltıcı olur -- kullanıcı yeni hastanın
        # sahnesine baktığını sanır. Sahne ancak bu oturumda üretildiyse yüklenir.
        query = "?model=model/" + SCENE_GLB_NAME if self._scene_ready else "?model="
        self.viewer_webview.load(QUrl("http://localhost:8766/index.html" + query))

    def _on_viewer_load_finished(self, ok):
        print(f"3B görüntüleyici yükleme sonucu: {ok}")
        if ok:
            # Yalnızca bu oturumda üretilmiş bir sahne varsa gönder; yoksa
            # sayfa "Henüz bir sahne oluşturulmadı" mesajında kalsın.
            if self._scene_ready:
                self._send_glb_to_viewer()
            self._apply_structure_states_to_viewer()
        elif getattr(self, "_viewer_load_retries", 0) < 3:
            # Sınırlı yeniden deneme; ilk istek zamanlama yüzünden düşebiliyor.
            self._viewer_load_retries = getattr(self, "_viewer_load_retries", 0) + 1
            self._viewer_load_started = False
            QTimer.singleShot(400, self._ensure_viewer_loaded)

    def _create_slice_toolbar(self):
        """Kesit araç çubuğu.

        Altı tuş tek sıradayken sol sütunda yazılar kesiliyordu ("Gezinme"
        -> "zın"). Panel genişliğini altı tuşa göre ayarlamak sol sütunu
        gereksiz şişiriyor, bu yüzden tuşlar 3+3 olarak iki satıra alındı:
        yazılar tam görünüyor ve panel dar kalabiliyor.
        """
        tool_bar = QFrame()
        tool_layout = QGridLayout(tool_bar)
        tool_layout.setContentsMargins(10, 8, 10, 8)
        tool_layout.setSpacing(6)

        tuslar = [
            ("Gezinme", lambda: self._set_slice_tool_mode("browse")),
            ("Cetvel", lambda: self._set_slice_tool_mode("measure")),
            ("İşaretleme", lambda: self._set_slice_tool_mode("marker")),
            ("Sığdır", self._fit_all_slices),
            ("Sıfırla", self._reset_modern_view),
            ("Temizle", self._clear_all_overlays),
        ]
        for i, (etiket, islev) in enumerate(tuslar):
            btn = QPushButton(etiket)
            btn.setMinimumWidth(92)
            btn.clicked.connect(lambda _, f=islev: f())
            tool_layout.addWidget(btn, i // 3, i % 3)

        return tool_bar

    def _build_help_page(self):
        help_page = QWidget()
        help_layout = QVBoxLayout(help_page)
        help_layout.setContentsMargins(8, 8, 8, 8)
        help_layout.setSpacing(10)

        top_bar = QFrame()
        top_bar.setObjectName("helpHeader")
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(14, 14, 14, 14)
        top_bar_layout.setSpacing(12)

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

    def _switch_page(self, page_key: str):
        """İlgili paneli görünür yapıp öne getirir.

        Dock mimarisine geçilirken adı korundu: kodun başka yerlerindeki
        _switch_page("structures") gibi çağrılar aynen çalışmaya devam ediyor.
        Artık sayfa değiştirmiyor, paneli odağa alıyor.
        """
        if page_key == "viewer3d":
            self._ensure_viewer_loaded()
            return

        dock = self.docks.get(page_key)
        if dock is None:
            return
        dock.show()
        dock.raise_()

    def _show_help_screen(self):
        self._switch_page("help")

    def _show_slice_screen(self):
        self._switch_page("slices2d")

    def _filter_structure_table(self, text):
        """Ağaçta arama: eşleşmeyen yapı satırları gizlenir.

        Grup satırı, altında görünür bir çocuk kaldıysa açık kalır; hepsi
        elendiyse grup da gizlenir -- boş başlık bırakmak kafa karıştırıyordu.
        """
        query = text.strip().lower()
        for i in range(self.structure_tree.topLevelItemCount()):
            grup = self.structure_tree.topLevelItem(i)
            self._filtrele_dugum(grup, query)

    def _filtrele_dugum(self, dugum, query: str) -> bool:
        """Düğümü filtreler; görünür kalıp kalmadığını döndürür."""
        gorunur_cocuk = False
        for j in range(dugum.childCount()):
            if self._filtrele_dugum(dugum.child(j), query):
                gorunur_cocuk = True
        kendi = (not query) or (query in dugum.text(0).lower())
        if dugum.childCount():
            gorunur = gorunur_cocuk or kendi
            dugum.setHidden(not gorunur)
            if query and gorunur_cocuk:
                dugum.setExpanded(True)
            return gorunur
        dugum.setHidden(not kendi)
        return kendi

    def _set_all_structures_visibility(self, visible: bool):
        for checkbox in self.structure_visibility_checks.values():
            checkbox.setChecked(visible)

    # --- Kategoriler ---------------------------------------------------------
    # Yapı adından hangi gruba gireceğini belirler. Grup sırası panelde
    # görünen sıradır.
    # "loblar" grubu normalde BOŞ gelir: akciğer sahnede bronkopulmoner
    # segmentlerle temsil ediliyor, loblar çıkarıldı (ikisi aynı hacmi iki
    # kez kaplayıp sahneyi puslandırıyordu). Grup yine de listede duruyor,
    # çünkü segment üretimi başarısız olursa sahne loblara düşüyor ve o
    # durumda panelde görünmeleri gerekiyor.
    # Hava yolu DAMARLARDAN AYRI bir grup: varsayılan saydamlıkları çok
    # farklı (hava yolu %95, damarlar %35) ve tek grup sürgüsü üçünü birden
    # aynı değere çekip hava yolunu saydamlaştırıyordu.
    YAPI_GRUPLARI = [
        ("segment_sag", "🫁  Sağ akciğer — segmentler"),
        ("segment_sol", "🫁  Sol akciğer — segmentler"),
        ("havayolu", "🌳  Hava yolu"),
        ("damarlar", "🩸  Damarlar"),
        ("tumor", "🔴  Tümör"),
        ("loblar", "🧩  Akciğer lobları (yedek)"),
    ]

    @staticmethod
    def _yapi_grubu(name: str) -> str:
        if name.startswith("segment_sag"):
            return "segment_sag"
        if name.startswith("segment_sol"):
            return "segment_sol"
        if "lobe" in name:
            return "loblar"
        if name == "tumor":
            return "tumor"
        if name == "airway":
            return "havayolu"
        return "damarlar"

    def _grup_gorunurlugu(self, grup_anahtari: str, acik: bool):
        """Grup satırındaki onay kutusu: altındaki her yapıya uygular."""
        for ad in self._grup_yapilari(grup_anahtari):
            kutu = self.structure_visibility_checks.get(ad)
            if kutu is not None:
                kutu.setChecked(acik)

    def _grup_saydamligi(self, grup_anahtari: str, deger: int):
        """Grup sürgüsü: altındaki her yapının saydamlığını eşitler."""
        for ad in self._grup_yapilari(grup_anahtari):
            surgu = self.structure_opacity_sliders.get(ad)
            if surgu is not None:
                surgu.setValue(deger)

    def _grup_yapilari(self, grup_anahtari: str) -> list:
        return [ad for ad in self.structure_visibility_checks
                if self._yapi_grubu(ad) == grup_anahtari]

    def _onayar_uygula(self, anahtar: str):
        """Görünüm önayarları.

        Her önayar (görünür mü, saydamlık) çiftlerini grup bazında kurar.
        None saydamlık = o grubun saydamlığına dokunma.
        """
        # Akciğeri SEGMENTLER temsil ediyor (loblar sahneden çıkarıldı), bu
        # yüzden her önayarda segment grupları açık kalır -- kapatmak akciğeri
        # tamamen yok ederdi. Değişen şey saydamlıkları.
        onayarlar = {
            # grup           -> (görünür, saydamlık %)
            # Hava yolu her önayarda AÇIK ve belirgin kalır: segmentler onun
            # dallanmasından türetiliyor, sahnenin anatomik iskeleti o.
            "genel": {
                "segment_sag": (True, 28), "segment_sol": (True, 28),
                "havayolu": (True, 95), "damarlar": (True, 35),
                "tumor": (True, 100), "loblar": (False, None),
            },
            "segmentler": {
                "segment_sag": (True, 100), "segment_sol": (True, 100),
                "havayolu": (True, 95), "damarlar": (False, None),
                "tumor": (True, 100), "loblar": (False, None),
            },
            "damarsiz": {
                "segment_sag": (True, 35), "segment_sol": (True, 35),
                "havayolu": (True, 95), "damarlar": (False, None),
                "tumor": (True, 100), "loblar": (False, None),
            },
            "tumor": {
                "segment_sag": (True, 10), "segment_sol": (True, 10),
                "havayolu": (True, 60), "damarlar": (True, 15),
                "tumor": (True, 100), "loblar": (False, None),
            },
        }
        ayar = onayarlar.get(anahtar)
        if not ayar:
            return
        for grup, (gorunur, saydamlik) in ayar.items():
            if saydamlik is not None:
                self._grup_saydamligi(grup, saydamlik)
            self._grup_gorunurlugu(grup, gorunur)
            kutu = self.structure_group_checks.get(grup)
            if kutu is not None:
                kutu.blockSignals(True)
                kutu.setChecked(gorunur)
                kutu.blockSignals(False)
            surgu = self.structure_group_sliders.get(grup)
            if surgu is not None and saydamlik is not None:
                surgu.blockSignals(True)
                surgu.setValue(saydamlik)
                surgu.blockSignals(False)
        self.status_label.setText(f"Görünüm önayarı uygulandı: {anahtar}")

    def _set_structure_button_color(self, button, rgb_color):
        r = int(max(0.0, min(1.0, rgb_color[0])) * 255)
        g = int(max(0.0, min(1.0, rgb_color[1])) * 255)
        b = int(max(0.0, min(1.0, rgb_color[2])) * 255)
        button.setStyleSheet(
            f"QPushButton {{ background-color: rgb({r}, {g}, {b}); color: #10131a; font-weight: 700; }}"
        )

    def _fit_all_slices(self):
        for panel in getattr(self, "slice_panels", {}).values():
            panel.fit_to_window()

    def _reset_modern_view(self):
        """Panelleri varsayılan yerleşimine döndürür."""
        self.setStyleSheet(DARK_STYLESHEET)
        self._apply_default_layout()
        if hasattr(self, "slice_splitter"):
            self.slice_splitter.setSizes([420, 420, 420])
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

    # NOT: Eski "BT Dosyasi Sec ve Tahmin Baslat" akisi (on_load_ct,
    # _compute_inference, _on_inference_done/_error) ve ona bagli sabit
    # saydamlik/renk kontrolleri kaldirildi. Ayni isi artik
    # on_load_advanced_scene -> build_combined_scene yapiyor: tumor tahmini
    # + TotalSegmentator yapilarini TEK sahnede uretiyor.

    def _nifti_ye_cevir(self, secilen: str):
        """Secilen dosyayi gerekiyorsa NIfTI'ye cevirip yolunu dondurur.

        NIfTI zaten ise dokunmadan dondurur. DICOM (.dcm/.ima) secildiyse
        dosyanin bulundugu KLASORUN tamami bir seri olarak cevrilir -- tek
        bir .dcm tek dilimdir, hacim ancak seriden kurulur. Diger formatlar
        (.nrrd/.mha) tek dosya olarak cevrilir.

        Donusum ana is parcaciginda yapilir: saniyeler suruyor ve kullanici
        zaten dosya sectigi an bekliyor. Hata olursa None doner.
        """
        uzanti = secilen.lower()
        if uzanti.endswith(".nii") or uzanti.endswith(".nii.gz"):
            return secilen

        from src.io_tools.dicom_import import convert

        kaynak = os.path.dirname(secilen) if uzanti.endswith((".dcm", ".ima")) else secilen
        hedef = os.path.join(BASE_DIR, "data", "converted")
        self._start_busy("Görüntü NIfTI'ye dönüştürülüyor...")
        try:
            uretilen = convert(kaynak, hedef)
        except Exception as hata:
            self._stop_busy()
            QMessageBox.critical(self, "Dönüştürme hatası",
                                 f"Görüntü dönüştürülemedi:\n{hata}")
            return None
        finally:
            self._stop_busy()

        if not uretilen:
            QMessageBox.warning(self, "Dönüştürme", "Dönüştürülebilir görüntü bulunamadı.")
            return None

        if len(uretilen) == 1:
            self.status_label.setText(
                f"Dönüştürüldü: {os.path.basename(uretilen[0])}")
            return uretilen[0]

        # Birden fazla seri cikti: hangisinin analiz edilecegini kullanici secsin.
        from PyQt5.QtWidgets import QInputDialog
        secenekler = [os.path.basename(p) for p in uretilen]
        secim, tamam = QInputDialog.getItem(
            self, "Seri seçin",
            f"{len(uretilen)} seri bulundu. Hangisi analiz edilsin?",
            secenekler, 0, False)
        if not tamam:
            return None
        return uretilen[secenekler.index(secim)]




    def on_load_advanced_scene(self, preset_path: str = None, start_dir: str = ""):
        # preset_path: dönüştürme sonrası doğrudan o dosyayla devam etmek için.
        # (Qt sinyalleri slotlara bool gönderebildiği için tip kontrolü şart.)
        if isinstance(preset_path, str) and os.path.exists(preset_path):
            filepath = preset_path
        else:
            # TEK GIRIS NOKTASI: ayri bir "DICOM -> NIfTI Donustur" tusu vardi
            # ve kullanici once onu, sonra bunu calistirmak zorundaydi. Artik
            # hangi format secilirse secilsin gereken donusum burada, sessizce
            # yapiliyor. DICOM serisi icin klasordeki HERHANGI bir .dcm
            # secilmesi yeterli -- Qt'nin dosya secicisi klasor secemiyor,
            # serinin tamami dosyanin bulundugu klasorden okunuyor.
            filepath, _ = QFileDialog.getOpenFileName(
                self, "BT Görüntüsü Seç",
                start_dir if isinstance(start_dir, str) else "",
                "Tıbbi Görüntüler (*.nii *.nii.gz *.dcm *.ima *.nrrd *.nhdr *.mha *.mhd);;"
                "NIfTI (*.nii *.nii.gz);;"
                "DICOM (*.dcm *.ima);;"
                "Tüm Dosyalar (*)",
            )
        if not filepath:
            return

        filepath = self._nifti_ye_cevir(filepath)
        if not filepath:
            return

        self._last_ct_filepath = filepath   # PDF raporunda hasta/dosya bilgisi için

        # Analiz GPU'yu neredeyse tamamen dolduruyor. 3B görünüm aynı anda
        # her karede render etmeye devam ederse ekran kartı paylaşılamıyor ve
        # sistem donuyor -- render'ı analiz boyunca duraklatıyoruz.
        self._set_viewer_rendering(False)
        self._release_gpu_memory("analiz öncesi")

        self._start_busy("TotalSegmentator çalışıyor, bu birkaç dakika sürebilir...")

        self.worker = Worker(self._compute_advanced_scene, filepath)
        self.worker.finished.connect(self._on_advanced_scene_done)
        self.worker.error.connect(self._on_advanced_scene_error)
        self.worker.start()

    @staticmethod
    def _totalsegmentator_command() -> list:
        """TotalSegmentator'u çalıştıracak komutu döndürür.

        MODÜL olarak çağırıyoruz (`python -m totalsegmentator...`) çünkü
        TotalSegmentator.exe yalnızca venv\\Scripts içinde bulunuyor ve:
          - venv "aktive" edilmeden çalıştırıldığında PATH'te olmuyor,
          - dağıtım paketinde Scripts klasörü hiç yok (yalnızca
            site-packages kopyalanıyor), üstelik pip'in ürettiği bu .exe'ler
            içlerinde venv'in mutlak yolunu tuttuğu için kopyalansa da
            taşındıklarında çalışmazlardı.
        Modül yolu her iki ortamda da çalışır.
        """
        try:
            import totalsegmentator  # noqa: F401

            return [sys.executable, "-m", "totalsegmentator.bin.TotalSegmentator"]
        except ImportError:
            pass

        scripts_dir = os.path.dirname(sys.executable)
        for name in ("TotalSegmentator.exe", "TotalSegmentator"):
            candidate = os.path.join(scripts_dir, name)
            if os.path.exists(candidate):
                return [candidate]

        found = shutil.which("TotalSegmentator")
        if found:
            return [found]

        raise FileNotFoundError(
            "TotalSegmentator bulunamadı.\n"
            f"Aranan klasör: {scripts_dir}\n"
            "Kurulum için: pip install TotalSegmentator"
        )

    def _compute_advanced_scene(self, filepath: str):
        import subprocess
        totalseg_dir = os.path.join(BASE_DIR, "outputs", "totalseg_temp")
        mesh_dir = os.path.join(BASE_DIR, "outputs", "meshes_combined")
        os.makedirs(totalseg_dir, exist_ok=True)
        os.makedirs(mesh_dir, exist_ok=True)

        # ÖNCEKİ HASTANIN ÇIKTILARI SİLİNİR.
        #
        # Klasör temizlenmiyordu ve her çalıştırma yalnızca ÜRETTİĞİ dosyaların
        # üzerine yazıyordu. Eski dosyalar diskte kalıyor, ölçüm ve raporlama
        # da onları okuyabiliyordu. Gerçek bir hastada görüldü: lob mesh'leri
        # bir önceki günden, sol üst lobun segmentleri bir önceki
        # çalıştırmadan kalmıştı.
        #
        # En tehlikeli hâli: tümörü OLMAYAN bir hastada önceki hastanın
        # tumor.stl'i duruyor ve rapor onun ölçümünü bu hastaya yazıyor.
        silinen = 0
        for ad in os.listdir(mesh_dir):
            if ad.endswith(".stl") or ad == "tumor_olcum.json":
                try:
                    os.remove(os.path.join(mesh_dir, ad))
                    silinen += 1
                except OSError:
                    pass
        if silinen:
            print(f"Önceki çalıştırmadan {silinen} dosya temizlendi.")

        totalseg = self._totalsegmentator_command()
        for task in ("total", "lung_vessels"):
            # capture_output ŞART: uygulama pythonw ile açıldığında alt sürecin
            # stdout/stderr'i yoksa çıktı kaybolur ve hata teşhis edilemez.
            #
            # encoding/errors da ŞART: text=True Windows'ta sistem kodlamasını
            # (Türkçe kurulumda cp1254) kullanıyor ve TotalSegmentator'ın
            # ilerleme çıktısındaki bazı baytlar çözülemeyip okuma iş parçacığını
            # UnicodeDecodeError ile düşürüyordu -- yani hatayı göstermek için
            # eklediğimiz yakalama kendisi hataya yol açıyordu.
            result = subprocess.run(
                totalseg + ["-i", filepath, "-o", totalseg_dir, "-ta", task],
                capture_output=True, text=True,
                encoding="utf-8", errors="replace",
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                raise RuntimeError(
                    f"TotalSegmentator '{task}' görevinde başarısız oldu "
                    f"(çıkış kodu {result.returncode}).\n\n{detail[-1500:]}"
                )
        # Lob makullük denetimi: TotalSegmentator "bu lob yok" diyemediği için
        # rezeksiyon görmüş akciğerde olmayan lobu var gibi gösterir. Denetim
        # mesh üretiminden ÖNCE yapılır ki hata durumunda bile sonuç elimizde
        # olsun; segmentasyon dosyaları bu aşamada diskte hazırdır.
        try:
            from src.analysis.lobe_qc import denetle, eksik_loblari_devret
            lob_denetimi = denetle(filepath, totalseg_dir)

            # UYARMAK YETMEZ -- MODELİ DÜZELT.
            # Saptanmayan lobun maskesi komşusuna devredilir ve kendisi
            # boşaltılır. Bu, mesh üretiminden ve segment çıkarımından ÖNCE
            # yapılmalı: ikisi de bu .nii.gz dosyalarını okuyor, dolayısıyla
            # düzeltme hem 3B sahneye hem segmentlere taşınıyor.
            duzeltme = {"devredilen": [], "notlar": []}
            if self.cfg.get("visualization", {}).get("eksik_lob_duzelt", True):
                duzeltme = eksik_loblari_devret(totalseg_dir, lob_denetimi)
            lob_denetimi["duzeltme"] = duzeltme
            if duzeltme["notlar"]:
                lob_denetimi.setdefault("uyarilar", [])
                # Devredilen lobun kendi "beklenenden küçük" uyarısı artık
                # GEREKSİZ: düzeltme notu zaten sapmayı söylüyor ve eski metin
                # lob hâlâ varmış gibi okunuyordu ("Sol üst lob: ... 377 cm³").
                devredilen_etiketler = {d["etiket"] + ":"
                                        for d in duzeltme["devredilen"]}
                kalan = [u for u in lob_denetimi["uyarilar"]
                         if not any(u.startswith(e) for e in devredilen_etiketler)]
                # Düzeltme notları uyarıların BAŞINA eklenir: kullanıcının ilk
                # görmesi gereken şey modelde neyin değiştiği.
                lob_denetimi["uyarilar"] = duzeltme["notlar"] + kalan
                for not_ in duzeltme["notlar"]:
                    print(f"[LOB DÜZELTME] {not_}")
        except Exception as error:      # denetim asla sahne üretimini engellememeli
            print(f"Lob denetimi yapılamadı: {error}")
            lob_denetimi = {"loblar": [], "uyarilar": [], "taraf": None}

        try:
            structures_cfg, self.model = build_combined_scene(
                self.cfg, filepath, totalseg_dir, mesh_dir, self.device, self.model
            )
        finally:
            # Hata olsa da olmasa da GPU belleği bırakılmalı.
            self._release_gpu_memory("detaylı sahne")

        return {"structures_cfg": structures_cfg, "mesh_dir": mesh_dir,
                "lob_denetimi": lob_denetimi}

    def _release_gpu_memory(self, context: str = ""):
        """PyTorch'un ayırdığı GPU belleğini sürücüye geri verir.

        3B U-Net sliding-window çıkarımı çok sayıda büyük ara tensör üretiyor.
        PyTorch bunları kendi önbelleğinde (caching allocator) tutup sürücüye
        iade etmiyor. Ardından Three.js görüntüleyicisi AYNI GPU'dan bellek
        istediğinde yer kalmıyor ve arayüz kasıyordu -- ekran kartı resetlenince
        düzelmesinin sebebi buydu.
        """
        import gc

        gc.collect()
        if not torch.cuda.is_available():
            return

        try:
            before = torch.cuda.memory_reserved() / 1024 ** 2
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            after = torch.cuda.memory_reserved() / 1024 ** 2
            print(
                f"GPU belleği serbest bırakıldı ({context}): "
                f"{before:.0f} MB -> {after:.0f} MB"
            )
        except Exception as error:      # bellek temizliği asla akışı bozmamalı
            print(f"GPU belleği bırakılamadı: {error}")

    def _on_advanced_scene_done(self, result: dict):
        self._stop_busy()
        self._set_viewer_rendering(True)
        self._render_combined_scene(result["structures_cfg"], result["mesh_dir"])
        self._last_lobe_qc = result.get("lob_denetimi")
        self._uyar_lob_denetimi(self._last_lobe_qc)

        # Sahne oluşur oluşmaz .glb'yi de üret ki "3B Görünüm" sekmesi hazır olsun
        try:
            os.makedirs(SCENE_EXPORT_DIR, exist_ok=True)
            output_path = os.path.join(SCENE_EXPORT_DIR, SCENE_GLB_NAME)

            export_scene_as_gltf(self._last_scene_mesh_dir, self._last_scene_structures_cfg, output_path)
            self._scene_ready = True
            self._send_glb_to_viewer()

            self.status_label.setText(
                "Detaylı sahne yüklendi ve 3B görüntüleyiciye aktarıldı.\n"
                "Sol menüden '3B Görünüm' sekmesine geçebilirsiniz."
            )
        except Exception as e:
            # Dışa aktarım başarısız olsa bile PyVista sahnesi zaten gösterildi,
            # kullanıcının ana işini engellemeyelim, sadece bilgilendirelim.
            self.status_label.setText(f"Detaylı sahne yüklendi. (GLB dışa aktarımı başarısız: {e})")

        # 2B kesitleri de kendiliğinden doldur. Aynı görüntü için kullanıcının
        # ayrıca '2B Kesit Analizi' tuşuna basması gereksizdi; sahne hazırken
        # alt panelin boş durması da uygulamayı yarım gösteriyordu.
        kaynak = getattr(self, "_last_ct_filepath", None)
        if kaynak and os.path.isfile(kaynak):
            self._kesit_analizini_baslat(kaynak)

    def _uyar_lob_denetimi(self, sonuc):
        """Lob hacimleri beklenenden saparsa kullanıcıyı açıkça uyarır.

        Sessizce çizmek yerine uyarmak şart: pürüzsüz mesh, hatalı etiketi
        kendinden emin gösteriyor ve kullanıcıda yanlış güven yaratıyor.
        """
        if not sonuc or not sonuc.get("uyarilar"):
            return

        from src.analysis.lobe_qc import ozet_metni

        kutu = QMessageBox(self)
        kutu.setIcon(QMessageBox.Warning)
        kutu.setWindowTitle("Lob segmentasyonu güvenilir olmayabilir")
        kutu.setText("Lob hacimlerinde beklenmeyen sapma saptandı.")
        kutu.setInformativeText(ozet_metni(sonuc))
        kutu.exec_()

    def _on_advanced_scene_error(self, message: str):
        self._stop_busy()
        self._set_viewer_rendering(True)
        self._release_gpu_memory("analiz hatası")
        QMessageBox.critical(self, "Hata", f"Detaylı sahne oluşturulurken hata:\n{message}")

    def _render_combined_scene(self, structures_cfg, mesh_dir):
        self._last_scene_structures_cfg = structures_cfg
        self._last_scene_mesh_dir = mesh_dir

        self.structure_tree.clear()
        self.structure_opacity_labels.clear()
        self.structure_opacity_sliders.clear()
        self.structure_color_buttons.clear()
        self.structure_visibility_checks.clear()
        self.structure_group_checks = {}
        self.structure_group_sliders = {}

        # Yapıları kategoriye ayır; mesh'i üretilmemiş olanları atla.
        gruplanmis = {}
        for name, props in structures_cfg.items():
            if not os.path.exists(os.path.join(mesh_dir, f"{name}.stl")):
                continue
            gruplanmis.setdefault(self._yapi_grubu(name), []).append((name, props))

        for grup_anahtari, grup_basligi in self.YAPI_GRUPLARI:
            uyeler = gruplanmis.get(grup_anahtari)
            if not uyeler:
                continue

            grup_item = QTreeWidgetItem(self.structure_tree)
            # Açılma oku metne yazılıyor. Qt'nin kendi dal göstergesi koyu
            # temada görünmüyordu ve kullanıcı gruba nereye basıp açacağını
            # anlayamıyordu; ikon dosyası eklemek yerine ok karakteri
            # kullanılıyor ve genişleme sinyalinde güncelleniyor.
            grup_item.setData(0, Qt.UserRole, f"{grup_basligi}  ({len(uyeler)})")
            yazi = grup_item.font(0)
            yazi.setBold(True)
            grup_item.setFont(0, yazi)

            # Grup satırının kendi onay kutusu ve sürgüsü: altındaki her şeye
            # uygulanır. 27 satırı tek tek gezmek yerine kategori yönetimi.
            grup_kutu = QCheckBox()
            grup_kutu.setChecked(any(p.get("visible", True) for _, p in uyeler))
            grup_kutu.setToolTip("Bu gruptaki tüm yapıları aç / kapat")
            grup_kutu.stateChanged.connect(
                lambda s, g=grup_anahtari: self._grup_gorunurlugu(g, s == Qt.Checked))
            self.structure_tree.setItemWidget(grup_item, 1, self._ortala(grup_kutu))
            self.structure_group_checks[grup_anahtari] = grup_kutu

            grup_surgu = QSlider(Qt.Horizontal)
            grup_surgu.setRange(0, 100)
            grup_surgu.setValue(int(uyeler[0][1]["opacity"] * 100))
            grup_surgu.setToolTip("Bu gruptaki tüm yapıların saydamlığı")
            grup_surgu.valueChanged.connect(
                lambda v, g=grup_anahtari: self._grup_saydamligi(g, v))
            self.structure_tree.setItemWidget(grup_item, 2, grup_surgu)
            self.structure_group_sliders[grup_anahtari] = grup_surgu

            for name, props in uyeler:
                alt = QTreeWidgetItem(grup_item)
                alt.setText(0, yapi_gorunen_ad(name))

                kutu = QCheckBox()
                kutu.setChecked(bool(props.get("visible", True)))
                kutu.stateChanged.connect(
                    lambda state, n=name: self._toggle_structure(n, state))
                self.structure_visibility_checks[name] = kutu
                self.structure_tree.setItemWidget(alt, 1, self._ortala(kutu))

                sarmal = QWidget()
                yerlesim = QHBoxLayout(sarmal)
                yerlesim.setContentsMargins(2, 0, 2, 0)
                yerlesim.setSpacing(4)
                surgu = QSlider(Qt.Horizontal)
                surgu.setRange(0, 100)
                surgu.setValue(int(props["opacity"] * 100))
                etiket = QLabel(f"%{surgu.value()}")
                etiket.setMinimumWidth(30)
                surgu.valueChanged.connect(lambda v, n=name: self._set_structure_opacity(n, v))
                surgu.valueChanged.connect(lambda v, l=etiket: l.setText(f"%{v}"))
                yerlesim.addWidget(surgu, stretch=1)
                yerlesim.addWidget(etiket)
                self.structure_opacity_labels[name] = etiket
                self.structure_opacity_sliders[name] = surgu
                self.structure_tree.setItemWidget(alt, 2, sarmal)

                # Renk kutucugu: emoji yok, dugmenin KENDI arka plani renk
                # ornegi. Dar sutunda emoji + renk birlikte sikisiyordu.
                renk_btn = QPushButton("")
                renk_btn.setFixedSize(26, 20)
                renk_btn.setToolTip(f"{yapi_gorunen_ad(name)} rengini seç")
                renk_btn.clicked.connect(lambda _, n=name: self._pick_structure_color(n))
                self._set_structure_button_color(renk_btn, props["color"])
                self.structure_color_buttons[name] = renk_btn
                self.structure_tree.setItemWidget(alt, 3, renk_btn)

            # Segment grupları katlanmış başlar: 18 satır paneli boğuyordu.
            grup_item.setExpanded(not grup_anahtari.startswith("segment"))
            self._grup_okunu_guncelle(grup_item)

        self._update_measurements(mesh_dir)
        self._switch_page("structures")

    @staticmethod
    def _grup_okunu_guncelle(grup_item):
        """Grup başlığının önüne açık/kapalı okunu yazar."""
        baslik = grup_item.data(0, Qt.UserRole)
        if not baslik:
            return
        ok = "▾" if grup_item.isExpanded() else "▸"
        grup_item.setText(0, f"{ok}  {baslik}")

    def _agac_okunu_tazele(self, item):
        self._grup_okunu_guncelle(item)

    @staticmethod
    def _ortala(widget):
        """Onay kutusunu hücre içinde ortalar (ağaçta sola yapışıyordu)."""
        sarmal = QWidget()
        yerlesim = QHBoxLayout(sarmal)
        yerlesim.setContentsMargins(0, 0, 0, 0)
        yerlesim.setAlignment(Qt.AlignCenter)
        yerlesim.addWidget(widget)
        return sarmal

    def on_open_vr(self):
        """Sahneyi sistem tarayıcısında WebXR (VR) modunda açar.

        Uygulama içindeki QtWebEngine Chromium 83 tabanlı ve WebXR'ı
        desteklemiyor; bu yüzden VR ancak dış tarayıcıda mümkün. Sunucu zaten
        localhost:8766'da çalıştığından ek bir kurulum gerekmiyor.
        """
        if not getattr(self, "_scene_ready", False):
            QMessageBox.warning(self, "Uyarı", "Önce bir sahne oluşturmalısınız.")
            return

        import webbrowser

        self._start_viewer_server(VIEWER_DIR, port=8766)
        url = f"http://localhost:8766/index.html?model=model/{SCENE_GLB_NAME}&vr=1"
        webbrowser.open(url)

        QMessageBox.information(
            self, "VR Görünümü",
            "Sahne varsayılan tarayıcınızda açıldı.\n\n"
            "Sağ alttaki 'ENTER VR' düğmesine basın.\n\n"
            "Gereken: bilgisayara bağlı bir VR başlığı (Quest Link, SteamVR vb.) "
            "ve WebXR destekleyen bir tarayıcı (Chrome / Edge).\n\n"
            f"Adres: {url}"
        )

    MAX_CAPTURES = 6

    def on_capture_scene(self):
        """3B sahnenin o anki görünümünü yakalayıp rapor listesine ekler."""
        if not getattr(self, "_scene_ready", False):
            QMessageBox.warning(self, "Uyarı", "Önce bir sahne oluşturmalısınız.")
            return

        if len(self._captured_images) >= self.MAX_CAPTURES:
            QMessageBox.information(
                self, "Sınır",
                f"En fazla {self.MAX_CAPTURES} görüntü eklenebilir.\n"
                "Yeni görüntü için önce 'Temizle' deyin."
            )
            return

        # QWebEngineView.grab() WebGL sahnesinde boş dönebiliyor; görüntüyü
        # doğrudan canvas'tan (toDataURL) alıyoruz.
        self.viewer_webview.page().runJavaScript(
            "window.captureScene ? window.captureScene() : null",
            self._on_scene_captured,
        )

    def _on_scene_captured(self, data_url):
        if not data_url or not isinstance(data_url, str) or "," not in data_url:
            QMessageBox.warning(
                self, "Yakalanamadı",
                "Sahne görüntüsü alınamadı. Model yüklendiğinden emin olun."
            )
            return

        import base64

        raw = base64.b64decode(data_url.split(",", 1)[1])
        image = QImage()
        if not image.loadFromData(raw, "PNG") or image.isNull():
            QMessageBox.warning(self, "Yakalanamadı", "Görüntü çözümlenemedi.")
            return

        self._captured_images.append(image)
        self._update_capture_label()
        self.status_label.setText(
            f"Görüntü yakalandı ({len(self._captured_images)}). "
            "Modeli çevirip yeni açılardan da ekleyebilirsiniz."
        )

    def on_clear_captures(self):
        self._captured_images.clear()
        self._update_capture_label()

    def _update_capture_label(self):
        count = len(self._captured_images)
        self.capture_count_label.setText(f"{count} görüntü")
        self.clear_captures_btn.setEnabled(count > 0)

    def on_export_report(self):
        """Ölçümleri ve 3B sahne görüntüsünü tek bir PDF raporunda toplar."""
        if not getattr(self, "_last_scene_structures_cfg", None):
            QMessageBox.warning(
                self, "Uyarı",
                "Önce 'Detaylı Sahne Oluştur' ile bir sahne üretmelisiniz."
            )
            return

        case = os.path.splitext(os.path.basename(self._last_ct_filepath or "rapor"))[0]
        case = case.replace(".nii", "")
        suggested = os.path.join(
            BASE_DIR, "outputs", f"{case}_rapor_{datetime.now():%Y%m%d_%H%M}.pdf"
        )

        output_path, _ = QFileDialog.getSaveFileName(
            self, "Raporu Kaydet", suggested, "PDF Dosyaları (*.pdf)"
        )
        if not output_path:
            return

        try:
            from src.analysis.report import save_pdf

            save_pdf(
                output_path,
                self._last_ct_filepath,
                getattr(self, "_last_measurements", None),
                self._last_scene_structures_cfg,
                self._captured_images,
                getattr(self, "_last_lobe_qc", None),
            )
        except Exception as error:
            QMessageBox.critical(self, "Hata", f"Rapor oluşturulamadı:\n{error}")
            return

        QMessageBox.information(self, "Rapor hazır", f"Rapor kaydedildi:\n{output_path}")

    def _update_measurements(self, mesh_dir: str):
        """Tümör ölçümlerini hesaplayıp Yapılar panelinde gösterir.

        Ölçüm başarısız olsa bile sahne gösterimi engellenmemeli -- bu yüzden
        tüm hatalar yutulup panele bilgi mesajı yazılıyor.
        """
        self._last_measurements = None
        try:
            from src.analysis.measurements import measure_tumor, format_report_lines

            measurements = measure_tumor(mesh_dir)
        except Exception as error:
            self.measurement_label.setText(f"Ölçüm yapılamadı: {error}")
            return

        if measurements is None:
            self.measurement_label.setText("Bu görüntüde tümör tespit edilmedi.")
            return

        self._last_measurements = measurements
        rows = "".join(
            f"<tr><td style='color:#9aa6bb; padding-right:12px;'>{label}</td>"
            f"<td style='color:#ffffff; font-weight:600;'>{value}</td></tr>"
            for label, value in format_report_lines(measurements)
        )
        self.measurement_label.setText(f"<table cellspacing='3'>{rows}</table>")

    def _toggle_structure(self, name, state):
        self._run_in_viewer("setStructureVisible(%r, %s)" % (name, "true" if state else "false"))

    def _set_structure_opacity(self, name, value):
        self._run_in_viewer("setStructureOpacity(%r, %s)" % (name, value / 100))

    def _pick_structure_color(self, name):
        color = QColorDialog.getColor()
        if color.isValid():
            rgb = (color.redF(), color.greenF(), color.blueF())
            if hasattr(self, "_last_scene_structures_cfg") and name in self._last_scene_structures_cfg:
                self._last_scene_structures_cfg[name]["color"] = rgb
            if name in self.structure_color_buttons:
                self._set_structure_button_color(self.structure_color_buttons[name], rgb)
            self._run_in_viewer("setStructureColor(%r, %s, %s, %s)" % ((name,) + rgb))

    def _apply_clip_plane(self):
        """Kesit düzlemi ayarlarını görüntüleyiciye gönderir."""
        axis = self.clip_axis.currentData()
        self.clip_slider.setEnabled(axis != "none")
        self.clip_flip.setEnabled(axis != "none")
        self._run_in_viewer(
            "setClipPlane(%r, %s, %s)"
            % (axis, self.clip_slider.value() / 100,
               "true" if self.clip_flip.isChecked() else "false")
        )

    def _set_viewer_rendering(self, enabled: bool):
        """3B görünümün render döngüsünü açar/kapatır."""
        self._run_in_viewer(
            "setRenderingPaused(%s)" % ("false" if enabled else "true")
        )

    def _run_in_viewer(self, call: str):
        """Three.js görüntüleyicisinde bir yapı kontrolü çalıştırır.

        Görüntüleyici henüz açılmamış / sahne yüklenmemişse sessizce atlanır;
        sekmeye geçildiğinde _apply_structure_states_to_viewer() ile
        mevcut ayarların tamamı yeniden uygulanır.
        """
        if not hasattr(self, "viewer_webview"):
            return
        self.viewer_webview.page().runJavaScript(
            "if (window.%s) { window.%s; }" % (call.split("(", 1)[0], call)
        )

    def _apply_structure_states_to_viewer(self):
        """Yapılar sekmesindeki mevcut ayarları görüntüleyiciye topluca uygular.

        Sahne yeniden yüklendiğinde materyaller .glb'deki hâline döner; bu yüzden
        kullanıcının o ana kadar yaptığı değişiklikler tekrar uygulanmalı.
        """
        if not hasattr(self, "viewer_webview"):
            return

        for name, checkbox in self.structure_visibility_checks.items():
            self._run_in_viewer(
                "setStructureVisible(%r, %s)" % (name, "true" if checkbox.isChecked() else "false")
            )
        for name, slider in getattr(self, "structure_opacity_sliders", {}).items():
            self._run_in_viewer("setStructureOpacity(%r, %s)" % (name, slider.value() / 100))
        for name, props in getattr(self, "_last_scene_structures_cfg", {}).items():
            color = props.get("color")
            if color:
                self._run_in_viewer("setStructureColor(%r, %s, %s, %s)" % ((name,) + tuple(color[:3])))

        if hasattr(self, "clip_axis"):
            self._apply_clip_plane()


    def _start_viewer_server(self, directory: str, port: int = 8766):
        """Three.js görüntüleyicisini yerel HTTP üzerinden yayınlar.

        İki şeyi aynı origin'den servis eder:
          /...          -> threejs_viewer klasörü (index.html + vendor/)
          /model/<ad>   -> outputs/unity_export klasöründeki .glb dosyaları

        Aynı origin olduğu için ayrı bir CORS ayarına ve ikinci bir porta
        (eski 8765) gerek kalmıyor.
        """
        if getattr(self, "_viewer_server_thread", None) is not None:
            return

        scene_dir = SCENE_EXPORT_DIR

        class ViewerRequestHandler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=directory, **kwargs)

            def translate_path(self, path):
                clean = path.split("?", 1)[0].split("#", 1)[0]
                if clean.startswith("/model/"):
                    # Yalnızca dosya adına izin ver -- klasör dışına çıkılmasın.
                    name = os.path.basename(clean[len("/model/"):])
                    return os.path.join(scene_dir, name)
                return super().translate_path(path)

            def end_headers(self):
                # Sahne yeniden üretildiğinde tarayıcı eski .glb'yi göstermesin.
                self.send_header("Cache-Control", "no-store")
                super().end_headers()

            def log_message(self, *args):
                pass

        # ThreadingTCPServer şart: tarayıcı ES module'leri ve .glb'yi paralel
        # bağlantılarla çekiyor. Tek iş parçacıklı TCPServer'da istekler
        # kuyruğa girip zaman aşımına uğruyor ve sayfa boş kalıyor.
        class ThreadedViewerServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

            def handle_error(self, request, client_address):
                # Tarayıcı sayfa değiştirince bağlantıyı yarıda keser; bu
                # normaldir, konsolu traceback ile doldurmasın.
                if not isinstance(sys.exc_info()[1], (ConnectionError, BrokenPipeError)):
                    super().handle_error(request, client_address)

        server_class = ThreadedViewerServer
        try:
            httpd = server_class(("localhost", port), ViewerRequestHandler)
        except OSError as error:
            if error.winerror != 10048 or not self._is_local_server_ready(port, "/index.html"):
                raise
            print(f"Görüntüleyici sunucusu zaten çalışıyor: http://localhost:{port}/")
            self._viewer_server_thread = False
            return

        def serve():
            httpd.serve_forever()

        self._viewer_httpd = httpd
        self._viewer_server_thread = threading.Thread(target=serve, daemon=True)
        self._viewer_server_thread.start()
        print(f"3B görüntüleyici sunucusu başladı: http://localhost:{port}/")

    @staticmethod
    def _is_local_server_ready(port: int, path: str) -> bool:
        try:
            with urllib.request.urlopen(f"http://localhost:{port}{path}", timeout=2) as response:
                return response.status == 200
        except (OSError, urllib.error.URLError):
            return False

    def _send_glb_to_viewer(self):
        """Yeni üretilen sahneyi açık olan görüntüleyiciye yükletir."""
        if not hasattr(self, "viewer_webview"):
            return
        if not os.path.exists(os.path.join(SCENE_EXPORT_DIR, SCENE_GLB_NAME)):
            return

        # Sayfa henüz yüklenmemişse önce onu yükle; yükleme bitince
        # _on_viewer_load_finished zaten sahneyi gönderecek.
        if not self._viewer_load_started:
            self._ensure_viewer_loaded()
            return

        self._start_viewer_server(VIEWER_DIR, port=8766)
        script = "if (window.loadScene) { window.loadScene(%r); }" % ("model/" + SCENE_GLB_NAME)
        self.viewer_webview.page().runJavaScript(script)


    def _kesit_analizini_baslat(self, filepath: str):
        """2B kesit analizini başlatır (dosya seçimi olmadan).

        Hem '2B Kesit Analizi' tuşu hem de detaylı sahne tamamlandığında
        otomatik olarak buradan geçilir -- kullanıcının aynı görüntü için
        ikinci kez tuşa basması gerekmesin diye.
        """
        self._set_viewer_rendering(False)   # GPU'yu analize birak
        self._start_busy("2B kesit analizi yapılıyor...")

        self.slice_worker = Worker(predict_with_probability, self.cfg, filepath,
                                   self.device, self.model)
        self.slice_worker.finished.connect(lambda r: self._on_slices_done(r, filepath))
        self.slice_worker.error.connect(self._on_slices_error)
        self.slice_worker.start()

    def _on_slices_done(self, result, filepath):
        self._stop_busy()
        self._set_viewer_rendering(True)
        self._release_gpu_memory("2B kesit analizi")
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
        self._set_viewer_rendering(True)
        self._release_gpu_memory("2B kesit analizi (hata)")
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
            f"Axial ({axial_idx + 1}/{d})",
            self.slice_rotation["axial"],
            self.slice_zoom["axial"],
        )
        self.slice_panels["coronal"].render(
            self.slice_image[:, coronal_idx, :],
            self.slice_prob[:, coronal_idx, :],
            f"Coronal ({coronal_idx + 1}/{h})",
            self.slice_rotation["coronal"],
            self.slice_zoom["coronal"],
        )
        self.slice_panels["sagittal"].render(
            self.slice_image[:, :, sagittal_idx],
            self.slice_prob[:, :, sagittal_idx],
            f"Sagittal ({sagittal_idx + 1}/{w})",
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
        self._expand_return_page = self.slice_view_stack.currentIndex()

        panel.expand_btn.setVisible(False)  # başlıktaki "Geri" butonu zaten var
        panel.setParent(None)               # splitter'dan koparıyoruz, İÇİNDEKİ VERİ SİLİNMİYOR
        self.single_panel_host_layout.addWidget(panel)
        self.single_panel_title.setText(view_name.capitalize())

        self.slice_view_stack.setCurrentIndex(1)
        panel.canvas.draw_idle()

    def _restore_expanded_panel(self):
        if self._expanded_panel is None:
            self.slice_view_stack.setCurrentIndex(0)
            return

        view_name = self._expanded_panel
        panel = self.slice_panels[view_name]

        panel.setParent(None)
        self.slice_splitter.insertWidget(self._expanded_index, panel)
        panel.expand_btn.setVisible(True)

        return_page = self._expand_return_page if self._expand_return_page is not None else 0
        self._expanded_panel = None
        self._expanded_index = None
        self._expand_return_page = None

        self.slice_view_stack.setCurrentIndex(return_page)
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

QFrame#sideNav {
    background-color: #10151d;
    border: 1px solid #2a3140;
    border-radius: 14px;
}

QFrame#contentShell {
    background-color: #10151d;
    border: 1px solid #2a3140;
    border-radius: 14px;
}

QLabel#navTitle {
    color: #f4f7fb;
    font-size: 17px;
    font-weight: 700;
}

QLabel#navSubtitle {
    color: #8f99aa;
    font-size: 11px;
    margin-bottom: 6px;
}

QFrame#sideNav QPushButton {
    text-align: left;
    padding: 10px 12px;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 10px;
    background-color: transparent;
    color: #b9c5d8;
}

QFrame#sideNav QPushButton:hover {
    background-color: #1a2638;
    border-left: 3px solid #4a6bb0;
}

QFrame#sideNav QPushButton:checked {
    background-color: #1f2f47;
    border: 1px solid #375889;
    border-left: 3px solid #72a8ff;
    color: #f4f7fb;
    font-weight: 700;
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

QTableWidget {
    background-color: #141a24;
    alternate-background-color: #1a2331;
    border: 1px solid #2a3140;
    border-radius: 10px;
    gridline-color: #273346;
}

QHeaderView::section {
    background-color: #1c293d;
    color: #dbe5f2;
    border: none;
    border-right: 1px solid #273346;
    padding: 8px;
    font-weight: 600;
}

/* Yapilar agaci. Stil sayfasinda YALNIZCA QTableWidget tanimliydi; agaca
   gecince QTreeWidget Qt'nin varsayilan ACIK paletini kullandi ve alternatif
   satirlar beyaz seritler halinde goruntulendi -- koyu temada yazilar
   okunmuyordu. */
QTreeWidget {
    background-color: #141a24;
    border: 1px solid #2a3140;
    border-radius: 10px;
    color: #dbe5f2;
    outline: none;
}
QTreeWidget::item {
    padding: 3px 2px;
    border: none;
    color: #dbe5f2;
}
QTreeWidget::item:hover,
QTreeWidget::item:selected {
    background: transparent;
    color: #ffffff;
}
QTreeView::branch {
    background: transparent;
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

/* ==========================================================================
   Dock paneli mimarisi (sürüklenebilir / yüzen paneller)
   ========================================================================== */

QMainWindow::separator {
    background: #10141b;
    width: 6px;
    height: 6px;
}
QMainWindow::separator:hover {
    background: #3d6fd4;
}

QDockWidget {
    color: #e6e9ef;
}

QDockWidget::title {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #212836, stop:1 #1a202b);
    border: 1px solid #2a3140;
    border-bottom: 2px solid #3d6fd4;
    border-radius: 8px 8px 0 0;
    padding: 8px 12px;
    text-align: left;
    font-weight: 600;
    font-size: 13px;
}

QDockWidget::close-button, QDockWidget::float-button {
    border: none;
    background: transparent;
    padding: 2px;
    icon-size: 12px;
}
QDockWidget::close-button:hover, QDockWidget::float-button:hover {
    background: #3d6fd4;
    border-radius: 4px;
}

/* Sekmeli hale getirilmiş panellerin sekmeleri */
QTabBar::tab {
    background: #1a202b;
    color: #9aa6bb;
    border: 1px solid #2a3140;
    border-bottom: none;
    border-radius: 8px 8px 0 0;
    padding: 8px 18px;
    margin-right: 2px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #262f40;
    color: #ffffff;
    border-bottom: 2px solid #3d6fd4;
}
QTabBar::tab:hover:!selected {
    background: #222a38;
    color: #d7dEEA;
}

/* ==========================================================================
   Üst araç çubuğu
   ========================================================================== */

QToolBar#mainToolBar {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                stop:0 #1b2230, stop:1 #151a23);
    border: none;
    border-bottom: 1px solid #2a3140;
    padding: 6px 10px;
    spacing: 6px;
}

QToolBar#mainToolBar QToolButton {
    background: transparent;
    color: #c7d1e0;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}
QToolBar#mainToolBar QToolButton:hover {
    background: #262f40;
    border: 1px solid #3d6fd4;
    color: #ffffff;
}
QToolBar#mainToolBar QToolButton:pressed {
    background: #3d6fd4;
}

QToolBar::separator {
    background: #2a3140;
    width: 1px;
    margin: 4px 8px;
}

QLabel#appTitle {
    font-size: 16px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: 0.5px;
}

QLabel#navSubtitle {
    color: #6b7688;
    font-size: 11px;
}

QMenu {
    background: #1a202b;
    border: 1px solid #2a3140;
    border-radius: 8px;
    padding: 6px;
}
QMenu::item {
    padding: 7px 24px 7px 12px;
    border-radius: 5px;
}
QMenu::item:selected {
    background: #3d6fd4;
    color: #ffffff;
}
"""


def _load_app_icon():
    """Uygulama simgesini yükler.

    .ico içindeki tüm boyutlara ek olarak yüksek çözünürlüklü PNG'yi de
    ekliyoruz: Windows görev çubuğu ölçeklemeye göre farklı boyut istiyor ve
    yalnızca .ico verildiğinde bazı DPI ayarlarında bulanık/eksik kalabiliyor.
    """
    icon = QIcon()
    added = False
    if os.path.exists(ICON_PATH):
        icon.addFile(ICON_PATH)
        added = True
    for path in (os.path.join(ASSETS_DIR, "vola_icon.png"), LOGO_MARK_PATH):
        if os.path.exists(path):
            icon.addFile(path)
            added = True
    return icon if added else None


def main():
    config_path = os.path.join(BASE_DIR, "configs", "config.yaml")
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Normalize project paths for packaged execution from arbitrary cwd.
    for key, value in cfg.get("paths", {}).items():
        if isinstance(value, str) and not os.path.isabs(value):
            cfg["paths"][key] = os.path.join(BASE_DIR, value)

    # Görev çubuğu kimliği QApplication'dan ÖNCE ayarlanmalı. Sonra ayarlanırsa
    # Windows süreci hâlâ "python.exe" ile aynı grupta sayıp onun simgesini
    # gösteriyor. Bu çağrı, herhangi bir pencere oluşmadan önce yapılmalı.
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VOLA.LungAnalysis.1")
        except Exception as error:
            print(f"AppUserModelID ayarlanamadı: {error}")

    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    app.setApplicationDisplayName(APP_TITLE)

    icon = _load_app_icon()
    if icon is not None:
        app.setWindowIcon(icon)

    app.setStyleSheet(DARK_STYLESHEET)
    window = LungViewerApp(cfg)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()