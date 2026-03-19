import sys
import os
import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

# ----------------------------------
# Utility: Convert CV to QImage
# ----------------------------------
def cv_to_qimage(img):
    if img is None:
        return QtGui.QImage()
    if img.ndim == 2:
        h, w = img.shape
        return QtGui.QImage(img.data, w, h, img.strides[0],
                            QtGui.QImage.Format_Grayscale8).copy()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    return QtGui.QImage(rgb.data, w, h, rgb.strides[0],
                        QtGui.QImage.Format_RGB888).copy()

class SyncedGraphicsView(QtWidgets.QGraphicsView):
    viewChanged = QtCore.pyqtSignal()

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)

    def wheelEvent(self, event):
        before = self.mapToScene(event.pos())
        scale_factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(scale_factor, scale_factor)
        after = self.mapToScene(event.pos())
        delta = after - before
        self.translate(delta.x(), delta.y())
        self.viewChanged.emit()

# ----------------------------------
# Main Window
# ----------------------------------
class UniversalThresholder(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Advanced Colorspace Thresholding Tool")
        self.resize(1600, 950)

        self.image_bgr = None
        self.active_image = None
        self.current_mask = None

        # Colorspace definitions: Name -> (Conversion Code, Label1, Label2, Label3)
        self.colorspaces = {
            "BGR": (None, "Blue", "Green", "Red"),
            "HSV": (cv2.COLOR_BGR2HSV, "Hue", "Saturation", "Value"),
            "HLS": (cv2.COLOR_BGR2HLS, "Hue", "Lightness", "Saturation"),
            "Lab": (cv2.COLOR_BGR2Lab, "L (Lightness)", "a (Green-Red)", "b (Blue-Yellow)"),
            "YCrCb": (cv2.COLOR_BGR2YCrCb, "Y (Luma)", "Cr (Red-Diff)", "Cb (Blue-Diff)")
        }

        self.init_ui()
        self.refresh_slider_labels() # Initial call to set names immediately

    def init_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)

        # --- Top Control Bar ---
        controls = QtWidgets.QGroupBox("Settings")
        ctrl_layout = QtWidgets.QHBoxLayout(controls)
        
        self.btn_open = QtWidgets.QPushButton("Open Image")
        self.btn_save = QtWidgets.QPushButton("Save Mask & Values")
        self.btn_save.setEnabled(False)
        self.btn_save.setMinimumHeight(40)
        
        self.combo_cs = QtWidgets.QComboBox()
        self.combo_cs.addItems(self.colorspaces.keys())
        
        self.cb_overlay = QtWidgets.QCheckBox("Overlay Mask")
        self.cb_overlay.setChecked(True)

        ctrl_layout.addWidget(self.btn_open)
        ctrl_layout.addWidget(QtWidgets.QLabel("Colorspace:"))
        ctrl_layout.addWidget(self.combo_cs)
        ctrl_layout.addWidget(self.cb_overlay)
        ctrl_layout.addStretch()
        ctrl_layout.addWidget(self.btn_save)
        
        main_layout.addWidget(controls)

        # --- Dynamic Sliders Area ---
        slider_group = QtWidgets.QGroupBox("Threshold Ranges")
        self.slider_layout = QtWidgets.QHBoxLayout(slider_group)
        
        self.sliders = []
        for i in range(3):
            self.sliders.append(self.create_slider_pair(self.slider_layout, f"Ch{i+1}"))
        
        main_layout.addWidget(slider_group)

        # --- Main Viewport ---
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        main_layout.addWidget(splitter, 1)

        self.scene_left = QtWidgets.QGraphicsScene()
        self.view_left = SyncedGraphicsView(self.scene_left)
        self.pix_left = QtWidgets.QGraphicsPixmapItem()
        self.pix_overlay = QtWidgets.QGraphicsPixmapItem()
        self.pix_overlay.setOpacity(0.5)
        self.scene_left.addItem(self.pix_left)
        self.scene_left.addItem(self.pix_overlay)

        self.scene_right = QtWidgets.QGraphicsScene()
        self.view_right = SyncedGraphicsView(self.scene_right)
        self.pix_mask = QtWidgets.QGraphicsPixmapItem()
        self.scene_right.addItem(self.pix_mask)

        splitter.addWidget(self.view_left)
        splitter.addWidget(self.view_right)

        # --- Connections ---
        self.btn_open.clicked.connect(self.open_image)
        self.btn_save.clicked.connect(self.save_data)
        self.combo_cs.currentIndexChanged.connect(self.update_colorspace)
        self.view_left.viewChanged.connect(self.sync_views)
        self.cb_overlay.toggled.connect(self.update_mask)

    def create_slider_pair(self, layout, name):
        container = QtWidgets.QVBoxLayout()
        frame = QtWidgets.QFrame()
        frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        f_layout = QtWidgets.QVBoxLayout(frame)
        
        lbl_min = QtWidgets.QLabel(f"{name} Min: 0")
        lbl_min.setStyleSheet("font-weight: bold; font-size: 13px;")
        s_min = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        s_min.setRange(0, 255)
        
        lbl_max = QtWidgets.QLabel(f"{name} Max: 255")
        lbl_max.setStyleSheet("font-weight: bold; font-size: 13px;")
        s_max = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        s_max.setRange(0, 255)
        s_max.setValue(255)

        # Use partial-like lambda to ensure name update works
        s_min.valueChanged.connect(lambda v: self.on_slider_change(v, lbl_min, "Min"))
        s_max.valueChanged.connect(lambda v: self.on_slider_change(v, lbl_max, "Max"))

        f_layout.addWidget(lbl_min)
        f_layout.addWidget(s_min)
        f_layout.addWidget(lbl_max)
        f_layout.addWidget(s_max)
        layout.addWidget(frame)
        
        lbl_min.setProperty("base_name", name)
        lbl_max.setProperty("base_name", name)
        
        return {"min": s_min, "max": s_max, "lbl_min": lbl_min, "lbl_max": lbl_max}

    def on_slider_change(self, value, label, suffix):
        base = label.property("base_name")
        label.setText(f"{base} {suffix}: {value}")
        self.update_mask()

    def refresh_slider_labels(self):
        cs_name = self.combo_cs.currentText()
        _, l1, l2, l3 = self.colorspaces[cs_name]
        names = [l1, l2, l3]
        
        for i, name in enumerate(names):
            # Explicitly update the stored property
            self.sliders[i]["lbl_min"].setProperty("base_name", name)
            self.sliders[i]["lbl_max"].setProperty("base_name", name)
            
            # Manually trigger text update
            min_v = self.sliders[i]["min"].value()
            max_v = self.sliders[i]["max"].value()
            self.sliders[i]["lbl_min"].setText(f"{name} Min: {min_v}")
            self.sliders[i]["lbl_max"].setText(f"{name} Max: {max_v}")

    def open_image(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)")
        if path:
            self.image_bgr = cv2.imread(path)
            self.update_colorspace()
            self.pix_left.setPixmap(QtGui.QPixmap.fromImage(cv_to_qimage(self.image_bgr)))
            self.btn_save.setEnabled(True)

    def update_colorspace(self):
        self.refresh_slider_labels()
        if self.image_bgr is None: return
        
        cs_name = self.combo_cs.currentText()
        conv_code = self.colorspaces[cs_name][0]
        
        if conv_code is None:
            self.active_image = self.image_bgr.copy()
        else:
            self.active_image = cv2.cvtColor(self.image_bgr, conv_code)
        
        self.update_mask()

    def update_mask(self):
        if self.active_image is None: return

        lower = np.array([self.sliders[i]["min"].value() for i in range(3)])
        upper = np.array([self.sliders[i]["max"].value() for i in range(3)])

        self.current_mask = cv2.inRange(self.active_image, lower, upper)
        self.pix_mask.setPixmap(QtGui.QPixmap.fromImage(cv_to_qimage(self.current_mask)))

        if self.cb_overlay.isChecked():
            overlay = np.zeros((*self.current_mask.shape, 4), dtype=np.uint8)
            overlay[self.current_mask > 0] = [255, 0, 0, 150] # Blue tint
            self.pix_overlay.setPixmap(QtGui.QPixmap.fromImage(
                QtGui.QImage(overlay.data, overlay.shape[1], overlay.shape[0], QtGui.QImage.Format_ARGB32).copy()
            ))
            self.pix_overlay.setVisible(True)
        else:
            self.pix_overlay.setVisible(False)

    def save_data(self):
        if self.current_mask is None: return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Save Directory")
        if folder:
            cv2.imwrite(os.path.join(folder, "mask.png"), self.current_mask)
            with open(os.path.join(folder, "thresholds.txt"), "w") as f:
                f.write(f"Colorspace: {self.combo_cs.currentText()}\n")
                for i in range(3):
                    name = self.sliders[i]["lbl_min"].property("base_name")
                    f.write(f"{name}: [{self.sliders[i]['min'].value()}, {self.sliders[i]['max'].value()}]\n")
            QtWidgets.QMessageBox.information(self, "Saved", "Files saved successfully.")

    def sync_views(self):
        self.view_right.setTransform(self.view_left.transform())
        self.view_right.centerOn(self.view_left.mapToScene(self.view_left.viewport().rect().center()))

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = UniversalThresholder()
    window.show()
    sys.exit(app.exec_())