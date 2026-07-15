"""
predict_number_gui.py
------------------------
A clean, minimal, light-themed PyQt5 GUI. Instead of progress bars,
confidence for each digit is shown as a small card in a 5x2 grid.
The winning card is highlighted with a bold border and filled color.

How to run:
    python predict_number_gui.py
"""

import sys
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QGridLayout, QFrame
)
from PyQt5.QtGui import QPainter, QPen, QImage, QColor
from PyQt5.QtCore import Qt, QPoint
from tensorflow.keras.models import load_model


MODEL_PATH = "mnist_model.h5"
CANVAS_SIZE = 260

# --- Dark gray palette (no bright whites) ---
BG_COLOR = "#3a3d46"
CARD_COLOR = "#4a4e59"
BORDER_COLOR = "#5c606c"
TEXT_COLOR = "#e5e7ec"
MUTED_TEXT = "#a9adba"
ACCENT = "#5b8cff"        # bright blue, still readable on dark gray
WIN_BG = "#5b8cff"
WIN_TEXT = "#e5e7ec"


class DrawingCanvas(QWidget):
    """The black canvas where the user draws a digit with the mouse."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(CANVAS_SIZE, CANVAS_SIZE)
        self.image = QImage(CANVAS_SIZE, CANVAS_SIZE, QImage.Format_RGB32)
        self.image.fill(Qt.black)
        self.lastPoint = QPoint()
        self.drawing = False

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = True
            self.lastPoint = event.pos()

    def mouseMoveEvent(self, event):
        if (event.buttons() & Qt.LeftButton) and self.drawing:
            painter = QPainter(self.image)
            pen = QPen(Qt.white, 18, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawLine(self.lastPoint, event.pos())
            self.lastPoint = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = False

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(self.rect(), self.image)

    def clear(self):
        self.image.fill(Qt.black)
        self.update()

    def get_image_array(self):
        """
        Converts the drawing to a (1, 28, 28, 1) numpy array ready
        for the model: resize to 28x28, grayscale, normalize to [0, 1].
        """
        small_img = self.image.scaled(28, 28, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        buffer = small_img.convertToFormat(QImage.Format_Grayscale8)

        width, height = buffer.width(), buffer.height()
        arr = np.zeros((height, width), dtype=np.float32)
        for y in range(height):
            for x in range(width):
                gray = QColor(buffer.pixel(x, y)).value()
                arr[y, x] = gray / 255.0

        arr = arr.reshape(1, 28, 28, 1)
        return arr


class DigitCard(QFrame):
    """A small square card showing one digit and its confidence."""

    def __init__(self, digit):
        super().__init__()
        self.digit = digit
        self.setFixedSize(64, 64)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 6, 4, 6)
        layout.setSpacing(2)

        self.digit_label = QLabel(str(digit))
        self.digit_label.setAlignment(Qt.AlignCenter)
        self.digit_label.setStyleSheet(f"font-size: 18px; font-weight: 800; color: {TEXT_COLOR};")

        self.percent_label = QLabel("0.0%")
        self.percent_label.setAlignment(Qt.AlignCenter)
        self.percent_label.setStyleSheet(f"font-size: 11px; color: {MUTED_TEXT};")

        layout.addWidget(self.digit_label)
        layout.addWidget(self.percent_label)

        self.set_state(0.0, is_winner=False)

    def set_state(self, confidence, is_winner):
        self.percent_label.setText(f"{confidence:.1f}%")

        if is_winner:
            self.setStyleSheet(f"""
                background-color: {WIN_BG};
                border-radius: 14px;
                border: 2px solid {WIN_BG};
            """)
            self.digit_label.setStyleSheet(f"font-size: 18px; font-weight: 800; color: {WIN_TEXT};")
            self.percent_label.setStyleSheet(f"font-size: 11px; color: {WIN_TEXT};")
        else:
            self.setStyleSheet(f"""
                background-color: {CARD_COLOR};
                border-radius: 14px;
                border: 1px solid {BORDER_COLOR};
            """)
            self.digit_label.setStyleSheet(f"font-size: 18px; font-weight: 800; color: {TEXT_COLOR};")
            self.percent_label.setStyleSheet(f"font-size: 11px; color: {MUTED_TEXT};")


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Predict Number")
        self.setStyleSheet(f"background-color: {BG_COLOR}; color: {TEXT_COLOR};")

        # Load the trained model
        try:
            self.model = load_model(MODEL_PATH)
        except Exception as e:
            self.model = None
            print(f"Could not load model: {e}")

        self.cards = []
        self.init_ui()

    def init_ui(self):
        outer = QHBoxLayout()
        outer.setContentsMargins(30, 26, 30, 26)
        outer.setSpacing(28)

        # ---------- Left: drawing ----------
        left_layout = QVBoxLayout()
        left_layout.setSpacing(12)

        title = QLabel("Predict Number")
        title.setStyleSheet(f"color: {TEXT_COLOR}; font-size: 22px; font-weight: 800;")
        left_layout.addWidget(title)

        draw_title = QLabel("Draw a Digit")
        draw_title.setStyleSheet(f"color: {ACCENT}; font-size: 13px; font-weight: 700;")
        left_layout.addWidget(draw_title)

        canvas_frame = QFrame()
        canvas_frame.setStyleSheet(f"background-color: {CARD_COLOR}; border-radius: 16px; border: 1px solid {BORDER_COLOR};")
        canvas_frame_layout = QVBoxLayout(canvas_frame)
        canvas_frame_layout.setContentsMargins(12, 12, 12, 12)

        self.canvas = DrawingCanvas()
        self.canvas.setStyleSheet("border-radius: 10px; background-color: black;")
        canvas_frame_layout.addWidget(self.canvas)
        left_layout.addWidget(canvas_frame)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.clear_btn = QPushButton("Clear Canvas")
        self.clear_btn.setCursor(Qt.PointingHandCursor)
        self.clear_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {CARD_COLOR}; color: {TEXT_COLOR};
                border: 1px solid {BORDER_COLOR}; border-radius: 10px;
                padding: 9px; font-weight: 600;
            }}
            QPushButton:hover {{ background-color: #565a66; }}
        """)
        self.clear_btn.clicked.connect(self.on_clear)

        self.predict_btn = QPushButton("Predict Digit")
        self.predict_btn.setCursor(Qt.PointingHandCursor)
        self.predict_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {ACCENT}; color: {WIN_TEXT};
                border: none; border-radius: 10px;
                padding: 9px; font-weight: 700;
            }}
            QPushButton:hover {{ background-color: #4c86ff; }}
        """)
        self.predict_btn.clicked.connect(self.predict_digit)

        btn_row.addWidget(self.clear_btn)
        btn_row.addWidget(self.predict_btn)
        left_layout.addLayout(btn_row)

        outer.addLayout(left_layout)

        # ---------- Right: grid of digit cards ----------
        right_layout = QVBoxLayout()
        right_layout.setSpacing(12)

        conf_title = QLabel("Prediction Confidence")
        conf_title.setStyleSheet(f"color: {ACCENT}; font-size: 13px; font-weight: 700;")
        right_layout.addWidget(conf_title)

        grid = QGridLayout()
        grid.setSpacing(10)

        for digit in range(10):
            card = DigitCard(digit)
            row, col = divmod(digit, 5)
            grid.addWidget(card, row, col)
            self.cards.append(card)

        right_layout.addLayout(grid)
        right_layout.addStretch()

        outer.addLayout(right_layout)

        self.setLayout(outer)

    def on_clear(self):
        self.canvas.clear()
        for card in self.cards:
            card.set_state(0.0, is_winner=False)

    def predict_digit(self):
        if self.model is None:
            print("Model not loaded. Run train_model.py first.")
            return

        img_array = self.canvas.get_image_array()
        predictions = self.model.predict(img_array, verbose=0)[0]
        best_digit = int(np.argmax(predictions))

        for digit in range(10):
            confidence = float(predictions[digit]) * 100
            self.cards[digit].set_state(confidence, is_winner=(digit == best_digit))


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(620, 380)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()