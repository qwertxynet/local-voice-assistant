"""Opt-in local camera calibration and facial-input preview."""
from __future__ import annotations

import base64
from collections import deque
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QGridLayout,
                               QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout)

from ..accessibility.face_input import DwellSelector, FacialGestures, GazeCalibration
from ..config import data_dir

TARGETS = ((0, (1/6, 1/6)), (2, (5/6, 1/6)), (4, (.5, .5)),
           (6, (1/6, 5/6)), (8, (5/6, 5/6)))
CELL_NAMES = ('Top left', 'Top', 'Top right', 'Left', 'Center', 'Right',
              'Bottom left', 'Bottom', 'Bottom right')


class FaceInputDialog(QDialog):
    """A preview grid; no system-wide pointer or clicks are generated."""

    action = Signal(str)  # emitted only for explicitly enabled wake/stop

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Facial input and gaze — preview')
        self.resize(950, 640)
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(self._drain_stderr)
        self.process.errorOccurred.connect(self._process_error)
        self.process.finished.connect(self._finished)
        self._buffer = bytearray()
        self._last_error = ""
        self._last_frame = 0.
        self._face_visible = None
        self._recent = deque(maxlen=12)
        self.calibration = GazeCalibration()
        self.calibrating = False
        self.calibration_index = 0
        self.current_target = None
        self.selector = DwellSelector()
        self.gestures = FacialGestures()
        self._make_ui()
        self._watchdog = QTimer(self)
        self._watchdog.setInterval(250)
        self._watchdog.timeout.connect(self._check_frame_timeout)
        self._watchdog.start()

    def _make_ui(self):
        root = QVBoxLayout(self)
        intro = QLabel('Camera stays off until Start camera. Frames are processed locally and not saved. '
                       'Gaze selection is limited to this preview grid.')
        intro.setWordWrap(True)
        root.addWidget(intro)
        row = QHBoxLayout()
        row.addWidget(QLabel('Camera'))
        self.camera = QSpinBox(); self.camera.setRange(0, 9); self.camera.setAccessibleName('Camera number')
        row.addWidget(self.camera)
        row.addWidget(QLabel('Tracking'))
        self.mode = QComboBox(); self.mode.addItem('Iris', 'gaze'); self.mode.addItem('Head movement', 'head')
        self.mode.currentIndexChanged.connect(self._reset_calibration)
        row.addWidget(self.mode)
        row.addWidget(QLabel('Dwell'))
        self.dwell = QDoubleSpinBox(); self.dwell.setRange(.5, 1.5); self.dwell.setSingleStep(.1)
        self.dwell.setDecimals(1); self.dwell.setSuffix(' s'); self.dwell.setValue(1.)
        self.dwell.valueChanged.connect(self._dwell_changed)
        row.addWidget(self.dwell)
        row.addWidget(QLabel('Gesture sensitivity'))
        self.threshold = QDoubleSpinBox(); self.threshold.setRange(.35, .95); self.threshold.setSingleStep(.05)
        self.threshold.setValue(.65); self.threshold.valueChanged.connect(self._threshold_changed)
        row.addWidget(self.threshold)
        self.camera_btn = QPushButton('Start camera'); self.camera_btn.clicked.connect(self._toggle_camera)
        row.addWidget(self.camera_btn); root.addLayout(row)
        body = QHBoxLayout()
        self.preview = QLabel('Camera off'); self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(320, 240); self.preview.setStyleSheet('background:#161a1e; color:white;')
        self.preview.setAccessibleName('Camera preview')
        body.addWidget(self.preview, 1)
        grid = QGridLayout(); self.cells = []
        for i, name in enumerate(CELL_NAMES):
            button = QPushButton(name); button.setMinimumSize(100, 85)
            button.clicked.connect(lambda _checked=False, n=i: self._select(n, 'button'))
            grid.addWidget(button, i // 3, i % 3); self.cells.append(button)
        body.addLayout(grid, 1); root.addLayout(body, 1)
        calibration_row = QHBoxLayout()
        self.calibrate = QPushButton('Calibrate gaze'); self.calibrate.clicked.connect(self._begin_calibration)
        self.capture = QPushButton('Capture target (Space)'); self.capture.clicked.connect(self._capture_point)
        self.capture.setEnabled(False)
        calibration_row.addWidget(self.calibrate); calibration_row.addWidget(self.capture)
        shortcut = QShortcut(QKeySequence('Space'), self); shortcut.activated.connect(self._capture_point)
        self._shortcut = shortcut
        root.addLayout(calibration_row)
        self.arm = QCheckBox('Allow facial gestures to start listening or stop the assistant')
        self.arm.setToolTip('Brow raise starts listening; holding your mouth open stops speech or a reply. '
                            'Turn this off to use preview only.')
        root.addWidget(self.arm)
        self.instructions = QLabel('Double blink: select the highlighted preview cell. '
                                   'Brow raise: wake. Mouth open: stop. Wake and stop are off until enabled above.')
        self.instructions.setWordWrap(True); root.addWidget(self.instructions)
        self.status = QLabel('Camera off.'); self.status.setWordWrap(True); root.addWidget(self.status)
        self.event_label = QLabel('Events: none'); self.event_label.setWordWrap(True); root.addWidget(self.event_label)
        close = QPushButton('Close'); close.clicked.connect(self.close); root.addWidget(close, alignment=Qt.AlignRight)
        self._paint_grid()

    def _toggle_camera(self):
        if self.process.state() != QProcess.NotRunning:
            self._stop_camera(); return
        home = data_dir()
        python = home / 'face-input-venv' / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
        model = home / 'models' / 'face-input' / 'face_landmarker.task'
        if not python.exists() or not model.exists():
            self.status.setText('Camera support is not installed. Install the optional face-input environment and model first.')
            return
        self._buffer.clear(); self._last_error = ""; self._face_visible = None; self._reset_tracking(); self._reset_calibration()
        env = QProcessEnvironment.systemEnvironment()
        src = str(Path(__file__).resolve().parents[2])
        env.insert('PYTHONPATH', src + (os.pathsep + env.value('PYTHONPATH') if env.value('PYTHONPATH') else ''))
        env.insert('PYTHONUNBUFFERED', '1')
        env.insert('MPLCONFIGDIR', str(home / 'face-input-cache'))
        self.process.setProcessEnvironment(env)
        self.process.setProgram(str(python))
        self.process.setArguments(['-m', 'voice_assistant.accessibility.face_worker', '--model', str(model),
                                   '--camera', str(self.camera.value())])
        self.process.start()
        self.status.setText('Starting camera…')
        self.camera_btn.setText('Stop camera')
        self.camera.setEnabled(False)

    def _stop_camera(self):
        self.arm.setChecked(False)
        if self.process.state() != QProcess.NotRunning:
            self.process.terminate()
            if not self.process.waitForFinished(1500):
                self.process.kill(); self.process.waitForFinished(1500)
        self._last_frame = 0.; self._face_visible = None
        self._reset_tracking(); self._reset_calibration()
        self.preview.clear(); self.preview.setText('Camera off')
        self.camera_btn.setText('Start camera'); self.camera.setEnabled(True)
        self.status.setText('Camera off.')

    def _drain_stderr(self):
        # Native MediaPipe diagnostics can fill a pipe and stall the camera.
        self.process.readAllStandardError()

    def _process_error(self, _error):
        self._last_error = 'Could not start the camera process. Check the optional installation and camera access.'
        self.status.setText(self._last_error)
        if self.process.state() == QProcess.NotRunning:
            self._last_frame = 0.; self._face_visible = None
            self.arm.setChecked(False); self._reset_tracking(); self._reset_calibration()
            self.camera_btn.setText('Start camera'); self.camera.setEnabled(True)

    def _finished(self, code, _status):
        self._last_frame = 0.; self._face_visible = None
        self.arm.setChecked(False); self._reset_tracking(); self._reset_calibration()
        self.camera_btn.setText('Start camera'); self.camera.setEnabled(True)
        self.preview.clear(); self.preview.setText('Camera off')
        if code:
            self.status.setText(self._last_error or 'Camera stopped unexpectedly. Check camera access and try again.')
        elif not self.status.text().startswith('Camera off'):
            self.status.setText('Camera off.')

    def _read(self):
        self._buffer.extend(bytes(self.process.readAllStandardOutput()))
        if len(self._buffer) > 2_000_000 and b'\n' not in self._buffer:
            self._buffer.clear(); self.status.setText('Camera returned an invalid frame.'); self._stop_camera(); return
        while b'\n' in self._buffer:
            line, _, rest = self._buffer.partition(b'\n'); self._buffer = bytearray(rest)
            try:
                packet = json.loads(line)
                self._handle_packet(packet)
            except (ValueError, TypeError, KeyError):
                continue

    def _handle_packet(self, packet):
        kind = packet.get('type')
        if kind == 'error':
            self._last_error = str(packet.get('message', 'Camera failed.'))[:300]
            self.status.setText(self._last_error); return
        if kind == 'ready':
            self.status.setText('Camera on. Calibrate gaze, or try facial gestures in preview.'); return
        if kind != 'frame':
            return
        now = time.monotonic(); self._last_frame = now
        if packet.get('jpeg'):
            image = QImage.fromData(base64.b64decode(packet['jpeg'], validate=True), 'JPEG')
            if not image.isNull():
                self.preview.setPixmap(QPixmap.fromImage(image).scaled(self.preview.size(), Qt.KeepAspectRatio,
                                                                       Qt.FastTransformation))
        if not packet.get('face'):
            self._reset_tracking()
            if self._face_visible is not False:
                self.status.setText('Camera on; no face detected.')
            self._face_visible = False
            return
        if self.calibrating:
            self.status.setText(self._calibration_prompt())
        elif self._face_visible is not True:
            self.status.setText('Camera on; face detected.')
        self._face_visible = True
        point = packet.get(self.mode.currentData())
        valid = (isinstance(point, (list, tuple)) and len(point) == 2 and
                 all(isinstance(v, (int, float)) and np.isfinite(v) for v in point))
        if valid:
            point = (float(point[0]), float(point[1]))
            self._recent.append((now, point))
        else:
            point = None
            self._recent.clear()
        mapped = self.calibration.map(point) if point is not None and not self.calibrating else None
        cell = min(2, int(mapped[1] * 3)) * 3 + min(2, int(mapped[0] * 3)) if mapped is not None else None
        self.current_target = cell
        _, selected = self.selector.update(cell, now)
        if selected:
            self._select(cell, 'dwell')
        shapes = packet.get('shapes')
        for event in self.gestures.update(shapes if isinstance(shapes, dict) else None, now):
            if event == 'select':
                if cell is not None:
                    self._select(cell, 'double blink')
                else:
                    self.event_label.setText('Double blink detected; calibrate gaze to select a cell.')
            else:
                self.event_label.setText(f'{event.capitalize()} detected' + (' — sent to assistant' if self.arm.isChecked() else ' — preview only'))
                if self.arm.isChecked():
                    self.action.emit(event)
        self._paint_grid()

    def _begin_calibration(self):
        if self.process.state() == QProcess.NotRunning:
            self.status.setText('Start the camera before calibrating.'); return
        self.calibration = GazeCalibration(); self.calibrating = True; self.calibration_index = 0
        self.selector.reset(); self.capture.setEnabled(True); self.status.setText(self._calibration_prompt()); self._paint_grid()

    def _capture_point(self):
        if not self.calibrating:
            return
        now = time.monotonic()
        points = [p for ts, p in self._recent if now - ts < .7]
        if len(points) < 3:
            self.status.setText('No stable face sample yet. Look at the target, then press Space.'); return
        observed = tuple(float(x) for x in np.median(points, axis=0))
        self.calibration.add(observed, TARGETS[self.calibration_index][1]); self.calibration_index += 1
        self._recent.clear()
        if self.calibration_index == len(TARGETS):
            try:
                self.calibration.fit()
            except ValueError as exc:
                self.status.setText(str(exc)); self.calibrating = False; self.capture.setEnabled(False); self._paint_grid(); return
            self.calibrating = False; self.capture.setEnabled(False)
            self.status.setText('Calibrated. Look at a preview cell and hold your gaze to select it.')
        else:
            self.status.setText(self._calibration_prompt())
        self._paint_grid()

    def _calibration_prompt(self):
        i = TARGETS[self.calibration_index][0]
        cue = 'Look at' if self.mode.currentData() == 'gaze' else 'Point your head toward'
        return f'{cue} {CELL_NAMES[i]} and press Space or Capture target ({self.calibration_index + 1}/5).'

    def _reset_calibration(self, *_):
        self.calibration = GazeCalibration(); self.calibrating = False; self.calibration_index = 0
        self.current_target = None; self._recent.clear(); self.selector.reset()
        if hasattr(self, 'capture'):
            self.capture.setEnabled(False); self._paint_grid()

    def _reset_tracking(self):
        self._recent.clear(); self.current_target = None; self.selector.reset(); self.gestures.reset()
        if hasattr(self, 'cells'):
            self._paint_grid()

    def _dwell_changed(self, value):
        self.selector = DwellSelector(float(value))

    def _threshold_changed(self, value):
        self.gestures = FacialGestures(threshold=float(value))

    def _check_frame_timeout(self):
        if self._last_frame and time.monotonic() - self._last_frame > .8:
            self._last_frame = 0.; self._face_visible = None; self._reset_tracking()
            self.status.setText('Camera frames paused; tracking reset.')

    def _select(self, cell, source):
        if cell is not None and 0 <= cell < len(CELL_NAMES) and not self.calibrating:
            self.event_label.setText(f'Selected {CELL_NAMES[cell]} ({source}); preview only.')

    def _paint_grid(self):
        for i, button in enumerate(self.cells):
            if self.calibrating and i == TARGETS[self.calibration_index][0]:
                button.setStyleSheet('background:#e8b84d; color:#111; border:3px solid #3c3000;')
            elif not self.calibrating and i == self.current_target:
                button.setStyleSheet('background:#7db9ed; color:#111; border:3px solid #204060;')
            else:
                button.setStyleSheet('')

    def showEvent(self, event):
        self._watchdog.start()
        super().showEvent(event)

    def closeEvent(self, event):
        self._watchdog.stop(); self._stop_camera(); super().closeEvent(event)
