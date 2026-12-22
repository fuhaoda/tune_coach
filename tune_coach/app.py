from __future__ import annotations

import sys
from concurrent.futures import Future, ThreadPoolExecutor
import time
from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from tune_coach.audio import AudioInput
from tune_coach.jianpu import JianpuAxis, TuningSystem
from tune_coach.realtime import RealtimeEngine
from tune_coach.playback import render_clip, apply_fade
from tune_coach.synth import Instrument, NoteSynth
from tune_coach.voice_shift import warm_up


@dataclass(frozen=True)
class UiConfig:
    window_seconds: float = 24.0
    tick_seconds: float = 1.0
    left_margin_seconds: float = 0.4


@dataclass(frozen=True)
class RecordingClip:
    audio: np.ndarray
    sample_rate: int
    times: np.ndarray
    ys: np.ndarray
    cent_times: np.ndarray
    cent_ys: np.ndarray
    duration: float


class MainWindow(QtWidgets.QMainWindow):
    _SHIFT_DIGIT_KEYS = {
        QtCore.Qt.Key.Key_Exclam: 1,
        QtCore.Qt.Key.Key_At: 2,
        QtCore.Qt.Key.Key_NumberSign: 3,
        QtCore.Qt.Key.Key_Dollar: 4,
        QtCore.Qt.Key.Key_Percent: 5,
        QtCore.Qt.Key.Key_AsciiCircum: 6,
        QtCore.Qt.Key.Key_Ampersand: 7,
    }
    _NSEVENT_CTRL_MASK = 1 << 18
    _NSEVENT_CMD_MASK = 1 << 20
    _DEFAULT_DO_HZ = 130.8
    _FEMALE_DO_HZ = 261.6
    _KEY_OPTIONS = [
        ("1=C", 0),
        ("1=C#/Db", 1),
        ("1=D", 2),
        ("1=D#/Eb", 3),
        ("1=E", 4),
        ("1=F", 5),
        ("1=F#/Gb", 6),
        ("1=G", 7),
        ("1=G#/Ab", 8),
        ("1=A", 9),
        ("1=A#/Bb", 10),
        ("1=B", 11),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Tune Coach")

        self._ui = UiConfig()
        self._audio = AudioInput()
        self._engine = RealtimeEngine(sample_rate=self._audio.sample_rate)
        self._quantizer = self._engine.quantizer
        self._synth = NoteSynth(sample_rate=self._audio.sample_rate, block_size=512)
        self._metronome = self._synth.metronome
        self._audio.before_reset = self._synth.stop
        self._devices = ThreadPoolExecutor(max_workers=1, thread_name_prefix="input")
        self._renders = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice")
        self._input_job: Future | None = None
        self._closing_job: Future | None = None
        self._render_job: Future | None = None
        self._shift_cache: dict[tuple, np.ndarray] = {}
        self._held_keys: dict[tuple[str, int], str] = {}
        self._recording = False
        self._recording_frames: list[np.ndarray] = []
        self._recording_samples = 0
        self._recorded_clip: RecordingClip | None = None
        self._current_clip: RecordingClip | None = None
        self._best_clip: RecordingClip | None = None
        self._clip_play_slot: str | None = None
        self._clip_play_paused = False
        self._paused = False
        self._calibrating = False
        self._elapsed = 0.0
        self._last_sequence = 0
        self._next_check = 0.0
        self._recovery_count = 0
        self._shift_digit_keys = dict(self._SHIFT_DIGIT_KEYS)
        for name, degree in (("Key_Circumflex", 6), ("Key_Dead_Circumflex", 6)):
            key = getattr(QtCore.Qt.Key, name, None)
            if key is not None:
                self._shift_digit_keys[key] = degree

        self._times: list[float] = []
        self._ys: list[float] = []
        self._cent_ys: list[float] = []

        self._build_ui()
        self._apply_button_icons()

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(16)  # ~60 FPS UI update
        self._timer.timeout.connect(self._on_tick)
        self._clip_timer = QtCore.QTimer(self)
        self._open_timer = QtCore.QTimer(self)
        self._open_timer.setInterval(20)
        self._open_timer.timeout.connect(self._finish_open)
        self._clip_timer.setInterval(20)
        self._clip_timer.timeout.connect(self._on_clip_playback_tick)
        self._reset_second_lines()
        self._draw_saved_clip("best")
        self._draw_saved_clip("current")
        self._update_clip_buttons()
        QtWidgets.QApplication.instance().installEventFilter(self)
        self._synth.set_instrument(self.instrument_combo.currentText())
        self._apply_do_hz(self._DEFAULT_DO_HZ)
        self.plot.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.plot.setFocus()
        self._renders.submit(warm_up)

    def _apply_button_icons(self) -> None:
        style = self.style()
        self.btn_start.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_stop.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaStop))
        self.btn_play.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_save_current.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DialogSaveButton))
        replay_icon = getattr(
            QtWidgets.QStyle.StandardPixmap,
            "SP_MediaSkipBackward",
            QtWidgets.QStyle.StandardPixmap.SP_MediaSeekBackward,
        )
        promote_icon = getattr(
            QtWidgets.QStyle.StandardPixmap,
            "SP_ArrowBack",
            QtWidgets.QStyle.StandardPixmap.SP_ArrowLeft,
        )
        self.btn_best_replay.setIcon(style.standardIcon(replay_icon))
        self.btn_best_play_pause.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_current_replay.setIcon(style.standardIcon(replay_icon))
        self.btn_current_play_pause.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_current_promote.setIcon(style.standardIcon(promote_icon))
        record_icon = (
            QtWidgets.QStyle.StandardPixmap.SP_MediaRecord
            if hasattr(QtWidgets.QStyle.StandardPixmap, "SP_MediaRecord")
            else QtWidgets.QStyle.StandardPixmap.SP_DialogYesButton
        )
        self.btn_record.setIcon(style.standardIcon(record_icon))
        self._set_pause_icon(paused=False)
        self._apply_button_styles()
        self._set_pause_button_width()

    def _set_pause_icon(self, *, paused: bool) -> None:
        style = self.style()
        if paused:
            self.btn_pause.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
            self.btn_pause.setText("Resume")
        else:
            self.btn_pause.setIcon(style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPause))
            self.btn_pause.setText("Pause")
        self._set_pause_button_width()

    def _set_pause_button_width(self) -> None:
        metrics = self.btn_pause.fontMetrics()
        text_width = max(
            metrics.horizontalAdvance("Pause"),
            metrics.horizontalAdvance("Resume"),
        )
        icon_w = max(0, self.btn_pause.iconSize().width())
        padding = 24
        spacing = 8 if icon_w > 0 else 0
        self.btn_pause.setMinimumWidth(text_width + icon_w + padding + spacing)

    def _apply_button_styles(self) -> None:
        self._set_button_style(
            self.btn_start,
            base="#3fae5f",
            hover="#4fcf73",
            border="#2d8a49",
        )
        self._set_button_style(
            self.btn_pause,
            base="#e0a020",
            hover="#f0b232",
            border="#b27a18",
        )
        self._set_button_style(
            self.btn_stop,
            base="#d9534f",
            hover="#e46a66",
            border="#b84643",
        )
        self._set_button_style(
            self.btn_record,
            base="#c74b4b",
            hover="#de5a5a",
            border="#9f3a3a",
        )
        self._set_button_style(
            self.btn_play,
            base="#3f7acb",
            hover="#4a8fe6",
            border="#2f5fa0",
        )
        self._set_button_style(
            self.btn_save_current,
            base="#4f8f7a",
            hover="#62aa92",
            border="#3b715f",
        )
        for button in (
            self.btn_best_replay,
            self.btn_best_play_pause,
            self.btn_current_replay,
            self.btn_current_play_pause,
        ):
            self._set_button_style(
                button,
                base="#3f7acb",
                hover="#4a8fe6",
                border="#2f5fa0",
            )
        self._set_button_style(
            self.btn_current_promote,
            base="#7357b8",
            hover="#856bd0",
            border="#594192",
        )

    def _set_button_style(self, button: QtWidgets.QPushButton, *, base: str, hover: str, border: str) -> None:
        button.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {base};
                color: #ffffff;
                border: 1px solid {border};
                border-radius: 6px;
                padding: 4px 10px;
            }}
            QPushButton:hover {{
                background-color: {hover};
            }}
            QPushButton:disabled {{
                background-color: #3b3b3b;
                color: #8a8a8a;
                border: 1px solid #444444;
            }}
            """
        )

    def _build_ui(self) -> None:
        root = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(root)

        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)

        self.btn_calibrate = QtWidgets.QPushButton("Calibrate (4s)")
        self.radio_male = QtWidgets.QRadioButton("Male")
        self.radio_female = QtWidgets.QRadioButton("Female")
        self._preset_group = QtWidgets.QButtonGroup(self)
        self._preset_group.setExclusive(True)
        self._preset_group.addButton(self.radio_male)
        self._preset_group.addButton(self.radio_female)
        self.radio_male.setChecked(True)
        self.btn_start = QtWidgets.QPushButton("Start")
        self.btn_pause = QtWidgets.QPushButton("Pause")
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_start.setObjectName("btnStart")
        self.btn_pause.setObjectName("btnPause")
        self.btn_stop.setObjectName("btnStop")
        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)

        controls.addWidget(self.btn_calibrate)
        controls.addSpacing(8)
        controls.addWidget(self.radio_male)
        controls.addWidget(self.radio_female)
        controls.addSpacing(12)

        self.tuning_combo = QtWidgets.QComboBox()
        self.tuning_combo.addItems([TuningSystem.EQUAL_TEMPERAMENT.value, TuningSystem.JUST_INTONATION.value])
        self.tuning_combo.setCurrentText(TuningSystem.JUST_INTONATION.value)
        tuning_label = QtWidgets.QLabel("Tuning:")
        controls.addWidget(tuning_label)
        controls.addWidget(self.tuning_combo)

        self.instrument_combo = QtWidgets.QComboBox()
        self.instrument_combo.addItems([Instrument.PIANO.value, Instrument.GUITAR.value])
        self.instrument_combo.setCurrentText(Instrument.GUITAR.value)
        instrument_label = QtWidgets.QLabel("Instrument:")
        controls.addWidget(instrument_label)
        controls.addWidget(self.instrument_combo)

        controls.addStretch(1)
        controls.addWidget(self.btn_start)
        controls.addWidget(self.btn_pause)
        controls.addWidget(self.btn_stop)

        self.btn_calibrate.clicked.connect(self._on_calibrate)
        self.radio_male.toggled.connect(self._on_preset_toggle)
        self.radio_female.toggled.connect(self._on_preset_toggle)
        self.btn_start.clicked.connect(self._on_start)
        self.btn_pause.clicked.connect(self._on_pause_clicked)
        self.btn_stop.clicked.connect(self._on_stop)
        self.tuning_combo.currentTextChanged.connect(self._on_tuning_change)
        self.instrument_combo.currentTextChanged.connect(self._on_instrument_change)

        met_layout = QtWidgets.QHBoxLayout()
        layout.addLayout(met_layout)
        self.chk_metronome = QtWidgets.QCheckBox("Metronome")
        self.chk_metronome.setChecked(False)
        self.spin_bpm = QtWidgets.QSpinBox()
        self.spin_bpm.setRange(50, 160)
        self.spin_bpm.setValue(96)
        self.spin_bpm.setSuffix(" BPM")
        self.spin_bpm.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self._fix_spinbox_style(self.spin_bpm)
        met_layout.addWidget(self.chk_metronome)
        met_layout.addWidget(self.spin_bpm)
        self.chk_cent_curve = QtWidgets.QCheckBox("Cent Curve")
        self.chk_cent_curve.setChecked(True)
        met_layout.addSpacing(12)
        met_layout.addWidget(self.chk_cent_curve)
        met_layout.addStretch(1)

        self.chk_metronome.toggled.connect(self._on_metronome_toggle)
        self.spin_bpm.valueChanged.connect(self._on_bpm_change)
        self.chk_cent_curve.toggled.connect(self._on_cent_curve_toggle)

        self.btn_record = QtWidgets.QPushButton("Recording")
        self.btn_record.setEnabled(False)
        self.btn_record.setCheckable(False)
        self.spin_shift = QtWidgets.QSpinBox()
        self.spin_shift.setRange(-5, 5)
        self.spin_shift.setValue(0)
        self.spin_shift.setPrefix("Shift ")
        self.spin_shift.setSuffix(" steps")
        self.spin_shift.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self._fix_spinbox_style(self.spin_shift)
        self.btn_play = QtWidgets.QPushButton("Play")
        self.btn_play.setEnabled(False)
        self.btn_save_current = QtWidgets.QPushButton("Save to Current")
        self.btn_save_current.setEnabled(False)

        met_layout.addStretch(1)
        met_layout.addWidget(self.btn_record)
        met_layout.addSpacing(12)
        met_layout.addWidget(self.spin_shift)
        met_layout.addWidget(self.btn_play)
        met_layout.addSpacing(8)
        met_layout.addWidget(self.btn_save_current)

        self.btn_record.pressed.connect(self._on_record_start)
        self.btn_record.released.connect(self._on_record_stop)
        self.btn_play.clicked.connect(self._on_play)
        self.btn_save_current.clicked.connect(self._on_save_current)

        status_layout = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("Calibrate or enter Do (Hz).")
        self.status.setStyleSheet("color: #f5f5f5; font-weight: bold;")
        self.do_label = QtWidgets.QLabel("Base C:")
        self.root_label = QtWidgets.QLabel()
        self.do_input = QtWidgets.QDoubleSpinBox()
        self.do_input.setRange(50.0, 800.0)
        self.do_input.setDecimals(1)
        self.do_input.setSingleStep(1.0)
        self.do_input.setSuffix(" Hz")
        self.do_input.setValue(0.0)
        self.do_input.setKeyboardTracking(False)
        self.do_input.setFixedWidth(140)
        self.do_input.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self._fix_spinbox_style(self.do_input)
        self.do_input.editingFinished.connect(self._on_do_input)
        self.key_combo = QtWidgets.QComboBox()
        for label, _ in self._KEY_OPTIONS:
            self.key_combo.addItem(label)
        self.key_combo.currentTextChanged.connect(self._on_key_change)
        self.key_combo.setFixedWidth(120)
        self.key_label = QtWidgets.QLabel("Key:")
        status_layout.addWidget(self.status)
        status_layout.addStretch(1)
        status_layout.addWidget(self.do_label)
        status_layout.addWidget(self.do_input)
        status_layout.addSpacing(8)
        status_layout.addWidget(self.key_label)
        status_layout.addWidget(self.key_combo)
        status_layout.addWidget(self.root_label)
        layout.addLayout(status_layout)

        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget()
        self.plot.setBackground("w")
        self.plot.showGrid(x=False, y=True, alpha=0.15)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setMenuEnabled(False)
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.scene().sigMouseClicked.connect(self._on_plot_click)

        self._axis = JianpuAxis(octave_gap=0)
        plot_item = self.plot.getPlotItem()
        plot_item.hideAxis("left")
        plot_item.showAxis("right")
        right_axis = plot_item.getAxis("right")
        right_axis.setTicks([self._axis.ticks()])
        right_axis.setStyle(tickTextOffset=10)
        right_axis.setTickFont(QtGui.QFont("Helvetica", 12))
        right_axis.setWidth(60)
        self.plot.setYRange(-0.5, self._axis.max_y + 0.5)
        self.plot.setMinimumHeight(420)
        self.plot.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )

        layout.addWidget(self.plot, 13)

        # Line breaks on silence via NaN (connect='finite'), points rendered separately.
        self._curve = self.plot.plot([], [], pen=pg.mkPen(color=(30, 90, 160), width=2), connect="finite")
        self._scatter = pg.ScatterPlotItem(
            size=6,
            brush=pg.mkBrush(30, 90, 160),
            pen=pg.mkPen(color=(30, 90, 160), width=1),
        )
        self.plot.addItem(self._scatter)
        self._cent_curve = self.plot.plot(
            [], [], pen=pg.mkPen(color=(255, 170, 60), width=2), connect="finite"
        )
        self._cent_curve.setVisible(self.chk_cent_curve.isChecked())

        self._second_lines: list[pg.InfiniteLine] = []
        self._ref_lines: list[pg.InfiniteLine] = []

        memory_layout = QtWidgets.QHBoxLayout()
        memory_layout.setSpacing(16)
        layout.addLayout(memory_layout, 7)

        self.best_plot, self._best_curve, self._best_scatter, self._best_cent_curve = (
            self._create_saved_plot()
        )
        self.current_plot, self._current_curve, self._current_scatter, self._current_cent_curve = (
            self._create_saved_plot()
        )
        best_panel = QtWidgets.QFrame()
        best_panel.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        best_panel_layout = QtWidgets.QVBoxLayout(best_panel)
        best_panel_layout.setContentsMargins(0, 0, 0, 0)
        best_header = QtWidgets.QHBoxLayout()
        best_panel_layout.addLayout(best_header)
        best_title = QtWidgets.QLabel("Best")
        best_title.setStyleSheet("font-size: 22px; font-weight: bold; color: #f5f5f5;")
        self.btn_best_replay = QtWidgets.QPushButton("Replay")
        self.btn_best_play_pause = QtWidgets.QPushButton("Play")
        best_header.addWidget(best_title)
        best_header.addStretch(1)
        best_header.addWidget(self.btn_best_replay)
        best_header.addWidget(self.btn_best_play_pause)
        best_panel_layout.addWidget(self.best_plot)

        current_panel = QtWidgets.QFrame()
        current_panel.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        current_panel_layout = QtWidgets.QVBoxLayout(current_panel)
        current_panel_layout.setContentsMargins(0, 0, 0, 0)
        current_header = QtWidgets.QHBoxLayout()
        current_panel_layout.addLayout(current_header)
        current_title = QtWidgets.QLabel("Current")
        current_title.setStyleSheet("font-size: 22px; font-weight: bold; color: #f5f5f5;")
        self.btn_current_replay = QtWidgets.QPushButton("Replay")
        self.btn_current_play_pause = QtWidgets.QPushButton("Play")
        self.btn_current_promote = QtWidgets.QPushButton("Promote to Best")
        current_header.addWidget(current_title)
        current_header.addStretch(1)
        current_header.addWidget(self.btn_current_replay)
        current_header.addWidget(self.btn_current_play_pause)
        current_header.addWidget(self.btn_current_promote)
        current_panel_layout.addWidget(self.current_plot)

        self.btn_best_replay.clicked.connect(lambda: self._on_saved_clip_replay("best"))
        self.btn_best_play_pause.clicked.connect(lambda: self._on_saved_clip_play_pause("best"))
        self.btn_current_replay.clicked.connect(lambda: self._on_saved_clip_replay("current"))
        self.btn_current_play_pause.clicked.connect(lambda: self._on_saved_clip_play_pause("current"))
        self.btn_current_promote.clicked.connect(self._on_promote_current_to_best)

        memory_layout.addWidget(best_panel, 1)
        memory_layout.addWidget(current_panel, 1)
        self.setCentralWidget(root)

    def _create_saved_plot(
        self,
    ) -> tuple[pg.PlotWidget, pg.PlotDataItem, pg.ScatterPlotItem, pg.PlotDataItem]:
        plot = pg.PlotWidget()
        plot.setBackground("w")
        plot.showGrid(x=True, y=True, alpha=0.46)
        plot.setMouseEnabled(x=False, y=False)
        plot.setMenuEnabled(False)
        plot.setMinimumHeight(150)
        plot.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        plot_item = plot.getPlotItem()
        plot_item.hideAxis("bottom")
        plot_item.hideAxis("left")
        plot_item.showAxis("right")
        right_axis = plot_item.getAxis("right")
        right_axis.setTicks([self._axis.ticks()])
        right_axis.setStyle(tickTextOffset=10)
        right_axis.setTickFont(QtGui.QFont("Helvetica", 10))
        right_axis.setWidth(48)
        plot.setYRange(-0.5, self._axis.max_y + 0.5)
        plot.setXRange(-10.0, 0.0)

        for second in range(11):
            plot.addItem(
                pg.InfiniteLine(
                    pos=-10.0 + float(second),
                    angle=90,
                    pen=pg.mkPen(color=(0, 0, 0, 150), width=1.4),
                )
            )

        for octave_index in (0, 1):
            y = octave_index * (7 + self._axis._octave_gap) + 6
            plot.addItem(
                pg.InfiniteLine(
                    pos=y,
                    angle=0,
                    pen=pg.mkPen(color=(210, 80, 80, 185), width=1.8),
                )
            )

        curve = plot.plot([], [], pen=pg.mkPen(color=(30, 90, 160), width=2), connect="finite")
        scatter = pg.ScatterPlotItem(
            size=5,
            brush=pg.mkBrush(30, 90, 160),
            pen=pg.mkPen(color=(30, 90, 160), width=1),
        )
        plot.addItem(scatter)
        cent_curve = plot.plot([], [], pen=pg.mkPen(color=(255, 170, 60), width=1.6), connect="finite")
        return plot, curve, scatter, cent_curve

    def _draw_saved_clip(self, slot: str) -> None:
        clip = self._best_clip if slot == "best" else self._current_clip
        plot, curve, scatter, cent_curve = (
            (self.best_plot, self._best_curve, self._best_scatter, self._best_cent_curve)
            if slot == "best"
            else (self.current_plot, self._current_curve, self._current_scatter, self._current_cent_curve)
        )
        if clip is None:
            curve.setData([], [])
            scatter.setData([], [])
            cent_curve.setData([], [])
            plot.setXRange(-10.0, 0.0)
            return

        window_seconds = max(10.0, float(clip.duration))
        plot.setXRange(-window_seconds, 0.0)

        if clip.times.size:
            x = clip.times.astype(np.float32, copy=False) - float(clip.duration)
            y = clip.ys.astype(np.float32, copy=False)
            curve.setData(x, y)
            mask = np.isfinite(y)
            if mask.any():
                scatter.setData(x[mask], y[mask])
            else:
                scatter.setData([], [])
        else:
            curve.setData([], [])
            scatter.setData([], [])

        if clip.cent_times.size:
            cx = clip.cent_times.astype(np.float32, copy=False) - float(clip.duration)
            cy = clip.cent_ys.astype(np.float32, copy=False)
            cent_curve.setData(cx, cy)
        else:
            cent_curve.setData([], [])

    def closeEvent(self, event) -> None:  # type: ignore[override]
        QtWidgets.QApplication.instance().removeEventFilter(self)
        self._timer.stop()
        self._open_timer.stop()
        self._clip_timer.stop()
        self._closing_job = self._devices.submit(self._audio.stop)
        self._devices.shutdown(wait=True)
        # Prevent lazy imports racing interpreter shutdown after a quick exit.
        self.hide()
        self._renders.shutdown(wait=True, cancel_futures=True)
        self._synth.stop()
        super().closeEvent(event)

    def _begin_open(self, *, recover: bool = False) -> None:
        if self._input_job is not None:
            return
        self._timer.stop()
        self._stop_playback()
        self._release_all_notes()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_calibrate.setEnabled(False)
        self.btn_record.setEnabled(False)
        self.btn_play.setEnabled(False)
        self.chk_metronome.setEnabled(False)
        self._set_status("Reconnecting microphone..." if recover else "Opening microphone...", "info")
        # All microphone operations are serialized, even during rapid Stop/Start.
        if recover:
            self._closing_job = self._devices.submit(self._audio.stop)
        self._input_job = self._devices.submit(self._audio.start)
        self._open_timer.start()

    def _finish_open(self) -> None:
        if self._input_job is None or not self._input_job.done():
            return
        job, self._input_job = self._input_job, None
        self._open_timer.stop()
        self.chk_metronome.setEnabled(True)
        try:
            job.result()
        except Exception as exc:
            self._stop_listening()
            self._set_status(f"Microphone unavailable: {exc}", "error")
            return
        self._last_sequence = 0
        self._next_check = time.monotonic() + 1.0
        self._engine = RealtimeEngine(
            sample_rate=self._audio.sample_rate,
            do_hz=self._quantizer.do_hz,
            tuning=self._quantizer.tuning,
            key_semitone=self._quantizer.key_semitone,
        )
        self._paused = False
        self._set_pause_icon(paused=False)
        if self._calibrating:
            self._engine.start_calibration(self._elapsed)
            self._set_status("Sing 1 in the selected key (4s)...", "info")
        else:
            self.btn_pause.setEnabled(True)
            self.btn_record.setEnabled(True)
            self.btn_play.setEnabled(self._recorded_clip is not None)
            self._set_status("Listening...", "info")
            if self.chk_metronome.isChecked():
                self._on_metronome_toggle(True)
        self._timer.start()

    def _enable_config(self, enabled: bool) -> None:
        for widget in (self.key_combo, self.tuning_combo, self.do_input, self.radio_male, self.radio_female):
            widget.setEnabled(enabled)

    def _on_calibrate(self) -> None:
        self._calibrating = True
        self._elapsed = 0.0
        self._enable_config(False)
        self._metronome.stop()
        self._begin_open()

    def _on_start(self) -> None:
        self._elapsed = 0.0
        self._recovery_count = 0
        self._reset_trace()
        self._begin_open()

    def _on_stop(self) -> None:
        self._stop_listening()

    def _on_pause_clicked(self) -> None:
        if self._paused:
            self._resume_listening()
        elif self._timer.isActive() and not self._calibrating:
            self._pause_listening()

    def _pause_listening(self) -> None:
        self._paused = True
        self._timer.stop()
        self._closing_job = self._devices.submit(self._audio.stop)
        self._stop_recording(cancel=True)
        self._stop_playback()
        self._metronome.stop()
        self.btn_record.setEnabled(False)
        self.btn_play.setEnabled(False)
        self._set_pause_icon(paused=True)
        self._set_status("Paused", "info")

    def _resume_listening(self) -> None:
        if self._paused:
            self._begin_open()

    def _output_busy(self) -> bool:
        return (
            self._input_job is not None
            or self._calibrating
            or (self._closing_job is not None and not self._closing_job.done())
        )

    def _on_metronome_toggle(self, enabled: bool) -> None:
        if enabled and self._output_busy():
            self.chk_metronome.setChecked(False)
            return
        if enabled:
            try:
                self._synth.start()
            except Exception as exc:
                self.chk_metronome.setChecked(False)
                self._set_status(f"Audio unavailable: {exc}", "error")
                return
            self._metronome.set_bpm(self.spin_bpm.value())
            self._metronome.start()
        else:
            self._metronome.stop()
        self.plot.setFocus()

    def _on_bpm_change(self, bpm: int) -> None:
        self._metronome.set_bpm(int(bpm))

    @QtCore.Slot(bool)
    def _on_cent_curve_toggle(self, enabled: bool) -> None:
        self._cent_curve.setVisible(enabled)

    def _on_record_start(self) -> None:
        if not self._timer.isActive() or self._calibrating or self._recording:
            return
        self._stop_playback()
        self._consume_audio()
        self._recording_frames.clear()
        self._recording_samples = 0
        self._recording_trace_start_time = self._elapsed
        self._recording = True
        self._enable_config(False)
        self.btn_play.setEnabled(False)
        self.btn_save_current.setEnabled(False)
        self._set_status("Recording...", "info")

    def _on_record_stop(self) -> None:
        if self._recording:
            self._consume_audio()
            self._stop_recording()

    def _stop_recording(self, *, cancel: bool = False) -> None:
        if not self._recording:
            return
        self._recording = False
        self._enable_config(True)
        if not cancel and self._recording_frames:
            audio = np.concatenate(self._recording_frames)
            sr = self._audio.sample_rate
            duration = len(audio) / sr
            start = self._recording_trace_start_time
            times = np.array(self._times) - start
            mask = (times > 0) & (times <= duration + 1e-6)
            ts = times[mask].astype(np.float32)
            self._recorded_clip = RecordingClip(
                audio,
                sr,
                ts,
                np.asarray(self._ys, dtype=np.float32)[mask],
                ts.copy(),
                np.asarray(self._cent_ys, dtype=np.float32)[mask],
                duration,
            )
            self._shift_cache.clear()
        self._recording_frames.clear()
        self.btn_play.setEnabled(self._recorded_clip is not None)
        self.btn_save_current.setEnabled(self._recorded_clip is not None)
        self._set_status("Listening...", "info")

    def _clone_clip(self, clip: RecordingClip) -> RecordingClip:
        return RecordingClip(
            audio=clip.audio.copy(),
            sample_rate=clip.sample_rate,
            times=clip.times.copy(),
            ys=clip.ys.copy(),
            cent_times=clip.cent_times.copy(),
            cent_ys=clip.cent_ys.copy(),
            duration=float(clip.duration),
        )

    def _on_save_current(self) -> None:
        if self._recorded_clip is None:
            self._set_status("Record something first.", "error")
            return
        if self._clip_play_slot == "current":
            self._stop_playback()
        self._current_clip = self._clone_clip(self._recorded_clip)
        self._draw_saved_clip("current")
        if self._best_clip is None:
            self._best_clip = self._clone_clip(self._current_clip)
            self._draw_saved_clip("best")
        self._update_clip_buttons()
        self._set_status("Saved to Current", "info")

    def _on_promote_current_to_best(self) -> None:
        if self._current_clip is None:
            self._set_status("Save a Current recording first.", "error")
            return
        if self._clip_play_slot == "best":
            self._stop_playback()
        self._best_clip = self._clone_clip(self._current_clip)
        self._draw_saved_clip("best")
        self._update_clip_buttons()
        self._set_status("Promoted Current to Best", "info")

    def _on_play(self) -> None:
        clip = self._recorded_clip
        if clip is None or not self._timer.isActive() or self._recording or self._calibrating:
            return
        self._stop_playback()
        steps = self.spin_shift.value()
        if not steps:
            # An unshifted take must not queue behind a cold DSP import.
            self._play_audio("recording", apply_fade(clip.audio, 8.0, clip.sample_rate), clip.sample_rate)
            return
        key = (steps, self._quantizer)
        if key in self._shift_cache:
            self._play_audio("recording", self._shift_cache[key], clip.sample_rate)
            return
        self._set_status("Processing...", "info")
        self._render_key = key
        self._render_job = self._renders.submit(
            render_clip,
            clip.audio,
            clip.sample_rate,
            steps,
            self._quantizer,
        )
        self._clip_timer.start()

    def _play_audio(self, slot: str, audio: np.ndarray, sample_rate: int) -> None:
        if self._output_busy():
            return
        try:
            self._synth.play(audio, sample_rate)
        except Exception as exc:
            self._set_status(f"Playback failed: {exc}", "error")
            return
        self._clip_play_slot = slot
        self._set_status(f"Playing {slot.title()}", "info")
        self._update_clip_buttons()
        self._clip_timer.start()

    def _stop_playback(self) -> None:
        # Only this timer may consume a render result. Detaching a running
        # future makes Stop final, even if an in-progress DSP call can't exit.
        self._clip_timer.stop()
        if self._render_job is not None:
            self._render_job.cancel()
            self._render_job = None
        self._synth.stop_clip()
        self._clip_play_slot = None
        self._clip_play_paused = False
        self._update_clip_buttons()

    def _on_saved_clip_replay(self, slot: str) -> None:
        clip = self._best_clip if slot == "best" else self._current_clip
        if clip is None or self._recording:
            return
        self._stop_playback()
        audio = apply_fade(clip.audio, 4.0, clip.sample_rate)
        self._play_audio(slot, audio, clip.sample_rate)

    def _on_saved_clip_play_pause(self, slot: str) -> None:
        if self._clip_play_slot != slot or not self._synth.has_clip:
            self._on_saved_clip_replay(slot)
            return
        self._clip_play_paused = not self._clip_play_paused
        self._synth.pause_clip(self._clip_play_paused)
        self._update_clip_buttons()
        self._set_status("Paused" if self._clip_play_paused else f"Playing {slot.title()}", "info")

    def _on_clip_playback_tick(self) -> None:
        job = self._render_job
        if job is not None:
            if not job.done():
                return
            self._render_job = None
            self._clip_timer.stop()
            try:
                result = job.result()
            except Exception as exc:
                self._set_status(f"Playback failed: {exc}", "error")
                return
            if self._recorded_clip is None:
                return
            if len(self._shift_cache) >= 5:
                self._shift_cache.pop(next(iter(self._shift_cache)))
            self._shift_cache[self._render_key] = result
            self._play_audio("recording", result, self._recorded_clip.sample_rate)
        elif not self._synth.has_clip:
            self._stop_playback()
            self._set_status("Listening..." if self._timer.isActive() else "Playback finished", "info")

    def _update_clip_buttons(self) -> None:
        has_best = self._best_clip is not None
        has_current = self._current_clip is not None
        self.btn_best_replay.setEnabled(has_best)
        self.btn_best_play_pause.setEnabled(has_best)
        self.btn_current_replay.setEnabled(has_current)
        self.btn_current_play_pause.setEnabled(has_current)
        self.btn_current_promote.setEnabled(has_current)
        self.btn_save_current.setEnabled(self._recorded_clip is not None)

        slot = self._clip_play_slot
        paused = self._clip_play_paused
        active = self._synth.has_clip
        for button, button_slot in (
            (self.btn_best_play_pause, "best"),
            (self.btn_current_play_pause, "current"),
        ):
            if active and slot == button_slot:
                button.setText("Resume" if paused else "Pause")
                icon = (
                    QtWidgets.QStyle.StandardPixmap.SP_MediaPlay
                    if paused
                    else QtWidgets.QStyle.StandardPixmap.SP_MediaPause
                )
            else:
                button.setText("Play")
                icon = QtWidgets.QStyle.StandardPixmap.SP_MediaPlay
            button.setIcon(self.style().standardIcon(icon))

    def _on_tuning_change(self, text: str) -> None:
        self._apply_do_hz(self._quantizer.do_hz)

    def _on_key_change(self, text: str) -> None:
        self._apply_do_hz(self._quantizer.do_hz)

    def _on_instrument_change(self, text: str) -> None:
        self._synth.set_instrument(text)

    def _on_preset_toggle(self) -> None:
        if self.radio_male.isChecked():
            self._apply_do_hz(self._DEFAULT_DO_HZ)
        elif self.radio_female.isChecked():
            self._apply_do_hz(self._FEMALE_DO_HZ)

    def _on_do_input(self) -> None:
        do_hz = float(self.do_input.value())
        if do_hz <= 0:
            return
        self._apply_do_hz(do_hz)
        self._update_preset_radios(do_hz)

    def _apply_do_hz(self, do_hz: float) -> None:
        previous = self._quantizer
        self._engine.set_config(
            do_hz=do_hz,
            tuning=self._parse_tuning(self.tuning_combo.currentText()),
            key_semitone=self._parse_key_semitone(self.key_combo.currentText()),
        )
        self._quantizer = self._engine.quantizer
        self._set_do_input(do_hz)
        self.root_label.setText(f"1 = {self._quantizer.root_hz:.1f} Hz")
        if previous != self._quantizer:
            self._stop_playback()
            self._reset_trace()
        if not self._timer.isActive() and self._input_job is None and not self._paused:
            self._set_status("Ready to listen", "ready")
            self.btn_start.setEnabled(True)

    def _parse_key_semitone(self, text: str) -> int:
        for label, semitone in self._KEY_OPTIONS:
            if label == text:
                return int(semitone)
        return 0

    def _update_preset_radios(self, do_hz: float) -> None:
        is_male = abs(do_hz - self._DEFAULT_DO_HZ) <= 0.1
        is_female = abs(do_hz - self._FEMALE_DO_HZ) <= 0.1
        blockers = [QtCore.QSignalBlocker(w) for w in (self.radio_male, self.radio_female)]
        self._preset_group.setExclusive(False)
        self.radio_male.setChecked(is_male)
        self.radio_female.setChecked(is_female)
        self._preset_group.setExclusive(True)
        del blockers

    def _set_do_input(self, do_hz: float) -> None:
        self.do_input.blockSignals(True)
        self.do_input.setValue(float(do_hz))
        self.do_input.blockSignals(False)

    def _on_plot_click(self, event) -> None:
        if self._calibrating or event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        if not self._timer.isActive() and not self._paused:
            return
        if self._paused:
            self._resume_listening()
        else:
            self._pause_listening()

    def _parse_tuning(self, text: str) -> TuningSystem:
        try:
            return TuningSystem(text)
        except ValueError:
            return TuningSystem.EQUAL_TEMPERAMENT

    def _set_status(self, text: str, kind: str) -> None:
        if kind == "ready":
            self.status.setStyleSheet("color: #ff5c5c; font-weight: bold;")
        elif kind == "error":
            self.status.setStyleSheet("color: #ff5c5c; font-weight: bold;")
        elif kind == "info":
            self.status.setStyleSheet("color: #7fd1ff; font-weight: bold;")
        else:
            self.status.setStyleSheet("color: #f5f5f5; font-weight: bold;")
        self.status.setText(text)

    def _fix_spinbox_style(self, widget: QtWidgets.QAbstractSpinBox) -> None:
        if sys.platform != "darwin":
            return
        style = QtWidgets.QStyleFactory.create("Fusion")
        if style is not None:
            widget.setStyle(style)

    def _reset_trace(self) -> None:
        self._times.clear()
        self._ys.clear()
        self._cent_ys.clear()
        self._curve.setData([], [])
        self._cent_curve.setData([], [])
        self._scatter.setData([], [])

    def _stop_listening(self) -> None:
        self._timer.stop()
        self._open_timer.stop()
        self._input_job = None
        self._closing_job = self._devices.submit(self._audio.stop)
        self._stop_recording(cancel=True)
        self._stop_playback()
        self._metronome.stop()
        self._paused = False
        self._calibrating = False
        self._engine.reset()
        self._enable_config(True)
        self.chk_metronome.setEnabled(True)
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self._set_pause_icon(paused=False)
        self.btn_stop.setEnabled(False)
        self.btn_calibrate.setEnabled(True)
        self.btn_record.setEnabled(False)
        self.btn_play.setEnabled(False)
        self._set_status("Ready to listen", "ready")

    def _reset_second_lines(self) -> None:
        for line in self._second_lines:
            self.plot.removeItem(line)
        self._second_lines.clear()

        for i in range(int(self._ui.window_seconds) + 1):
            x = -self._ui.window_seconds + i * self._ui.tick_seconds
            line = pg.InfiniteLine(
                pos=x,
                angle=90,
                pen=pg.mkPen(color=(0, 0, 0, 60), width=1, style=QtCore.Qt.PenStyle.DashLine),
            )
            self.plot.addItem(line)
            self._second_lines.append(line)

        self.plot.setXRange(-self._ui.window_seconds - self._ui.left_margin_seconds, 0.0)
        self._reset_reference_lines()

    def _reset_reference_lines(self) -> None:
        for line in self._ref_lines:
            self.plot.removeItem(line)
        self._ref_lines.clear()

        color = (210, 80, 80, 180)
        for octave_index in (0, 1):
            y = octave_index * (7 + self._axis._octave_gap) + 6  # degree 7 in low/mid octaves
            line = pg.InfiniteLine(
                pos=y,
                angle=0,
                pen=pg.mkPen(color=color, width=2),
            )
            self.plot.addItem(line)
            self._ref_lines.append(line)

    def _on_tick(self) -> None:
        now = time.monotonic()
        if now >= self._next_check:
            self._next_check = now + 0.35
            if not self._audio.healthy():
                self._stop_recording(cancel=True)
                if self._calibrating or self._recovery_count >= 2:
                    self._stop_listening()
                    self._set_status("Microphone interrupted. Check the input and press Start.", "error")
                else:
                    self._recovery_count += 1
                    self._begin_open(recover=True)
                return
        self._consume_audio()

    def _consume_audio(self) -> None:
        blocks = self._audio.drain()
        if not blocks:
            return
        for seq, frame in blocks:
            if seq != self._last_sequence + 1:
                if self._calibrating:
                    self._stop_listening()
                    self._set_status("Input interrupted. Previous base C kept.", "error")
                    return
                self._engine.reset()
                self._stop_recording(cancel=True)
                self._elapsed += max(0, seq - self._last_sequence - 1) * frame.size / self._audio.sample_rate
            self._recovery_count = 0
            self._last_sequence = seq
            self._elapsed += frame.size / self._audio.sample_rate
            events = self._engine.process_frame(frame, self._elapsed)
            for point in events:
                if point["type"] in ("calibration_done", "error"):
                    self._stop_listening()
                    if point["type"] == "calibration_done":
                        base = float(point["doHz"])
                        self._apply_do_hz(base)
                        self._update_preset_radios(base)
                        self._set_status("Calibration complete", "ready")
                    else:
                        self._set_status(str(point["message"]), "error")
                    return
                if self._calibrating:
                    continue
                self._times.append(self._elapsed)
                self._ys.append(float("nan") if point["y"] is None else float(point["y"]))
                self._cent_ys.append(float("nan") if point["centY"] is None else float(point["centY"]))
            if self._recording:
                remaining = self._audio.sample_rate * 10 - self._recording_samples
                chunk = frame[:remaining]
                self._recording_frames.append(chunk)
                self._recording_samples += chunk.size
                if chunk.size == remaining:
                    self._stop_recording()

        if self._calibrating:
            return
        t = self._elapsed
        # keep only last window
        min_t = t - self._ui.window_seconds
        while self._times and self._times[0] < min_t:
            self._times.pop(0)
            self._ys.pop(0)
            self._cent_ys.pop(0)

        if self._times:
            x = np.array(self._times, dtype=np.float32) - t  # shift so "now" is x=0
            y = np.array(self._ys, dtype=np.float32)
            self._curve.setData(x, y)
            mask = np.isfinite(y)
            if mask.any():
                self._scatter.setData(x[mask], y[mask])
            else:
                self._scatter.setData([], [])
        else:
            self._curve.setData([], [])
            self._scatter.setData([], [])
        if self._cent_curve.isVisible() and self._times:
            cx = np.array(self._times, dtype=np.float32) - t
            cy = np.array(self._cent_ys, dtype=np.float32)
            self._cent_curve.setData(cx, cy)
        elif self._cent_curve.isVisible():
            self._cent_curve.setData([], [])

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        # The filter sees all child and popup events. Never probe hardware here.
        if obj is self and event.type() == QtCore.QEvent.Type.WindowDeactivate:
            self._release_all_notes()
        elif obj is self and event.type() == QtCore.QEvent.Type.WindowActivate:
            self._next_check = 0.0
        if event.type() == QtCore.QEvent.Type.KeyPress:
            if self._handle_key_press(event):
                return True
        elif event.type() == QtCore.QEvent.Type.KeyRelease:
            if self._handle_key_release(event):
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if self._handle_key_press(event):
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self._handle_key_release(event):
            return
        super().keyReleaseEvent(event)

    def _handle_key_press(self, event) -> bool:
        if event.isAutoRepeat() or self._output_busy():
            return False
        focus = QtWidgets.QApplication.focusWidget()
        if isinstance(focus, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox)):
            return False
        degree, octave = self._parse_key_event(event)
        if degree is None:
            return False
        key_id = self._key_id(event)
        if key_id in self._held_keys:
            return True
        freq = self._quantizer.degree_hz(degree, octave=octave)
        if freq is None:
            return False
        try:
            self._synth.start()
        except Exception as exc:
            self._set_status(f"Audio unavailable: {exc}", "error")
            return True
        note_key = f"{degree}:{octave}"
        self._held_keys[key_id] = note_key
        self._synth.note_on(note_key, freq)
        return True

    def _handle_key_release(self, event) -> bool:
        if event.isAutoRepeat():
            return False
        key_id = self._key_id(event)
        note_key = self._held_keys.pop(key_id, None)
        if note_key is None:
            alt_id = ("qt", int(event.key()))
            note_key = self._held_keys.pop(alt_id, None)
        if note_key is None:
            return False
        self._synth.note_off(note_key)
        return True

    def _parse_key_event(self, event) -> tuple[int | None, int]:
        text = event.text()
        symbol_map = {"!": 1, "@": 2, "#": 3, "$": 4, "%": 5, "^": 6, "&": 7}
        if text in symbol_map:
            degree = symbol_map[text]
        elif text and text.isdigit():
            degree = int(text)
            if degree < 1 or degree > 7:
                return None, 0
        else:
            key = event.key()
            if QtCore.Qt.Key.Key_1 <= key <= QtCore.Qt.Key.Key_7:
                degree = int(key - QtCore.Qt.Key.Key_0)
            elif key in self._shift_digit_keys:
                degree = int(self._shift_digit_keys[key])
            else:
                native = int(event.nativeVirtualKey())
                mac_map = {18: 1, 19: 2, 20: 3, 21: 4, 23: 5, 22: 6, 26: 7}
                if sys.platform == "darwin" and native in mac_map:
                    degree = mac_map[native]
                else:
                    return None, 0
        modifiers = event.modifiers()
        if modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier:
            octave = 1
        elif self._control_modifier_active(event):
            octave = -1
        else:
            octave = 0
        return degree, octave

    def _key_id(self, event) -> tuple[str, int]:
        native = int(event.nativeVirtualKey())
        if native:
            return ("native", native)
        return ("qt", int(event.key()))

    def _release_all_notes(self) -> None:
        if not self._held_keys:
            return
        for note_key in list(self._held_keys.values()):
            self._synth.note_off(note_key)
        self._held_keys.clear()

    def _control_modifier_active(self, event) -> bool:
        modifiers = event.modifiers()
        if modifiers & QtCore.Qt.KeyboardModifier.ControlModifier and not (
            modifiers & QtCore.Qt.KeyboardModifier.MetaModifier
        ):
            return True
        if sys.platform == "darwin":
            native = int(event.nativeModifiers())
            if (native & self._NSEVENT_CTRL_MASK) and not (native & self._NSEVENT_CMD_MASK):
                return True
        return False


def main() -> None:
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    screen = app.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        win.resize(min(1800, int(available.width() * 0.96)), min(1000, int(available.height() * 0.94)))
    else:
        win.resize(1600, 900)
    win.show()
    sys.exit(app.exec())
