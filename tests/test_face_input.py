"""Deterministic tests for face input; no webcam or MediaPipe needed."""
from types import SimpleNamespace

import numpy as np
import pytest

from voice_assistant.accessibility.face_input import DwellSelector, FacialGestures, GazeCalibration, iris_ratios


def test_iris_ratios_and_missing_eyes():
    p = [SimpleNamespace(x=.5, y=.5) for _ in range(478)]
    for a, b, top, bottom, iris in ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473)):
        p[a] = SimpleNamespace(x=.3, y=.5); p[b] = SimpleNamespace(x=.7, y=.5)
        p[top] = SimpleNamespace(x=.5, y=.4); p[bottom] = SimpleNamespace(x=.5, y=.6)
        p[iris] = SimpleNamespace(x=.5, y=.5)
    assert iris_ratios(p) == pytest.approx((.5, .5, .5, .5))
    with pytest.raises(ValueError): iris_ratios(p[:100])
    p[133] = p[33]
    with pytest.raises(ValueError): iris_ratios(p)


def test_gaze_calibration_maps_and_rejects_degenerate_or_nan():
    c = GazeCalibration()
    points = [(.2,.2),(.8,.2),(.5,.5),(.2,.8),(.8,.8)]
    for x,y in points:c.add((x,y),((x-.2)/.6,(y-.2)/.6))
    c.fit()
    assert c.map((.5,.5)) == pytest.approx((.5,.5))
    assert c.map((float('nan'),.5)) is None
    assert c.map((5.,5.)) is None  # far-out gaze must not select an edge cell
    broken = GazeCalibration()
    for _ in range(5):broken.add((.5,.5),(.5,.5))
    with pytest.raises(ValueError):broken.fit()
    with pytest.raises(ValueError):broken.add((float('nan'),0),(0,0))


def test_dwell_fires_once_requires_stability_and_resets_on_loss():
    d = DwellSelector(dwell_s=.5)
    assert d.update(0,0) == (0.,False)
    assert not d.update(0,.3)[1]
    assert d.update(0,.51)[1]
    assert not d.update(0,.7)[1]
    assert not d.update(1,.8)[1]
    assert d.update(None,.9) == (0.,False)
    assert not d.update(1,1.)[1]
    assert not d.update(1,2.)[1]  # long frame gap resets dwell
    assert d.update(1,float('nan')) == (0.,False)


def test_double_blink_must_be_two_distinct_blinks_and_resets_when_lost():
    d = FacialGestures()
    closed={'eyeBlinkLeft':.9,'eyeBlinkRight':.9};opened={'eyeBlinkLeft':0.,'eyeBlinkRight':0.}
    assert d.update(closed,0.)==[]
    assert d.update(opened,.15)==[]
    assert d.update(closed,.35)==[]
    assert d.update(opened,.5)==['select']
    assert d.update(opened,.6)==[]
    d.update(closed,.7);d.update(opened,.85);d.update(None,.9)
    d.update(closed,1.);assert d.update(opened,1.15)==[]


def test_brow_and_mouth_need_hold_latch_and_rearm():
    d=FacialGestures(hold_s=.6);up={'browInnerUp':.9,'jawOpen':.9}
    assert d.update(up,0)==[] and d.update(up,.3)==[]
    assert d.update(up,.61)==['wake','stop']
    assert d.update(up,.8)==[]
    d.update({},.9)
    assert d.update(up,1.)==[] and d.update(up,1.3)==[]
    assert d.update(up,1.61)==['wake','stop']
    assert d.update({'jawOpen':float('nan')},1.7)==[]


def test_missing_iris_does_not_prevent_blink_detection():
    from voice_assistant.ui.face_dialog import FaceInputDialog
    # Regression: blink blendshapes remain useful when eyes are too closed for iris ratios.
    detector=FacialGestures()
    assert detector.update({'eyeBlinkLeft':.9,'eyeBlinkRight':.9},0)==[]
    assert detector.update({'eyeBlinkLeft':0,'eyeBlinkRight':0},.15)==[]
    assert detector.update({'eyeBlinkLeft':.9,'eyeBlinkRight':.9},.3)==[]
    assert detector.update({'eyeBlinkLeft':0,'eyeBlinkRight':0},.45)==['select']


def test_preview_never_emits_assistant_actions_unless_armed(qtbot, monkeypatch):
    from voice_assistant.ui.face_dialog import FaceInputDialog
    d=FaceInputDialog();qtbot.addWidget(d)
    actions=[];d.action.connect(actions.append)
    t=[0.];monkeypatch.setattr('voice_assistant.ui.face_dialog.time.monotonic',lambda:t[0])
    packet={'type':'frame','face':True,'head':[.5,.5],'gaze':None,'shapes':{'jawOpen':.9}}
    for x in (0.,.3,.61):t[0]=x;d._handle_packet(packet)
    assert actions==[] and 'preview only' in d.event_label.text()
    d.gestures.reset();d.arm.setChecked(True)
    for x in (1.,1.3,1.61):t[0]=x;d._handle_packet(packet)
    assert actions==['stop']
    d.close()


def test_camera_error_is_preserved_after_worker_exits(qtbot):
    from voice_assistant.ui.face_dialog import FaceInputDialog
    d=FaceInputDialog();qtbot.addWidget(d)
    d._handle_packet({'type':'error','message':'Could not open camera 7.'})
    d._finished(2,None)
    assert d.status.text()=='Could not open camera 7.'
    assert not d.arm.isChecked()
    d.close()


def test_preview_can_close_reopen_and_reports_camera_errors(qtbot):
    from voice_assistant.ui.face_dialog import FaceInputDialog
    d=FaceInputDialog();qtbot.addWidget(d)
    d.show();assert d._watchdog.isActive()
    d.close();assert not d._watchdog.isActive()
    d.show();assert d._watchdog.isActive()
    d._handle_packet({'type':'frame','face':False})
    assert 'no face detected' in d.status.text()
    d._handle_packet({'type':'frame','face':True,'gaze':[.5,.5],'shapes':{}})
    d.status.setText('Calibration failed; retry')
    d._handle_packet({'type':'frame','face':True,'gaze':[.5,.5],'shapes':{}})
    assert d.status.text()=='Calibration failed; retry'
    d.close()


def test_calibrated_preview_selects_after_dwell_once_and_resets_on_loss(qtbot, monkeypatch):
    from voice_assistant.ui.face_dialog import FaceInputDialog
    d=FaceInputDialog();qtbot.addWidget(d)
    for p in ((.2,.2),(.8,.2),(.5,.5),(.2,.8),(.8,.8)):d.calibration.add(p,p)
    d.calibration.fit();d.dwell.setValue(.5)
    t=[0.];monkeypatch.setattr('voice_assistant.ui.face_dialog.time.monotonic',lambda:t[0])
    packet={'type':'frame','face':True,'gaze':[.5,.5],'shapes':{}}
    for x in (0.,.2,.4,.6):t[0]=x;d._handle_packet(packet)
    assert 'Selected Center (dwell)' in d.event_label.text()
    d.event_label.setText('cleared')
    t[0]=.7;d._handle_packet(packet);assert d.event_label.text()=='cleared'
    t[0]=.8;d._handle_packet({'type':'frame','face':False})
    for x in (.9,1.1,1.3,1.5):t[0]=x;d._handle_packet(packet)
    assert 'Selected Center (dwell)' in d.event_label.text()
    d.close()


def test_single_eye_blink_and_stale_samples_do_not_trigger_select():
    detector=FacialGestures()
    for t in (0.,.2,.4):
        assert detector.update({'eyeBlinkLeft':.9,'eyeBlinkRight':0.},t)==[]
    detector.update({'eyeBlinkLeft':.9,'eyeBlinkRight':.9},.5)
    assert detector.update({'eyeBlinkLeft':0.,'eyeBlinkRight':0.},1.2)==[]


def test_dwell_rejects_invalid_configuration_and_clock_reversal():
    with pytest.raises(ValueError):DwellSelector(.4)
    with pytest.raises(ValueError):DwellSelector(1.6)
    detector=DwellSelector(.5)
    detector.update(2,10.)
    assert detector.update(2,9.) == (0.,False)


def test_gesture_frame_gap_requires_a_fresh_hold():
    detector=FacialGestures(hold_s=.6)
    held={'jawOpen':.9}
    assert detector.update(held,0.)==[]
    assert detector.update(held,.3)==[]
    assert detector.update(held,.61)==['stop']
    assert detector.update(held,1.3)==[]  # missing frames reset the old latch and timer
    assert detector.update(held,1.6)==[]
    assert detector.update(held,1.91)==['stop']


def test_stop_camera_clears_frame_timer_so_watchdog_does_not_overwrite_status(qtbot, monkeypatch):
    from voice_assistant.ui.face_dialog import FaceInputDialog
    d = FaceInputDialog(); qtbot.addWidget(d)
    t = [10.]
    monkeypatch.setattr('voice_assistant.ui.face_dialog.time.monotonic', lambda: t[0])
    d._handle_packet({'type': 'frame', 'face': True, 'gaze': [.5, .5], 'shapes': {}})
    d._stop_camera()
    t[0] = 12.
    d._check_frame_timeout()
    assert d.status.text() == 'Camera off.'
    d.close()
