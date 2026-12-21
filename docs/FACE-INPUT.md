# Face input preview

This optional desktop prototype uses the 3591 webcam and a CPU-only MediaPipe Face Landmarker. It does not use the LLM or add GPU inference. The camera is off until you choose **Start camera**; stopping or closing the preview releases it. Camera frames and landmarks are processed locally in memory and are not saved or sent to the phone or the network.

## Setup

On Linux, from the project folder, run `scripts/install-face-input.sh` once. It installs MediaPipe in a separate environment under `data/face-input-venv` and downloads the face-landmarker model under `data/models/face-input`. Your main speech environment is not modified. Once installed, the camera module works offline.

Open **Face input** in the assistant and choose **Start camera**. Select another camera number if needed. Camera access is visibly indicated in the preview; use **Stop camera** or close the dialog to release it.

## Calibrate gaze or head movement

1. Choose **Iris** or **Head movement**. Changing this choice clears the previous calibration.
2. Select **Calibrate gaze**. Look at the yellow cell in Iris mode, or point your head toward it in Head movement mode, then press **Space** or **Capture target**. Hold that position while capturing.
3. Repeat for the five highlighted cells: top left, top right, center, bottom left, bottom right. Wait briefly between targets so new samples can accumulate.
4. Once calibrated, look at a grid cell and hold for the selected dwell time (0.5–1.5 seconds). The blue highlight shows the estimated cell. A dwell or double blink reports a selection in the preview; look away and back to re-arm dwell.

The camera must see your face clearly. If calibration fails or the highlight is inaccurate, adjust the camera and lighting and calibrate again. Iris tracking can be affected by eyelids, glasses, lighting, head movement and other factors; head movement mode may be easier for some users. The preview is an experimental interaction aid, not medical-grade eye tracking.

## Gestures

- **Double blink:** select the highlighted preview cell.
- **Hold a brow raise:** wake / start listening.
- **Hold the mouth open:** stop the assistant's current speech or reply.

Use **Gesture sensitivity** to adjust the threshold; a higher value requires a stronger detected gesture. Wake and stop are *preview only* unless you explicitly check **Allow facial gestures to start listening or stop the assistant**. Stopping the camera or closing the preview clears that permission. A loss of tracking resets the gesture and dwell state.

Selection is currently limited to the preview grid. There is no system-wide cursor, clicking, or phone-camera control in this first module. It has not been validated with people with cerebral palsy or dysarthria.
