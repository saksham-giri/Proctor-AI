# Proctor-AI

An automated proctoring system that monitors a candidate through their webcam and microphone. It can proctor live, flagging when the candidate looks or turns away, opens their mouth, leaves, is joined by someone else, uses a phone or talks, and log each violation with when it happened and for how long. It can also analyse recorded videos.

> This is a fork of [Proctoring-AI](https://github.com/vardanagarwal/Proctoring-AI) by Vardan Agarwal, who wrote the original vision and audio checks and the articles linked below. This fork adds [live proctoring](#live-proctoring) with gaze and head tracking calibrated to each candidate, and fixes the scripts so that they run with current versions of Python, TensorFlow and scikit-learn.

## Setup

Requires Python 3.9 to 3.12 (tested with 3.11 on Windows), a webcam and, for the audio checks, a microphone. Run all commands from the project folder, as the models are loaded from `models/` relative to it.

1. Create and activate a virtual environment:
   ```
   python -m venv venv
   .\venv\Scripts\Activate.ps1      # Windows (PowerShell)
   source venv/bin/activate         # macOS and Linux
   ```
2. Install the requirements:
   ```
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. Download the YOLOv3 weights (248 MB), which are too large to keep in the repository. They are needed for detecting phones and counting people, and so by live proctoring and the API:
   ```
   curl -L -o models/yolov3.weights https://pjreddie.com/media/files/yolov3.weights
   ```

The first start takes 15 to 30 seconds while the models load, and TensorFlow prints a lot of warnings, which can be ignored.

## Exam platform (Invigilo)

A web app around the detection engine: candidates sit exams in the browser while a proctor watches them live and reviews the evidence afterwards.

```
python run_server.py --demo                            # first run, with example accounts and an exam
python run_server.py --create-admin you@example.com    # or first run, with your own admin account
python run_server.py                                   # afterwards
```

Open http://localhost:8000. The demo accounts are printed in the terminal. To be a candidate and a proctor at the same time on one computer, sign in to one of them in a private window, as a browser window can only be signed in to one account.

| Role | Can |
| --- | --- |
| Candidate | Take the exams they are enrolled in, after agreeing to be monitored and a camera check |
| Proctor | Watch candidates live, send them messages, end an exam, review flags, mark written answers, sign off |
| Admin | All of that, and create exams and accounts, and delete attempts |

**How it works**

1. The exam page sends up to 4 webcam frames per second to the server, with how loud the microphone is. Sound itself is never sent.
2. `invigilo/engine.py` runs the same checks as live proctoring on the newest frame of each candidate. As before, violations are measured against a calibration made during the camera check, and have to last a second, except for phones.
3. Each violation is stored in a SQLite database with a picture and a clip of up to about 15 seconds. If frames stop arriving for 10 seconds, that is flagged too.
4. The live view shows candidates with the most severe current violation first. Reports have a timeline, a summary and the evidence, and a person confirms or dismisses each flag. Nothing is ever penalised automatically, and candidates don't see their flags.

| File | Contains |
| --- | --- |
| `run_server.py` | Starting the server, demo data and the first admin |
| `invigilo/app.py` | All endpoints, who may use them, and the rules for taking an exam |
| `invigilo/engine.py` | Monitoring several candidates, and saving evidence |
| `invigilo/vision.py` | The detection models |
| `invigilo/reports.py` | Severity, attention score and summary |
| `invigilo/auth.py`, `invigilo/db.py` | Passwords and logins, and the database tables |
| `invigilo/static/` | The web pages, in plain HTML, CSS and JavaScript |

Everything is kept in `invigilo_data/`, which includes pictures of candidates, so it is not committed to git. Delete an attempt in its report to delete its evidence. The endpoints are listed at http://localhost:8000/docs.

**Limits**

- The server only accepts connections from the same computer. Browsers don't allow the webcam on other computers without HTTPS.
- On the laptop it was developed on, one candidate gets about 4 face checks per second and a phone check every 2 seconds. With three candidates it is about 2 face checks per second, and phone checks are at least 5 seconds apart, so a phone shown briefly can be missed.
- There is no lockdown browser, identity check or per-exam sensitivity yet. These are planned for later sprints.

**Tests** use a fake in place of the detection models, so they need no webcam or YOLO weights:

```
pip install -r requirements-dev.txt
python -m pytest tests
```

## Live proctoring

```
python live_proctor.py                     # webcam 0
python live_proctor.py --camera 1          # another webcam
python live_proctor.py --video exam.mp4    # analyse a recording instead
```

A window shows the webcam with a status bar listing the current violations, and each violation is printed in the terminal as it starts. Press `q` to end the session: a summary is printed and the violations are saved to `proctoring_logs/session_<date>_<time>.csv`, with the columns `violation`, `start`, `end` and `duration_s`.

**Calibration.** The session starts by calibrating: the candidate should sit normally, look at the screen with their mouth closed and hold still while the room is quiet. Calibration finishes once their head has been steady for 2 seconds, so fidgeting while settling in doesn't affect it. Looking away and opening the mouth are measured against this, so they work across different faces, glasses and lighting.

**What is flagged:**

| Violation | How it is detected |
| --- | --- |
| Looking left, right, up or down | Iris position within the eyes, compared with calibration |
| Head turned left or right, head down or up | Nose position on the face, compared with calibration |
| Mouth open | Lip distances, compared with calibration |
| No face visible, multiple people | Face detector, and YOLOv3 person count |
| Phone detected | YOLOv3, about once a second |
| Speech / noise detected | Microphone loudness well above the background noise measured at the start |
| Possible spoof (photo/screen) | Face spoofing model, only with `--spoof` as it gives false positives |

A violation has to last at least a second before it is logged, so brief glances are ignored. Phones are logged as soon as they are seen, but only when they are in view: position the camera to show the candidate's hands and desk, not just their face.

**Options:**

| Option | Effect |
| --- | --- |
| `--camera N` | Use webcam N (default 0) |
| `--video FILE` | Analyse a video file instead of the webcam. The microphone is not used. |
| `--min-duration S` | Seconds a violation must last before it is logged (default 1.0) |
| `--no-audio` | Don't monitor the microphone |
| `--spoof` | Also flag faces that look like a photo or a screen |
| `--no-window` | Don't show the video window. Stop with Ctrl+C. |
| `--log-dir DIR` | Where to save the CSV log (default `proctoring_logs`) |

The detection thresholds are constants at the top of `live_proctor.py`. They were tuned on a recording of someone following prompts to look and turn in each direction.

## Analysing a video through the API

`main.py` is a FastAPI server that runs the vision checks on a video:

```
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the interactive API docs. `POST /analyze_video?video_url=<path or URL>` runs eye tracking, head pose estimation, mouth opening detection and person and phone detection on the video, one after another. Each check opens a window on the server and prints its detections to the server's console. The response is `{"message": "Success"}`, or a 400 error if the video can't be opened. Without `video_url` the server's webcam is used, and `q` moves on to the next check. For live monitoring, use [live proctoring](#live-proctoring) instead.

## Individual checks

Each vision check can also be run on its own, on a video or on the webcam if none is given. Press `q` to quit.

```
python eye_tracker.py [video]
python head_pose_estimation.py [video]
python mouth_opening_detector.py [video]   # on the webcam, press r to record the closed mouth first
python person_and_phone.py [video]
python face_spoofing.py                    # webcam only
```

These use the original algorithms described in [Vision](#vision), not the calibrated ones of live proctoring.

## Vision

### Face detection
Earlier, Dlib's frontal face HOG detector was used to find faces. However, it did not give very good results. In [face_detection](face_detection) different face detection models are compared and OpenCV's DNN module provides best result and the results are present in [this article](https://towardsdatascience.com/face-detection-models-which-to-use-and-why-d263e82c302c?source=friends_link&sk=c9e2807cf216115d7bb5a9b827bb26f8).

It is implemented in `face_detector.py` and is used for tracking eyes, mouth opening detection, head pose estimation, and face spoofing.

An additional quantized model is also added for face detector as described in [Issue 14](https://github.com/vardanagarwal/Proctoring-AI/issues/14). This can be used by setting the parameter `quantized` as True when calling the `get_face_detector()`. On quick testing the normal version gave ~17.5 FPS while the quantized version gave ~19.5 FPS. This would be especially useful when deploying on edge devices due to it being uint8 quantized.

### Facial Landmarks
Earlier, Dlib's facial landmarks model was used but it did not give good results when face was at an angle. Now, a model provided in this [repository](https://github.com/yinguobing/cnn-facial-landmark) is used. A comparison between them and the reason for choosing the new Tensorflow based model is shown in this [article](https://towardsdatascience.com/robust-facial-landmarks-for-occluded-angled-faces-925e465cbf2e?source=friends_link&sk=505eb1101576227f4c38474092dd4c22).

It is implemented in `face_landmarks.py` and is used for tracking eyes, mouth opening detection, and head pose estimation. If you want to use dlib models then check out the original repository's [old_master branch](https://github.com/vardanagarwal/Proctoring-AI/tree/old_master).

### Eye tracking
`eye_tracker.py` tracks the eyes and reports if the candidate is looking left, right or up. A detailed explanation is provided in this [article](https://towardsdatascience.com/real-time-eye-tracking-using-opencv-and-dlib-b504ca724ac6?source=friends_link&sk=d9db46e2f41258c6c23d18792775d2a5), although it was written using dlib.

It finds the eyeball with a fixed brightness threshold, which depends heavily on lighting and fails with some glasses. Live proctoring instead uses `iris_position()`, which takes the darkest pixels of each eye as the iris and compares their position with the candidate's calibration.

![eye tracking](gifs/1.gif)

### Mouth Opening Detection
`mouth_opening_detector.py` checks if the candidate opens their mouth during the exam, compared with the distances between their lips recorded at the start. Its explanation can be found in the [main article](https://towardsdatascience.com/automating-online-proctoring-using-ai-e429086743c8?source=friends_link&sk=fbc385d1a8c55628a916dc714747f276).

![Mouth opening detection](gifs/2.gif)

### Person counting and mobile phone detection
`person_and_phone.py` counts people and detects mobile phones using YOLOv3 in TensorFlow 2. It is explained in this [article](https://medium.com/analytics-vidhya/count-people-in-webcam-using-yolov3-tensorflow-f407679967d5?source=friends_link&sk=95ae7a010eeef429a407a7a2de2ff8ec).

![person counting and phone detection](gifs/3.gif)

### Head pose estimation
`head_pose_estimation.py` finds where the head is facing. An explanation is provided in this [article](https://towardsdatascience.com/real-time-head-pose-estimation-in-python-e52db1bc606a?source=friends_link&sk=0bae01db2759930197bfd33777c9eaf4).

Live proctoring instead uses `head_offsets()`, the position of the nose between the sides of the jaw and between the eyes and the chin, compared with the candidate's calibration, as it changes far more reliably when the head turns.

![head pose estimation](gifs/4.gif)

### Face spoofing
`face_spoofing.py` checks whether the face is real or a photograph or image. An explanation is provided in this [article](https://medium.com/visionwizard/face-spoofing-detection-in-python-e46761fe5947). The model and working is taken from this Github [repo](https://github.com/ee09115/spoofing_detection).

The model (`models/face_spoofing.pkl`) was saved with scikit-learn 0.19 and can't be loaded by current versions, so the scripts use `models/face_spoofing_sklearn15.pkl`, a copy converted by `models/convert_face_spoofing_pkl.py`. Its accuracy is not good.

![face spoofing](gifs/5.gif)

### FPS obtained

Measured by the original author on an Intel i5:

Functionality | FPS
--- | ---
Eye Tracking | 7.1
Mouth Detection | 7.2
Person and Phone Detection | 1.3
Head Pose Estimation | 8.5
Face Spoofing | 6.9

Live proctoring runs all the checks at once, and prints how many frames per second it analysed at the end of each session.

## Audio

```
python audio_part.py
```

It records 30 seconds from the microphone and compares what was said with the question paper:
1. Audio is recorded in 10 second chunks and converted to text using Google's speech recognition API, which needs an internet connection. A separate thread calls the API so that recording isn't interrupted, appending the text to `test.txt`.
2. Using NLTK, the stopwords are removed from `test.txt` and from the question paper, which must be saved as `paper.txt` in the project folder. The words they have in common are printed for the proctor. The NLTK data is downloaded on the first run.

Speech to text might not work well for all dialects.

## Models

| File | Used for |
| --- | --- |
| `models/res10_300x300_ssd_iter_140000.caffemodel`, `models/deploy.prototxt` | Face detection |
| `models/opencv_face_detector_uint8.pb`, `models/opencv_face_detector.pbtxt` | Quantized face detection (optional) |
| `models/pose_model/` | Facial landmarks |
| `models/yolov3.weights` (download, see [Setup](#setup)), `models/classes.TXT` | People and phone detection |
| `models/face_spoofing_sklearn15.pkl` | Face spoofing |

`coco models/` holds a TFLite MobileNet SSD model, `face_detection/` the face detection comparison and `eye_tracking/` sample videos for eye tracking. None of them are needed to run the project.

The facial landmarks model was trained on datasets for non-commercial use, so it may not be allowed in commercial products.

## Troubleshooting

- **`Could not read from camera 0`**: try `--camera 1`, and close other apps that are using the webcam.
- **`No such file or directory: 'models/yolov3.weights'`**: download the weights, see [Setup](#setup).
- **Phones are never detected**: the phone has to be in view of the camera; make sure the camera shows the desk.
- **Looking away is flagged all the time, or never**: restart the session and hold still, looking at the screen, while it calibrates.
- **Speech / noise is flagged in a quiet room**: run with `--no-audio`.

## To do
1. ~~Replace the HOG based descriptor by OpenCV's DNN modules Caffe model and it will also solve the issues created by side faces and occlusion.~~
2. ~~Replace the dlib based facial landmarks with the CNN based facial landmarks as used in head_pose_detector.~~
3. Make a better face spoofing model as the accuracy is not good currently.
4. Use a smaller and faster model inplace of YOLOv3 that can give good FPS on a CPU.
5. Add a vision based functionality: face recognition such that no one else replaces the candidate and gives the exam midway.
6. Add a vision based functionality: id-card verification.
7. ~~Update README with videos of each functionality and the FPS obtained.~~
8. ~~Add documentation (docstring) in functions in codes.~~
9. ~~Run all the checks together on a live webcam and log the violations.~~

## Contributing

If you have any other ideas or do any step of the to do, consider making a pull request. Please update the README as well in the pull request.

## Support the original author
<a href="https://www.buymeacoffee.com/vardan" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/default-orange.png" alt="Buy Me A Coffee" height="41" width="174"></a>
