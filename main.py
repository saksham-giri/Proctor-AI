import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse


from eye_tracker import track_eye
from head_pose_estimation import detect_head_pose
from mouth_opening_detector import mouth_opening_detector
from person_and_phone import detect_phone_and_person


app = FastAPI()


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/docs")


@app.post("/analyze_video")
def read_root(video_url: str=None):
    """Run all vision checks on video_url, or on the webcam if it is omitted."""
    cap = cv2.VideoCapture(0 if video_url is None else video_url)
    opened = cap.isOpened()
    cap.release()
    if not opened:
        raise HTTPException(status_code=400, detail=f"Could not open video: {video_url or 'webcam'}")

    track_eye(video_url)
    detect_head_pose(video_url)
    mouth_opening_detector(video_url)
    detect_phone_and_person(video_url)


    return {"message": "Success"}
