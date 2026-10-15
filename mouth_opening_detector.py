# -*- coding: utf-8 -*-
"""
Created on Fri Jul 31 01:04:44 2020

@author: hp
"""

import cv2
from face_detector import get_face_detector, find_faces
from face_landmarks import get_landmark_model, detect_marks, draw_marks
face_model = get_face_detector()
landmark_model = get_landmark_model()
outer_points = [[49, 59], [50, 58], [51, 57], [52, 56], [53, 55]]
inner_points = [[61, 67], [62, 66], [63, 65]]
font = cv2.FONT_HERSHEY_SIMPLEX


def mouth_distances(shape):
    """Vertical distances between the outer and the inner lip landmark pairs"""
    # landmarks are unsigned, so cast before subtracting to avoid wrapping around
    d_outer = [int(shape[p2][1]) - int(shape[p1][1]) for p1, p2 in outer_points]
    d_inner = [int(shape[p2][1]) - int(shape[p1][1]) for p1, p2 in inner_points]
    return d_outer, d_inner

def is_mouth_open(shape, d_outer, d_inner):
    """Whether the lips are further apart than the recorded closed-mouth distances"""
    outer, inner = mouth_distances(shape)
    cnt_outer = sum(d + 3 < x for d, x in zip(d_outer, outer))
    cnt_inner = sum(d + 2 < x for d, x in zip(d_inner, inner))
    return cnt_outer > 3 and cnt_inner > 2


def mouth_opening_detector(video_path=None):
    """Detect mouth opening in a video file/URL, or the webcam if video_path is None.

    With the webcam, press r to record the closed-mouth distances first.
    With a video, they are recorded from the first frame containing a face.
    """
    webcam = video_path is None
    cap = cv2.VideoCapture(0 if webcam else video_path)

    shape = None
    while(True):
        ret, img = cap.read()
        if not ret:
            cap.release()
            cv2.destroyAllWindows()
            return
        rects = find_faces(img, face_model)
        for rect in rects:
            shape = detect_marks(img, landmark_model, rect)
            draw_marks(img, shape)
            cv2.putText(img, 'Press r to record Mouth distances', (30, 30), font,
                        1, (0, 255, 255), 2)
        cv2.imshow("Output", img)
        key = cv2.waitKey(1) & 0xFF
        if rects and (not webcam or key == ord('r')):
            d_outer, d_inner = mouth_distances(shape)
            break
    cv2.destroyAllWindows()

    while(True):
        ret, img = cap.read()
        if not ret:
            break
        rects = find_faces(img, face_model)
        for rect in rects:
            shape = detect_marks(img, landmark_model, rect)
            draw_marks(img, shape[48:])
            if is_mouth_open(shape, d_outer, d_inner):
                print('Mouth open')
                cv2.putText(img, 'Mouth open', (30, 30), font,
                        1, (0, 255, 255), 2)
            # show the output image with the face detections + facial landmarks
        cv2.imshow("Output", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    import sys
    mouth_opening_detector(sys.argv[1] if len(sys.argv) > 1 else None)  # webcam if no video is given
