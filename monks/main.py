import cv2
import mediapipe as mp
import numpy as np
import os
import math

# --- Setup MediaPipe ---
mp_face_mesh = mp.solutions.face_mesh
mp_face_det = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
mp_hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# --- Load reference images (image1..image4) ---
reference_folder = "photos"
reference_images = []
for i in range(1, 5):
    path = os.path.join(reference_folder, f"image{i}.jpg")
    if os.path.exists(path):
        reference_images.append(cv2.imread(path))
    else:
        reference_images.append(None)

# --- Helper functions ---

def is_middle_finger_up(hand_landmarks):
    tips = [8, 12, 16, 20]
    fingers = []
    for tip in tips:
        fingers.append(1 if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y else 0)
    return fingers[1] == 1 and all(f == 0 for i, f in enumerate(fingers) if i != 1)

def is_pointer_on_mouth_side(hand_landmarks, face_detections, img_w, img_h):
    if not face_detections:
        return False
    idx = hand_landmarks.landmark[8]
    ix, iy = idx.x * img_w, idx.y * img_h
    for det in face_detections:
        bbox = det.location_data.relative_bounding_box
        x, y, w, h = bbox.xmin * img_w, bbox.ymin * img_h, bbox.width * img_w, bbox.height * img_h
        mouth_y = y + h * 0.75
        mouth_left_x = x + w * 0.35
        mouth_right_x = x + w * 0.65
        dist_left = math.hypot(ix - mouth_left_x, iy - mouth_y)
        dist_right = math.hypot(ix - mouth_right_x, iy - mouth_y)
        if dist_left < w * 0.15 or dist_right < w * 0.15:
            return True
    return False

def is_tongue_out(frame, face_landmarks, img_w, img_h):
    try:
        top_lip = face_landmarks.landmark[13]
        bottom_lip = face_landmarks.landmark[14]
        left_lip = face_landmarks.landmark[61]
        right_lip = face_landmarks.landmark[291]
    except:
        return False

    mouth_h = abs(bottom_lip.y - top_lip.y)
    mouth_w = abs(right_lip.x - left_lip.x)
    ratio = mouth_h / mouth_w if mouth_w != 0 else 0

    x_min = int(min(left_lip.x, right_lip.x) * img_w)
    x_max = int(max(left_lip.x, right_lip.x) * img_w)
    y_min = int(min(top_lip.y, bottom_lip.y) * img_h) - 6
    y_max = int(max(top_lip.y, bottom_lip.y) * img_h) + 6
    x_min, x_max = max(0, x_min), min(img_w, x_max)
    y_min, y_max = max(0, y_min), min(img_h, y_max)

    if y_max - y_min <= 0 or x_max - x_min <= 0:
        return False

    mouth_roi = frame[y_min:y_max, x_min:x_max]
    if mouth_roi.size == 0:
        return False

    hsv = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2HSV)
    lower1 = np.array([140, 30, 60])
    upper1 = np.array([180, 255, 255])
    lower2 = np.array([0, 30, 60])
    upper2 = np.array([20, 255, 255])
    mask = cv2.bitwise_or(cv2.inRange(hsv, lower1, upper1), cv2.inRange(hsv, lower2, upper2))

    tongue_ratio = np.sum(mask > 0) / mask.size
    return (ratio > 0.20 and tongue_ratio > 0.12)

def is_big_toothy_smile(frame, face_landmarks, img_w, img_h):
    """Detect a smile with visible teeth"""
    try:
        left_mouth = face_landmarks.landmark[61]
        right_mouth = face_landmarks.landmark[291]
        top_lip = face_landmarks.landmark[13]
        bottom_lip = face_landmarks.landmark[14]
    except:
        return False

    mouth_w = abs(right_mouth.x - left_mouth.x)
    mouth_h = abs(bottom_lip.y - top_lip.y)
    if mouth_h == 0:
        return False
    smile_ratio = mouth_w / mouth_h

    x_min = int(min(left_mouth.x, right_mouth.x) * img_w)
    x_max = int(max(left_mouth.x, right_mouth.x) * img_w)
    y_min = int(min(top_lip.y, bottom_lip.y) * img_h) - 6
    y_max = int(max(top_lip.y, bottom_lip.y) * img_h) + 6
    x_min, x_max = max(0, x_min), min(img_w, x_max)
    y_min, y_max = max(0, y_min), min(img_h, y_max)

    if y_max - y_min <= 0 or x_max - x_min <= 0:
        return False

    mouth_roi = frame[y_min:y_max, x_min:x_max]
    if mouth_roi.size == 0:
        return False

    gray = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
    white_ratio = np.sum(th > 0) / th.size

    return (smile_ratio > 3.0 and white_ratio > 0.02)

# --- Camera start ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ No camera found.")
    exit()
print("✅ Camera running... (press 'q' to quit)")

trail_points = []

# Use FaceMesh for landmarks (no dots drawn)
with mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5) as face_mesh:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_h, img_w = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_det_res = mp_face_det.process(frame_rgb)
        face_mesh_res = face_mesh.process(frame_rgb)
        hands_res = mp_hands.process(frame_rgb)

        result_img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        detected = False

        hands_present = hands_res.multi_hand_landmarks is not None
        if hands_present:
            for hand_landmarks in hands_res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)
                idx = hand_landmarks.landmark[8]
                ix, iy = int(idx.x * img_w), int(idx.y * img_h)
                cv2.circle(frame, (ix, iy), 8, (255, 0, 0), -1)
                trail_points.append((ix, iy))
                if len(trail_points) > 20:
                    trail_points.pop(0)
                for i in range(1, len(trail_points)):
                    cv2.line(frame, trail_points[i-1], trail_points[i], (255, 255, 0), 2)

                if is_pointer_on_mouth_side(hand_landmarks, face_det_res.detections if face_det_res else None, img_w, img_h) and reference_images[0] is not None:
                    result_img = cv2.resize(reference_images[0], (img_w, img_h))
                    detected = True
                    break

                if is_middle_finger_up(hand_landmarks) and reference_images[1] is not None:
                    result_img = cv2.resize(reference_images[1], (img_w, img_h))
                    detected = True
                    break

        if not detected and face_mesh_res.multi_face_landmarks:
            for face_landmarks in face_mesh_res.multi_face_landmarks:
                if is_tongue_out(frame, face_landmarks, img_w, img_h) and reference_images[2] is not None:
                    result_img = cv2.resize(reference_images[2], (img_w, img_h))
                    detected = True
                    break

            if not detected and not hands_present:
                for face_landmarks in face_mesh_res.multi_face_landmarks:
                    if is_big_toothy_smile(frame, face_landmarks, img_w, img_h) and reference_images[3] is not None:
                        result_img = cv2.resize(reference_images[3], (img_w, img_h))
                        detected = True
                        break

        if not detected:
            result_img = np.zeros((img_h, img_w, 3), dtype=np.uint8)

        cv2.imshow("Live Camera", frame)
        cv2.imshow("Result", result_img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
