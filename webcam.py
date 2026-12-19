import cv2, time
from ultralytics import YOLO

model = YOLO("best.pt")
cap = cv2.VideoCapture(0)          # try 1 if the window stays black
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
conf = 0.25
prev = time.time()
fullscreen = False

win = "Crop vs Weed"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)   # resizable window
cv2.resizeWindow(win, 1280, 720)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    result = model.predict(frame, conf=conf, imgsz=640, verbose=False)[0]
    annotated = result.plot()

    now = time.time()
    fps = 1 / (now - prev)
    prev = now
    cv2.putText(annotated, f"conf={conf:.2f}  fps={fps:.1f}  (+/- conf, f fullscreen, q quit)",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow(win, annotated)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("f"):
        fullscreen = not fullscreen
        cv2.setWindowProperty(
            win, cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    elif key == ord("+") or key == ord("="):
        conf = min(0.9, conf + 0.05)
    elif key == ord("-"):
        conf = max(0.05, conf - 0.05)

cap.release()
cv2.destroyAllWindows()