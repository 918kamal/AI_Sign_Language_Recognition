
import cv2

print("Starting webcam test...")

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera 0 failed. Trying camera 1...")
    camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Webcam not detected!")
    exit()

print("Webcam connected successfully!")

while True:
    success, frame = camera.read()

    if not success:
        print("Cannot read camera frame")
        break

    frame = cv2.flip(frame, 1)

    cv2.imshow("Webcam Test - Press Q to Exit", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

