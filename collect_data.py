import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp

DATA_FILE = Path("data/landmarks.csv")

HEADER = ["label"] + [
    f"p{i}_{axis}"
    for i in range(21)
    for axis in ("x", "y", "z")
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--samples", type=int, default=150)
    args = parser.parse_args()

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not DATA_FILE.exists()

    mp_hands = mp.solutions.hands
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise SystemExit("Webcam not detected.")

    saved = 0

    with DATA_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if new_file:
            writer.writerow(HEADER)

        with mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        ) as hands:

            while saved < args.samples:
                success, frame = camera.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]

                    mp.solutions.drawing_utils.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS
                    )

                    cv2.putText(
                        frame,
                        "Hand detected - Press S",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                else:
                    cv2.putText(
                        frame,
                        "Show your hand",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                cv2.putText(
                    frame,
                    f"{args.label}: {saved}/{args.samples}",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.imshow("Sign Language Collection", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord("s") and result.multi_hand_landmarks:
                    values = []

                    for point in result.multi_hand_landmarks[0].landmark:
                        values.extend([point.x, point.y, point.z])

                    writer.writerow([args.label] + values)
                    f.flush()
                    saved += 1

    camera.release()
    cv2.destroyAllWindows()

    print(f"Saved {saved} samples for {args.label}")


if __name__ == "__main__":
    main()
