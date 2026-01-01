import cv2

from video_reader import VideoReader
from detector import ObjectDetector


def main():
    video_path = "data/raw_videos/sample.mp4"
    model_path = "models/detector.pt"

    # 1280x720 to match our config idea
    reader = VideoReader(video_path, width=1280, height=720)
    detector = ObjectDetector(model_path)

    for frame_idx, frame, timestamp in reader:
        detections = detector.detect(frame)

        print(f"Frame {frame_idx}: {len(detections)} objects detected")

        # OPTIONAL: draw boxes and show
        for det in detections:
            x1, y1, x2, y2 = map(int, det["bbox"])
            cls = det["class_name"]
            conf = det["conf"]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{cls} {conf:.2f}",
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1)

        cv2.imshow("Detections (press Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
