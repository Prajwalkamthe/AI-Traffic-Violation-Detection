import cv2


class VideoReader:
    """
    Iterates over a video and yields:
    (frame_index, resized_frame, timestamp_in_seconds)
    """

    def __init__(self, video_path, width, height):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")

        self.width = width
        self.height = height
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0

    def __iter__(self):
        frame_idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break

            frame = cv2.resize(frame, (self.width, self.height))
            timestamp = frame_idx / self.fps

            yield frame_idx, frame, timestamp
            frame_idx += 1

        self.cap.release()
