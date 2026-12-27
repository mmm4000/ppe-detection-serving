import argparse
from pathlib import Path

import cv2
import fiftyone as fo
import httpx


def _to_fo_detections(
    detections: list[dict], width: int, height: int
) -> fo.Detections:
    """將 API 回傳的 (x1, y1, x2, y2) 轉為 FiftyOne 正規化 [x, y, w, h] 格式。"""
    fo_dets: list[fo.Detection] = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        bbox_norm = [
            x1 / width,
            y1 / height,
            (x2 - x1) / width,
            (y2 - y1) / height,
        ]
        helmet = det["helmet"]
        vest = det["vest"]

        # 組合易讀的主標籤，同時保留細部屬性供側邊欄過濾
        status_tag = "VIOLATION" if det["is_violation"] else "COMPLIANT"
        fo_dets.append(
            fo.Detection(
                label=status_tag,
                bounding_box=bbox_norm,
                confidence=min(helmet["confidence"], vest["confidence"]),
                helmet_label=helmet["label"],
                helmet_conf=helmet["confidence"],
                vest_label=vest["label"],
                vest_conf=vest["confidence"],
                is_violation=det["is_violation"],
            )
        )
    return fo.Detections(detections=fo_dets)


def visualize_images(
    image_dir: Path, api_url: str, dataset_name: str = "ppe-image-eval"
) -> fo.Dataset:
    if fo.dataset_exists(dataset_name):
        fo.delete_dataset(dataset_name)
    dataset = fo.Dataset(dataset_name)

    image_paths = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    samples: list[fo.Sample] = []

    with httpx.Client(timeout=30.0) as client:
        for img_path in image_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            resp = client.post(
                f"{api_url}/predict",
                files={"file": (img_path.name, img_path.read_bytes(), "image/jpeg")},
            )
            resp.raise_for_status()
            data = resp.json()

            sample = fo.Sample(filepath=str(img_path.resolve()))
            sample["ppe_predictions"] = _to_fo_detections(data["detections"], w, h)
            sample["person_count"] = data["person_count"]
            samples.append(sample)

    dataset.add_samples(samples)
    return dataset


def visualize_video(
    video_path: Path,
    api_url: str,
    max_frames: int = 150,
    dataset_name: str = "ppe-video-eval",
) -> fo.Dataset:
    if fo.dataset_exists(dataset_name):
        fo.delete_dataset(dataset_name)
    dataset = fo.Dataset(dataset_name)

    sample = fo.Sample(filepath=str(video_path.resolve()))
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_idx = 1  # FiftyOne 影片幀索引從 1 開始
    with httpx.Client(timeout=30.0) as client:
        while cap.isOpened() and frame_idx <= max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            ok_enc, buf = cv2.imencode(".jpg", frame)
            if not ok_enc:
                frame_idx += 1
                continue

            resp = client.post(
                f"{api_url}/predict",
                files={"file": (f"frame_{frame_idx}.jpg", buf.tobytes(), "image/jpeg")},
            )
            resp.raise_for_status()
            data = resp.json()

            sample.frames[frame_idx]["ppe_predictions"] = _to_fo_detections(
                data["detections"], w, h
            )
            frame_idx += 1

    cap.release()
    dataset.add_sample(sample)
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 FiftyOne 視覺化 PPE API 推論結果")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--image-dir", type=Path, default=Path("data/sample_public"))
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=150)
    args = parser.parse_args()

    if args.video is not None:
        dataset = visualize_video(args.video, args.api_url, args.max_frames)
    else:
        dataset = visualize_images(args.image_dir, args.api_url)

    session = fo.launch_app(dataset)
    session.wait()


if __name__ == "__main__":
    main()