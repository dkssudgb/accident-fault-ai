"""파이프라인 검증: FFmpeg 정규화 -> YOLO 추적 -> 박스 JSON.

사용법:
    python eval/verify_pipeline.py <영상경로> [시작초]

출력:
    data/work/clip.mp4        정규화된 10초 클립 (15fps)
    data/work/boxes.json      프레임별 박스
    data/work/preview.jpg     박스를 그린 중간 프레임 (눈으로 확인용)
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

FPS = 15
DURATION = 10
WIDTH = 1280
# GPU용 기본값. NVIDIA GPU 없이 CPU로 돌리면 느리므로 "yolo11n.pt"로 바꾸세요
# (n은 m 대비 계산량 약 1/10이지만 작은 객체를 더 놓칠 수 있음)
MODEL = "yolo11m.pt"
OUT = Path("data/work")


def normalize(src: Path, start: float) -> Path:
    """사고 구간을 15fps / 가로 1280 / 10초 클립으로 통일한다."""
    clip = OUT / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-ss", str(start), "-i", str(src), "-t", str(DURATION),
         "-r", str(FPS), "-vf", f"scale={WIDTH}:-2",
         "-c:v", "libx264", str(clip)],
        check=True,
    )
    return clip


def track(clip: Path) -> list[dict]:
    """프레임별 {id, cls, box, conf} 목록을 만든다."""
    model = YOLO(MODEL)
    results = model.track(
        str(clip), tracker="bytetrack.yaml", persist=True, stream=True, verbose=False
    )

    frames = []
    for i, r in enumerate(results):
        objects = []
        for b in r.boxes:
            objects.append({
                "id": int(b.id.item()) if b.id is not None else None,
                "cls": model.names[int(b.cls.item())],
                "box": [round(v, 1) for v in b.xyxy[0].tolist()],
                "conf": round(float(b.conf.item()), 3),
            })
        frames.append({"frame": i, "objects": objects})

        # 중간 프레임 하나는 박스를 그려 저장 (WSL에 GUI가 없으므로 파일로 확인)
        if i == FPS * DURATION // 2:
            cv2.imwrite(str(OUT / "preview.jpg"), r.plot())

    return frames


def summarize(frames: list[dict]) -> None:
    classes = Counter(o["cls"] for f in frames for o in f["objects"])
    ids = {o["id"] for f in frames for o in f["objects"] if o["id"] is not None}
    per_frame = [len(f["objects"]) for f in frames]

    print(f"프레임 수      : {len(frames)}  (기대값 {FPS * DURATION})")
    print(f"추적 ID 개수   : {len(ids)}")
    print(f"프레임당 객체  : 평균 {sum(per_frame) / max(len(per_frame), 1):.1f}, "
          f"최대 {max(per_frame, default=0)}")
    print(f"클래스 분포    : {dict(classes)}")
    print(f"결과           : {OUT}/boxes.json, {OUT}/preview.jpg")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("사용법: python eval/verify_pipeline.py <영상경로> [시작초]")

    src = Path(sys.argv[1])
    start = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    if not src.exists():
        sys.exit(f"영상을 찾을 수 없습니다: {src}")

    OUT.mkdir(parents=True, exist_ok=True)

    clip = normalize(src, start)
    frames = track(clip)
    (OUT / "boxes.json").write_text(
        json.dumps(frames, ensure_ascii=False), encoding="utf-8"
    )
    summarize(frames)


if __name__ == "__main__":
    main()