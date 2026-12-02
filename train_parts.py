# -*- coding: utf-8 -*-
"""YOLOv10n 汽车零件缺陷正式训练（100 epochs）。

在 yolov10-main 目录下运行：
    ..\.venv\Scripts\python.exe train_parts.py
"""

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main() -> None:
    model = YOLO(str(ROOT / "dataset" / "yolov10n.yaml"))
    model.train(
        data=str(ROOT / "dataset" / "mydata.yaml"),
        epochs=100,
        batch=8,
        imgsz=640,
        device=0,
        workers=0,
        optimizer="AdamW",
        lr0=0.001,
        project=str(ROOT / "runs" / "detect"),
        name="parts_v10n_100e",
        exist_ok=True,
        patience=50,
        seed=0,
        plots=True,
        val=True,
        close_mosaic=10,
    )


if __name__ == "__main__":
    main()
