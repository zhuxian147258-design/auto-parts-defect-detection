# -*- coding: utf-8 -*-
"""命令行推理示例：对单张图片 / 文件夹 / 视频逐帧检测。

用法：
    python dataset/ppredict.py --source path/to/image.jpg
    python dataset/ppredict.py --source path/to/images_dir --weights runs/detect/parts_v10n_100e/weights/best.pt
    python dataset/ppredict.py --source path/to/video.mp4

权重默认取 runs/detect/parts_v10n_100e/weights/best.pt，不存在时回退到通用 yolov10n.pt。
按 Esc 退出视频窗口。
"""

import argparse
import glob
import os
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def parse_args():
    parser = argparse.ArgumentParser(description="零件缺陷检测命令行推理")
    parser.add_argument("--source", required=True, help="图片、图片文件夹或视频路径")
    parser.add_argument(
        "--weights",
        default=str(ROOT.parent / "runs" / "detect" / "parts_v10n_100e" / "weights" / "best.pt"),
        help="权重路径，默认使用 100 轮训练的 best.pt",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    return parser.parse_args()


def load_model(weights):
    if not os.path.exists(weights):
        print(f"[warn] 未找到权重 {weights}，回退到通用 yolov10n.pt（仅用于跑通流程）")
        return YOLO("yolov10n.pt")
    return YOLO(weights)


def image_load(model, image_path, conf, iou):
    frame = cv2.imread(image_path)
    res = model(frame, conf=conf, iou=iou)
    ann = res[0].plot()
    cv2.imshow("yolov10_image", ann)
    cv2.waitKey(0)
    boxes = res[0].boxes
    if boxes is not None:
        print(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy())


def images_load(model, images_path, conf, iou):
    imgs = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        imgs.extend(glob.glob(os.path.join(images_path, pattern)))
    print(f"共 {len(imgs)} 张图片")
    for img in imgs:
        model.predict(img, conf=conf, iou=iou, save=True)


def video_load(model, video_path, conf, iou):
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        res = model(frame, conf=conf, iou=iou)
        cv2.imshow("yolov10_video", res[0].plot())
        if cv2.waitKey(1) == 27:  # Esc
            break
    cv2.destroyAllWindows()
    cap.release()


def main():
    args = parse_args()
    model = load_model(args.weights)
    source = Path(args.source)

    if source.is_dir():
        images_load(model, str(source), args.conf, args.iou)
    elif source.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}:
        video_load(model, str(source), args.conf, args.iou)
    else:
        image_load(model, str(source), args.conf, args.iou)


if __name__ == "__main__":
    main()
