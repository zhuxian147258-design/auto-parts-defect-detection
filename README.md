# 汽车零件缺陷检测系统（YOLOv10 + PyQt5）

面向汽车零件表面缺陷的桌面检测工具：从数据整理、YOLOv10n 训练验证，到 PyQt5 图形界面（图片 / 视频 / 摄像头实时检测）的完整闭环。

> 个人项目 · 2026.12
> 独立完成数据整理、训练脚本、GUI 开发与训练稳定性排查。

## 功能特性

- **三类缺陷检测**：`Pass`（合格）、`Outer broken`（外圈破损）、`Fixed plate broken`（固定板破损）
- **三种输入源**：单张图片、视频文件、USB / 本地摄像头实时检测
- **桌面端交互**：模型文件选择与切换、置信度阈值 / IoU 阈值滑块调节、结果保存、状态栏提示
- **推理与界面分离**：`QThread` 承载检测循环，通过 `pyqtSignal` 回传帧，避免长视频 / 摄像头检测时界面卡死
- **可对比测试**：界面上可随时切换不同 `.pt` 权重，做同一段素材的横向对比
- **一键训练脚本**：100 轮正式训练与 3 轮快速验证两套脚本

## 目录结构

```text
auto-parts-defect-detection/
├── gui/
│   ├── 汽车零件缺陷检测系统.py   # PyQt5 主窗口 + DetectionThread
│   ├── UiMain.py                 # 界面布局与控件定义
│   └── 图片生成视频.py           # 把逐帧结果合成视频的小工具
├── dataset/
│   ├── mydata.yaml               # 数据集描述（3 类，train/val/test）
│   ├── yolov10n.yaml             # YOLOv10n 模型结构配置
│   ├── ttrain.py                 # 3 轮快速验证训练
│   └── ppredict.py               # 命令行推理示例
├── train_parts.py                # 100 轮正式训练（AdamW / batch 8 / 640）
├── assets/training_run/          # 一次 3 轮验证训练的可视化产物
├── docs_train_3ep.log            # 3 轮验证训练日志
└── docs_train_workers0.log       # workers=0 稳定版训练日志
```

## 数据集

| 项目 | 数值 |
|---|---|
| 图片总数 | 900 张 |
| 训练集 | 630 张 |
| 验证集 | 90 张 |
| 测试集 | 180 张 |
| 类别数 | 3（Pass / Outer broken / Fixed plate broken） |

原始图片约 3.4 GB，**不随仓库发布**；`dataset/mydata.yaml` 保留了目录约定，按 `images/{train,val,test}` 与 `labels/{train,val,test}` 组织即可直接训练。

## 环境安装

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

已验证环境：Windows 11 + Python 3.11 + CUDA 11.8 + PyTorch 2.0.1 + Ultralytics 8.x（YOLOv10 fork）。

## 使用

### 1. 训练

3 轮快速验证（确认数据、标签、路径都正常）：

```bash
python dataset/ttrain.py
```

100 轮正式训练：

```bash
python train_parts.py
```

权重默认输出到 `runs/detect/parts_v10n_100e/weights/best.pt`。

### 2. 桌面端检测

```bash
python gui/汽车零件缺陷检测系统.py
```

- 默认读取 `gui/models/best.pt`；放进训练好的权重即可开箱使用，也可以在界面上手动选择其它 `.pt`
- 找不到默认权重时会退回通用的 `yolov10n.pt`（仅用于跑通界面）

### 3. 命令行推理

```bash
python dataset/ppredict.py --source path/to/image_or_folder
```

## 关键实现

**QThread 分离推理与 UI**：`DetectionThread` 在子线程里做 `model.predict`，把「原始帧 + 标注帧 + 检测框」通过信号发给主线程渲染；主线程只负责画图与控件状态，视频播放不会被推理阻塞。

**Windows 下 DataLoader 多进程死锁**：训练在 Windows + CUDA 环境下偶发卡死，定位到 `DataLoader` 多进程 worker 与 CUDA 上下文冲突；把 `workers` 固定为 `0`、显式固定优化器后训练稳定复现（见 `docs_train_workers0.log`）。

**两套训练脚本**：`ttrain.py` 只跑 3 轮用于验证数据管道（快速暴露标签错位、路径错误）；`train_parts.py` 才是正式训练配置（100 epochs、batch 8、imgsz 640、AdamW、`close_mosaic=10`）。

**环境隔离**：目录内自带 `yolov10n.yaml` 结构文件，训练优先导入本目录的 YOLOv10 fork，避免和 pip 安装的 ultralytics 版本冲突。

## 说明

- 仓库不包含数据集与训练权重（体积原因），仅保留配置、脚本与训练日志 / 曲线。
- `assets/training_run/` 是一次 **3 轮快速验证** 的产物（`args.yaml`、`results.png`、混淆矩阵、验证集预测图），用于说明管道可以跑通；正式精度以 100 轮训练脚本的结果为准。
- 训练曲线、日志中的路径是与本机环境相关的绝对路径，仅供参考。
