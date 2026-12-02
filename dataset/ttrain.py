import sys
from pathlib import Path

# 让 Python 优先导入 yolov10-main 里的 YOLOv10 源码，而不是环境里的 ultralytics 8.4
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    model = YOLO(str(root / 'yolov10n.yaml'))
    # 训练 3 轮做验证；正式训练把 epochs 改成 100+
    model.train(
        data=str(root / 'mydata.yaml'),
        lr0=0.001,
        epochs=200,
        batch=4,
        workers=0,
        device=0,
    )








'''
YOLOv10 并非 Ultralytics 官方 YOLO 系列的一部分，而是清华大学团队（THU-MIG）发布的独立版本。
Ultralytics 官方最新稳定版本是 YOLOv8，因此直接从 ultralytics 导入 YOLOv10 会失败。解决方式如下，但测试后发现会爆虚拟内存。
# pip install -q git+https://github.com/THU-MIG/yolov10.git
'''
# pip install -q git+https://github.com/THU-MIG/yolov10.git
# from ultralytics import YOLOv10
# import warnings
# warnings.filterwarnings('ignore')
# # 模型配置文件
# model_yaml_path = r"yolov10n.yaml"
# #数据集配置文件
# data_yaml_path = r'mydata.yaml'
# #预训练模型
# pre_model_name = 'yolov10n.pt'
# if __name__ == '__main__':
#     # #加载预训练模型
#     # model = YOLOv10(model_yaml_path).load(pre_model_name)
#     # 不加载预训练模型
#     model = YOLOv10(model_yaml_path)
#     #训练模型
#     results = model.train(data=data_yaml_path,
#                           # imgsz=640,
#                           epochs=2,
#                           batch=4,
#                           # workers=0,
#                           # optimizer='SGD',  # using SGD
#                           # amp=False,  # 如果出现训练损失为Nan可以关闭amp
#                           project='runs/V10train',
#                           name='exp',
#                           )