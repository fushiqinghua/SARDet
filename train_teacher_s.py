# YOLOMM-s 双模态教师训练脚本
# 用于蒸馏实验：训练一个 s 尺寸的教师模型

from ultralytics import YOLOMM

if __name__ == '__main__':
    model = YOLOMM('yolo11n-mm-mid.yaml')
    model.train(
        data='/home/zhizi/work/multimodel/ultralyticmm/data.yaml',
        epochs=100,
        batch=16,
        scale='s',          # s 尺寸作为教师
        device='0',
        cache=True,
        exist_ok=True,
        project='ResTest',
        name='DistillExp/teacher-yolomm-s',
    )
