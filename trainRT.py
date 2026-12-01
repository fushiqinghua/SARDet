from ultralytics import RTDETRMM

model = RTDETRMM('rtdetr-r18-mm-mid.yaml')
model.train(
            data='/home/zhizi/work/multimodel/ultralyticmm/data.yaml',
            # data='/home/zhizi/work/multimodel/ultralyticmm/datasets/rgbt_tiny/rgbt_tiny_yolo/dataset.yaml',
            epochs=100,device=0,batch=16,
            # modality='RGB', 模态消融参数 非必要不得开启（rgb/RGB、x/X）
            # loss_cls='varifocal',  # 分类损失类型: focal | varifocal | bce (默认: varifocal)
            # loss_bbox='l1',        # L1 定位损失: l1 | none (默认: l1)
            # loss_giou='giou',      # GIoU 损失: giou | none (默认: giou)
            # loss_aux=True,         # 辅助损失开关: True | False (默认: True)
            cache=True,
            project='ResTest',name='RTDETRMM-M3FD-Test')
