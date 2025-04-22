import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

import torch


if __name__ == '__main__':

    # # 打印可用的CUDA设备数量
    # print(torch.cuda.device_count())
    #
    # # 打印每个设备的名称
    # for i in range(torch.cuda.device_count()):
    #     print(torch.cuda.get_device_name(i))

    # model = YOLO(r'D:\workspace\ultralytics-main\ultralytics\cfg\models\11\yolo11.yaml')
    # model = YOLO('yolo11x.pt')
    # result = model.train(data=r'D:\workspace\ultralytics-main\datasets\data.yaml', epochs=2,batch=-1,device='0',imgsz=640,workers=1,project='runs/train',name='exp')

    model = YOLO(r'D:\workspace\ultralytics-main\ultralytics\cfg\models\11\yolo11-lsv.yaml')
    result = model.train(data=r'D:\workspace\ultralytics-main\datasets\LSV\data.yaml', epochs=300, batch=-1, device='0',
                         imgsz=640, workers=1, project='runs/train', name='e')

