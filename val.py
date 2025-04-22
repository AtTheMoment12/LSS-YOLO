import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('runs/final/exp-lsv-n-300-all/weights/best.pt') # 选择训练好的权重路径
    model.val(data='datasets/LSV/data.yaml',
              split='val', # split可以选择train、val、test 根据自己的数据集情况来选择.
              imgsz=640,
              batch=16,
              project='runs/val',
              name='exp',
              )
