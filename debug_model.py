from ultralytics import YOLO
from ultralytics.nn.modules.attention_modules import SmallObjectAttention, MultiScaleFeatureFusion
import torch

def debug_model():
    try:
        # 尝试创建模型
        model = YOLO('ultralytics/cfg/models/11/yolo11-lsv.yaml')
        print("模型创建成功")
        
        # 打印模型结构
        print(model.model)
    except Exception as e:
        print(f"模型创建失败：{e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    debug_model()