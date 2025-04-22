# Ultralytics YOLO 注意力机制与特征融合指南

## 创新注意力机制

### 1. 小目标注意力机制 (SmallObjectAttention)

#### 特点
- 专门针对低慢小目标检测优化
- 结合通道注意力和空间注意力
- 边缘特征增强

#### 使用方法
```python
from ultralytics import YOLO
from ultralytics.utils.plots import plot_small_object_attention

# 在模型配置中启用
model = YOLO('yolo11-lsv.yaml')
model.train(data='custom_dataset.yaml', attention='SmallObjectAttention')

# 可视化注意力机制
input_feature = model.model.backbone[2].input
output_feature = model.model.backbone[2].output
plot_small_object_attention(input_feature, output_feature)
```

### 2. 多尺度特征融合 (MultiScaleFeatureFusion)

#### 特点
- 整合不同尺度的特征信息
- 自适应尺寸调整
- 小目标注意力增强

#### 使用方法
```python
from ultralytics import YOLO
from ultralytics.utils.plots import plot_multi_scale_feature_fusion

# 在模型配置中启用
model = YOLO('yolo11-lsv.yaml')
model.train(data='custom_dataset.yaml', multi_scale_fusion=True)

# 可视化特征融合
features = [
    model.model.backbone[3].output,  # 第一个尺度特征
    model.model.backbone[5].output,  # 第二个尺度特征
    model.model.backbone[7].output   # 第三个尺度特征
]
plot_multi_scale_feature_fusion(features)
```

### 3. 注意力机制配置选项

可用的注意力机制：
- `SmallObjectAttention`：针对小目标的注意力机制
- `CBAM`：通道和空间注意力结合
- `ChannelAttention`：通道注意力
- `SpatialAttention`：空间注意力

### 4. 配置示例

```yaml
# 在YAML配置中启用注意力机制
- [-1, 2, C3k2, [256, False, 0.5, attention='SmallObjectAttention', multi_scale_fusion=True]]
```

### 5. 性能建议

- 根据具体任务选择合适的注意力机制
- 通过实验验证不同注意力机制的效果
- 注意计算开销和性能权衡

## 高级用法

### 自定义注意力机制

```python
from ultralytics.nn.modules.attention_modules import SmallObjectAttention

# 创建自定义小目标注意力模块
custom_attention = SmallObjectAttention(channels=256, reduction=8)

# 在模型中应用
model = YOLO('yolo11-lsv.yaml')
model.model.backbone[2].attention = custom_attention
```

## 实验与调试

1. 使用可视化工具分析注意力机制
2. 对比不同注意力机制的性能
3. 根据具体任务调整参数