# 测试新添加的注意力模块

import torch
from ultralytics.nn.modules import SmallObjectAttention, MultiScaleFeatureFusion, CBAM, ChannelAttention, SpatialAttention

# 测试各个注意力模块
def test_attention_modules():
    # 创建测试输入
    batch_size = 2
    channels = 64
    height = 32
    width = 32
    x = torch.randn(batch_size, channels, height, width)
    
    # 测试ChannelAttention
    print("测试 ChannelAttention...")
    ca = ChannelAttention(channels)
    ca_out = ca(x)
    print(f"输入形状: {x.shape}, 输出形状: {ca_out.shape}")
    
    # 测试SpatialAttention
    print("\n测试 SpatialAttention...")
    sa = SpatialAttention()
    sa_out = sa(x)
    print(f"输入形状: {x.shape}, 输出形状: {sa_out.shape}")
    
    # 测试CBAM
    print("\n测试 CBAM...")
    cbam = CBAM(channels)
    cbam_out = cbam(x)
    print(f"输入形状: {x.shape}, 输出形状: {cbam_out.shape}")
    
    # 测试SmallObjectAttention
    print("\n测试 SmallObjectAttention...")
    soa = SmallObjectAttention(channels)
    soa_out = soa(x)
    print(f"输入形状: {x.shape}, 输出形状: {soa_out.shape}")
    
    # 测试MultiScaleFeatureFusion
    print("\n测试 MultiScaleFeatureFusion...")
    # 创建多尺度特征
    features = [
        torch.randn(batch_size, 32, height, width),      # 小尺寸特征
        torch.randn(batch_size, 64, height//2, width//2), # 中尺寸特征
        torch.randn(batch_size, 128, height//4, width//4) # 大尺寸特征
    ]
    
    msff = MultiScaleFeatureFusion([32, 64, 128], 64)
    msff_out = msff(features)
    print(f"输入形状: {[f.shape for f in features]}")
    print(f"输出形状: {msff_out.shape}")
    
    print("\n所有测试通过!")

if __name__ == "__main__":
    test_attention_modules()