# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""
注意力机制模块，专门针对低慢小目标检测进行优化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    """空间注意力模块，增强小目标的空间特征"""
    
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 生成空间注意力图
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv(y)
        
        # 应用注意力
        return x * self.sigmoid(y)


class ChannelAttention(nn.Module):
    """通道注意力模块，增强重要特征通道"""
    
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        y = avg_out + max_out
        
        # 应用注意力
        return x * self.sigmoid(y)


class CBAM(nn.Module):
    """CBAM注意力模块：结合通道和空间注意力"""
    
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class SmallObjectAttention(nn.Module):
    """专门针对低慢小目标的注意力模块，增强小目标特征并抑制背景干扰"""
    
    def __init__(self, channels, reduction=8):
        super().__init__()
        # 通道注意力，使用更小的reduction以保留更多小目标信息
        self.ca = ChannelAttention(channels, reduction)
        # 空间注意力，使用较小的卷积核以关注局部特征
        self.sa = SpatialAttention(kernel_size=5)
        # 边缘增强卷积
        self.edge_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels//4)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # 通道注意力增强
        ca_out = self.ca(x)
        # 空间注意力增强
        sa_out = self.sa(ca_out)
        # 边缘特征增强
        edge_features = self.edge_conv(sa_out)
        edge_attention = self.sigmoid(edge_features)
        
        # 融合原始特征和增强特征
        # print("!!!!!!!!!!!!!!!!!!!!!!!",sa_out + edge_attention * sa_out)
        return sa_out + edge_attention * sa_out


class MultiScaleFeatureFusion(nn.Module):
    """多尺度特征融合模块，整合不同尺度的特征信息"""
    
    def __init__(self, channels_list, out_channels):
        super().__init__()
        self.convs = nn.ModuleList()
        for channels in channels_list:
            self.convs.append(nn.Conv2d(channels, out_channels, kernel_size=1))
        
        self.fusion_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.attention = SmallObjectAttention(out_channels)
        
    def forward(self, features_list):
        # 调整所有特征到相同的通道数
        aligned_features = []
        
        # 获取最小的特征图尺寸
        min_h, min_w = float('inf'), float('inf')
        for feat in features_list:
            _, _, h, w = feat.shape
            min_h, min_w = min(min_h, h), min(min_w, w)
            
        # 将所有特征调整到相同的尺寸和通道数
        for i, feat in enumerate(features_list):
            feat = self.convs[i](feat)
            _, _, h, w = feat.shape
            if h != min_h or w != min_w:
                feat = F.interpolate(feat, size=(min_h, min_w), mode='bilinear', align_corners=False)
            aligned_features.append(feat)
            
        # 特征融合
        fused_feature = sum(aligned_features)
        fused_feature = self.fusion_conv(fused_feature)
        
        # 应用小目标注意力
        enhanced_feature = self.attention(fused_feature)
        # print(".........................",enhanced_feature)
        return enhanced_feature