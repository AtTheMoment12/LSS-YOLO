import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_attention_heatmap(attention_map, title='Attention Heatmap'):
    """
    可视化注意力机制的热力图
    
    Args:
        attention_map (torch.Tensor): 注意力映射张量
        title (str): 图像标题
    """
    # 如果是CUDA张量，移动到CPU
    if attention_map.is_cuda:
        attention_map = attention_map.cpu()
    
    # 如果是多通道，取平均
    if len(attention_map.shape) == 4:
        attention_map = attention_map.mean(dim=0)
    
    # 转换为numpy并归一化
    attention_map = attention_map.detach().numpy()
    attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(attention_map, cmap='viridis', annot=False, cbar=True)
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_attention_comparison(original, attention_enhanced, title='Attention Mechanism Comparison'):
    """
    对比原始特征图和注意力增强后的特征图
    
    Args:
        original (torch.Tensor): 原始特征图
        attention_enhanced (torch.Tensor): 注意力增强后的特征图
        title (str): 图像标题
    """
    # 确保张量在CPU上
    original = original.cpu() if original.is_cuda else original
    attention_enhanced = attention_enhanced.cpu() if attention_enhanced.is_cuda else attention_enhanced
    
    # 处理多通道情况
    original = original.mean(dim=0) if len(original.shape) == 4 else original
    attention_enhanced = attention_enhanced.mean(dim=0) if len(attention_enhanced.shape) == 4 else attention_enhanced
    
    # 转换为numpy并归一化
    original = original.detach().numpy()
    attention_enhanced = attention_enhanced.detach().numpy()
    
    original = (original - original.min()) / (original.max() - original.min())
    attention_enhanced = (attention_enhanced - attention_enhanced.min()) / (attention_enhanced.max() - attention_enhanced.min())
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.heatmap(original, cmap='viridis', ax=ax1, cbar=True)
    ax1.set_title('Original Feature Map')
    
    sns.heatmap(attention_enhanced, cmap='viridis', ax=ax2, cbar=True)
    ax2.set_title('Attention Enhanced Feature Map')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def plot_multi_scale_feature_fusion(feature_list, title='Multi-Scale Feature Fusion'):
    """
    可视化多尺度特征融合过程
    
    Args:
        feature_list (list): 不同尺度的特征图列表
        title (str): 图像标题
    """
    # 确保张量在CPU上并处理
    processed_features = []
    for feat in feature_list:
        feat = feat.cpu() if feat.is_cuda else feat
        feat = feat.mean(dim=0) if len(feat.shape) == 4 else feat
        feat = feat.detach().numpy()
        feat = (feat - feat.min()) / (feat.max() - feat.min())
        processed_features.append(feat)
    
    # 创建子图
    n = len(processed_features)
    fig, axes = plt.subplots(1, n+1, figsize=(5*(n+1), 5))
    
    # 绘制原始特征图
    for i, feat in enumerate(processed_features):
        sns.heatmap(feat, cmap='viridis', ax=axes[i], cbar=True)
        axes[i].set_title(f'Scale {i+1} Feature')
    
    # 绘制融合后的特征图
    fused_feature = np.mean(processed_features, axis=0)
    sns.heatmap(fused_feature, cmap='viridis', ax=axes[-1], cbar=True)
    axes[-1].set_title('Fused Feature')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()