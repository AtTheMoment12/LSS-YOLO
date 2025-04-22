import matplotlib.pyplot as plt
import pandas as pd

# 读取两个CSV文件
# df_lsv = pd.read_csv('runs/final/exp-lsv-n-300-all/results.csv')
df_normal = pd.read_csv('runs/final/exp-n-300/results.csv')

df_AdaCIoU = pd.read_csv('runs/final/exp-lsv-n-300-AdaCIoU/results.csv')
df_SOA = pd.read_csv('runs/final/exp-lsv-n-300-SmallObjectAttention/results.csv')
df_MSF = pd.read_csv('runs/final/exp-lsv-n-300-multiScaleFusion/results.csv')

# 创建图表
plt.figure(figsize=(12, 6))

# 绘制两条折线
plt.plot(df_normal['epoch'], df_normal['metrics/mAP50-95(B)'], label='YOLOv11n', color='black', linewidth=1.5)
plt.plot(df_SOA['epoch'], df_SOA['metrics/mAP50-95(B)'], label='YOLOv11n-SOA', color='red', linewidth=1.5)
plt.plot(df_MSF['epoch'], df_MSF['metrics/mAP50-95(B)'], label='YOLOv11n-MSF', color='green', linewidth=1.5)
plt.plot(df_AdaCIoU['epoch'], df_AdaCIoU['metrics/mAP50-95(B)'], label='YOLOv11n-AdaCIoU', color='yellow', linewidth=1.5)


# 设置图表标题和标签
# plt.title('Precision Comparison Curve', fontsize=14)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('mAP@0.5-0.95', fontsize=12)

# 添加网格
plt.grid(True, linestyle='--', alpha=0.7)

# 添加图例
plt.legend(fontsize=10)

# 设置y轴范围
plt.ylim(0, 1.0)

# 保存图表
plt.savefig('mAP50_comparison.png', dpi=300, bbox_inches='tight')

# 显示图表
plt.show()
