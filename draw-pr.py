import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if __name__ == '__main__':
    file_list = [r'E:\文件\2025年\ultralytics\pr_data\5n.csv', r'E:\文件\2025年\ultralytics\pr_data\8n.csv', r'E:\文件\2025年\ultralytics\pr_data\10n.csv', r'E:\文件\2025年\ultralytics\pr_data\11n.csv', 'pr_data/12n.csv', 'pr_data/lss.csv']
    names = ['YOLOv5n', 'YOLOv8n', 'YOLOv10n', 'YOLOv11n', 'YOLOv12n', 'LSS-YOLO']
    # ap = ['0.673', '0.639', '1']

    plt.figure(figsize=(6, 6))
    for i in range(len(file_list)):
        pr_data = pd.read_csv(file_list[i], header=None)
        recall, precision = np.array(pr_data[0]), np.array(pr_data[1])

        plt.plot(recall, precision, label=f'{names[i]}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.tight_layout()
    # plt.show()
    plt.savefig('pr.png')
