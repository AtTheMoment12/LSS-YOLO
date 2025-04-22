import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def plot_pr_curve(px, py, ap=None, save_dir='pr_curve.png', names=(), eps=1e-16):
    """Plots a precision-recall curve."""
    fig, ax = plt.subplots(1, 1, figsize=(9, 6), tight_layout=True)
    py = np.stack(py, axis=1)

    if 0 < len(names) < 21:  # display per-class legend if < 21 classes
        for i, y in enumerate(py.T):
            ax.plot(px, y, linewidth=1, label=f'{names[i]} {ap[i, 0]:.3f}')  # plot(recall, precision)
    else:
        ax.plot(px, py, linewidth=1, label=f'all classes {ap.mean():.3f}')

    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(bbox_to_anchor=(1.04, 1), loc='upper left')
    ax.set_title('Precision-Recall Curve')
    fig.savefig(save_dir, dpi=250, bbox_inches='tight')
    plt.close(fig)


def process_batch(detections, labels, iouv):
    """
    Return correct predictions matrix
    Arguments:
        detections (array[N, 6]), x1, y1, x2, y2, conf, class
        labels (array[M, 5]), class, x1, y1, x2, y2
    Returns:
        correct (array[N, 10]), for 10 IoU levels
    """
    correct = np.zeros((detections.shape[0], iouv.shape[0])).astype(bool)
    iou = box_iou(labels[:, 1:], detections[:, :4])
    correct_class = labels[:, 0:1] == detections[:, 5]
    for i in range(len(iouv)):
        x = torch.where((iou >= iouv[i]) & correct_class)  # IoU > threshold and classes match
        if x[0].shape[0]:
            matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()  # [label, detect, iou]
            if x[0].shape[0] > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return torch.tensor(correct, dtype=torch.bool)


if __name__ == '__main__':
    # 读取数据
    df_lsv = pd.read_csv('runs/final/exp-lsv-n-300-all/results.csv')
    df_normal = pd.read_csv('runs/final/exp-n-300/results.csv')

    # 提取precision和recall数据
    px = np.linspace(0, 1, 1000)  # 1000 points for interpolation

    # LSV model data
    py_lsv = df_lsv['metrics/precision(B)'].values
    px_lsv = df_lsv['metrics/recall(B)'].values
    map50_lsv = df_lsv['metrics/mAP50(B)'].values[-1]

    # Normal model data
    py_normal = df_normal['metrics/precision(B)'].values
    px_normal = df_normal['metrics/recall(B)'].values
    map50_normal = df_normal['metrics/mAP50(B)'].values[-1]

    # Create figure
    plt.figure(figsize=(9, 6))
    plt.plot(px_lsv, py_lsv, 'b-', label=f'LSV (mAP50={map50_lsv:.3f})', linewidth=2)
    plt.plot(px_normal, py_normal, 'r-', label=f'Normal (mAP50={map50_normal:.3f})', linewidth=2)

    # Customize plot
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14, pad=10)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend(loc='lower left', fontsize=10)

    plt.show()

    # Save plot
    # plt.savefig('pr_curve_comparison.png', dpi=300, bbox_inches='tight')
    # plt.close()


    print(f'LSV mAP50: {map50_lsv:.3f}')
    print(f'Normal mAP50: {map50_normal:.3f}')