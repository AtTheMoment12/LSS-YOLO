import torch
import torch.nn as nn
from ultralytics.utils.metrics import bbox_iou


class AdaptiveDroneCIoULoss(nn.Module):
    """Adaptive CIoU loss specialized for small targets like drones."""

    def __init__(self):
        super().__init__()
        print("?????????????????AdaCIoU")
        self.eps = 1e-7  # 避免除零错误

    def forward(self, pred_boxes, gt_boxes):
        """
        Calculate Adaptive CIoU Loss: CIoU * 1/(0.5 + sqrt(w² + h²))

        Args:
            pred_boxes (torch.Tensor): Predicted boxes (x1, y1, x2, y2) format
            gt_boxes (torch.Tensor): Ground truth boxes (x1, y1, x2, y2) format
        """

        # 计算标准CIoU损失
        ciou = bbox_iou(pred_boxes, gt_boxes, CIoU=True)
        ciou_loss = 1.0 - ciou

        # 计算目标的相对宽高（相对于图像大小）
        w = gt_boxes[..., 2] - gt_boxes[..., 0]  # 宽度
        h = gt_boxes[..., 3] - gt_boxes[..., 1]  # 高度

        # 计算自适应系数: 1/(0.5 + sqrt(w² + h²))
        area_factor = torch.sqrt(w * w + h * h + self.eps)
        adaptive_factor = 1.0 / (0.5 + area_factor)

        # 计算最终的自适应损失
        loss = ciou_loss * adaptive_factor
        print("??????????????????????",loss.mean())
        return loss.mean()  # 返回批次平均损失

    def decode_predictions(self, predictions):
        """Decode model predictions for loss calculation."""
        # 如果预测结果需要解码，在这里实现
        return predictions
