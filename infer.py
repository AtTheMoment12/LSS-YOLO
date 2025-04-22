import os
import torch
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.ops import non_max_suppression, scale_coords
from ultralytics.utils.plotting import Annotator


def load_model(weights_path, device):
    model = YOLO(weights_path)
    model.to(device)
    return model


def infer_image(model, img_path, img_size, device):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))
    img = img.transpose(2, 0, 1)
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img)[0]

    pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)

    return pred, img


def draw_boxes(img, pred, names):
    annotator = Annotator(img, line_width=2, example=str(names))
    for i, det in enumerate(pred):
        if len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img.shape[2:]).round()
            for *xyxy, conf, cls in reversed(det):
                c = int(cls)
                label = f'{names[c]} {conf:.2f}'
                annotator.box_label(xyxy, label, color=(0, 255, 0))
    return annotator.result()


if __name__ == '__main__':
    weights_path = 'runs/final/exp-lsv-n-300/weights/best.pt'
    img_path = 'datasets/LSV/images/test/00001.jpg'
    img_size = 640
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = load_model(weights_path, device)
    pred, img = infer_image(model, img_path, img_size, device)

    # 读取原始图像
    original_img = cv2.imread(img_path)

    # 绘制预测框
    annotated_img = draw_boxes(original_img, pred, names=['coal', 'rock'])

    # 显示结果
    cv2.imshow('Result', annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()