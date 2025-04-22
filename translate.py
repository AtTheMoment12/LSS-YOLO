# -*- coding: utf-8 -*-
import os
import xml.etree.ElementTree as ET

# 设置输入和输出目录
input_images_dir = "D:\workspace//ultralytics-main//datasets//val//img"
input_annotations_dir = "D:\workspace//ultralytics-main//datasets//val//xml"
output_images_dir = "D:\workspace//ultralytics-main//datasets//val//yolo_img"
output_labels_dir = "D:\workspace//ultralytics-main//datasets//val//label"
classes_file = "D:\workspace//ultralytics-main//datasets//test//classes.txt"

# 创建输出目录（如果不存在）
os.makedirs(output_images_dir, exist_ok=True)
os.makedirs(output_labels_dir, exist_ok=True)

# 读取类别
with open(classes_file, 'r') as f:
    classes = [line.strip() for line in f.readlines()]
category_to_id = {name: idx for idx, name in enumerate(classes)}

# 遍历标注文件
for xml_file in os.listdir(input_annotations_dir):
    if not xml_file.endswith('.xml'):
        continue

    xml_path = os.path.join(input_annotations_dir, xml_file)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 获取图像尺寸和文件名
    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)
    image_name = root.find('filename').text

    # 复制图像到输出目录
    image_path = os.path.join(input_images_dir, image_name)
    image_output_path = os.path.join(output_images_dir, image_name)
    os.system(f'cp "{image_path}" "{image_output_path}"')

    # 创建YOLO格式的标注文件
    label_name = os.path.splitext(image_name)[0] + '.txt'
    label_path = os.path.join(output_labels_dir, label_name)
    with open(label_path, 'w') as f:
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name not in category_to_id:
                print(f"警告: 类别 {class_name} 不在 classes.txt 中, 跳过该对象。")
                continue

            class_id = category_to_id[class_name]
            bbox = obj.find('bndbox')
            x_min = float(bbox.find('xmin').text)
            y_min = float(bbox.find('ymin').text)
            x_max = float(bbox.find('xmax').text)
            y_max = float(bbox.find('ymax').text)

            # 计算归一化坐标
            x_center = (x_min + x_max) / 2.0 / width
            y_center = (y_min + y_max) / 2.0 / height
            bbox_width = (x_max - x_min) / width
            bbox_height = (y_max - y_min) / height

            # 写入YOLO格式的标注
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}\n")

print("转换完成! YOLO格式数据集已保存到指定目录。")
