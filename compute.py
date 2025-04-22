



x,y,width,height = 0.403875, 0.455784, 0.0171835, 0.0131783
image_width,image_height = 1920,1080
x_min = int(x * image_width)  # 左上角x坐标（像素）
y_min = int(y * image_height)  # 左上角y坐标（像素）
x_max = int((x + width) * image_width)  # 右下角x坐标（像素）
y_max = int((y + height) * image_height)  # 右下角y坐标（像素）
pixels = []
for i in range(x_min, x_max):
    for j in range(y_min, y_max):
        pixels.append((i, j))

print(len(pixels))