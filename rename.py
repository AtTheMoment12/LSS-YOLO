from ultralytics import YOLO

modle = YOLO('runs/final/exp-n-300/weights/best.pt')
modle.model.names = ['LSS']
modle.save('runs/final/exp-n-300/weights/best_renamed.pt')