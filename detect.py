import os

from ultralytics.models import YOLO

if __name__ == '__main__':
    model = YOLO(model='runs/final/exp-n-300/weights/best_renamed.pt')


    model.predict(source='./datasets/LSV/images/test/00125.jpg',
                  imgsz=640,
                  project='runs/detect',
                  name='exp-lsv-n-300',
                  save=True,save_conf=True,save_txt=True,
                  )
    # results = model('D://workspace//ultralytics-main//datasets//images//test//')
    # base_path = 'D://workspace//ultralytics-main//datasets//images//test'
    # # base_path = 'D:\BaiduNetdiskDownload\TTSTD'
    # names = {0: 'UAV'}
    # dict_names = {v: k for k, v in names.items()}
    # # for result in results:
    # #     boxes = result.boxes
    # #     result.show()
    # #     result.save(filename='D://workspace//ultralytics-main//runs//detext//result.jpg')
    # real_labels = []
    # pre_labels = []
    # # model.predict(source='D://workspace//ultralytics-main//datasets//images//test', device='0', save=True,save_conf=True,save_txt=True,name='output')
    #
    # for i in os.listdir(base_path):
    #     label =dict_names[i]
    #     # 获取base_path下的所有文件夹下的所有图片
    #     for j in os.listdir(os.path.join(base_path, i)):
    #         # 获取图片的路径
    #         img_path = os.path.join(base_path, i, j)
    #         # 检测图片
    #         res = model.predict(img_path)[0]
    #         # 图片真实标签
    #         real_labels.append(label)
    #         # 图片预测标签
    #         pre_labels.append(res.probs.top1)
