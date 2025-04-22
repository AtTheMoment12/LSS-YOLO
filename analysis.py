import pandas as pd

df = pd.read_csv('D:\\workspace\\ultralytics-main\\runs\\train\\exp-lsv-n-300\\results.csv')
best_epoch = df['metrics/mAP50-95(B)'].idxmax()
print(best_epoch)