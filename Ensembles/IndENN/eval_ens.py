import numpy as np
import glob
from tensorflow import keras

dexnet_pos_results = glob.glob("../../processed_data/*/pcd*dex_result_pos.npy")
dexnet_neg_results = [f.replace('dex_result_pos', 'dex_result_neg') for f in dexnet_pos_results]
gen_depth_pos_results = [f.replace('dex_result_pos', 'gen_depth_result_pos') for f in dexnet_pos_results]
gen_depth_neg_results = [f.replace('dex_result_pos', 'gen_depth_result_neg') for f in dexnet_pos_results]
gen_color_pos_results = [f.replace('dex_result_pos', 'gen_rgb_result_pos') for f in dexnet_pos_results]
gen_color_neg_results = [f.replace('dex_result_pos', 'gen_rgb_result_neg') for f in dexnet_pos_results]

pos_ids = list(map(lambda a: a[a.find("pcd") + 3:a.find("dex")], dexnet_pos_results))
grasp_count = []
neg_grasp_count = []
x1 = []
x2 = []
x3 = []
y1 = []
for dexnet_pos_result in dexnet_pos_results:
    grasp_count.append(len(np.load(dexnet_pos_result)))
    for g in np.load(dexnet_pos_result):
        x1.append(g)
        y1.append(1)
for dexnet_neg_result in dexnet_neg_results:
    neg_grasp_count.append(len(np.load(dexnet_neg_result)))
    for g in np.load(dexnet_neg_result):
        x1.append(g)
        y1.append(0)
for gen_pos_result in gen_depth_pos_results:
    for g in np.load(gen_pos_result):
        x2.append(g)
for gen_neg_result in gen_depth_neg_results:
    for g in np.load(gen_neg_result):
        x2.append(g)
for gen_pos_result in gen_color_pos_results:
    for g in np.load(gen_pos_result):
        x3.append(g)
for gen_neg_result in gen_color_neg_results:
    for g in np.load(gen_neg_result):
        x3.append(g)

# Combine data and fit model
x = []
for i in range(len(x1)):
    x.append([x1[i], x2[i], x3[i]])

model = keras.models.load_model("./model")

preds = model.predict(x)
correct = 0
wrong = 0
for i in range(len(preds)):
    if y1[i] > 0.5:
        if preds[i] > 0.5:
            correct += 1
        else:
            wrong += 1
    else:
        if preds[i] < 0.5:
            correct += 1
        else:
            wrong += 1
print(preds)
print(correct)
print(wrong)
print(sum(y1))
print(correct / (correct + wrong))
