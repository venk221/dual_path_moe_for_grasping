import numpy as np
import glob
import math
from tensorflow import keras

class ImageLoader(keras.utils.Sequence):
    def __init__(self, img_files, exp_resp, labels, batch_size):
        self.img_files = img_files
        self.exp_resp = exp_resp
        self.labels = labels
        self.batch_size = batch_size

    def __len__(self):
        return math.ceil(len(self.img_files) / self.batch_size)

    def __getitem__(self, idx):
        img_set = self.img_files[idx * self.batch_size:(idx + 1) * self.batch_size]
        exp_set = np.array(self.exp_resp[idx * self.batch_size:(idx + 1) * self.batch_size])
        label_set = np.array(self.labels[idx * self.batch_size:(idx + 1) * self.batch_size])

        # Here we need to return the arrays
        img_set = np.array([np.load(f) for f in img_set])

        return [exp_set, img_set], label_set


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
imgs = []
for i in range(len(dexnet_pos_results)):
    # Image
    file = dexnet_pos_results[i].replace('dex_result_pos', 'ri')
    # Load positive results
    dex_pos = np.load(dexnet_pos_results[i])
    gen_depth_pos = np.load(gen_depth_pos_results[i])
    gen_rgb_pos = np.load(gen_color_pos_results[i])
    for y in range(len(dex_pos)):
        imgs.append(file)
        x1.append(dex_pos[y])
        x2.append(gen_depth_pos[y])
        x3.append(gen_rgb_pos[y])
        y1.append(1)
    # Load negative results
    dex_neg = np.load(dexnet_neg_results[i])
    gen_depth_neg = np.load(gen_depth_neg_results[i])
    gen_rgb_neg = np.load(gen_color_neg_results[i])
    for y in range(len(dex_neg)):
        imgs.append(file)
        x1.append(dex_neg[y])
        x2.append(gen_depth_neg[y])
        x3.append(gen_rgb_neg[y])
        y1.append(0)
        
# for idx, dexnet_pos_result in enumerate(dexnet_pos_results):
#     # Load positive result
#     print("Loading file " + str(idx) + " / " + str(len(dexnet_pos_results)))
#     file = dexnet_pos_result.replace('dex_result_pos', 'ri')
#     for g in np.load(dexnet_pos_result):
#         x1.append(g)
#         # np_imgs[img_count] = file
#         # img_count += 1
#         imgs.append(file)
#         y1.append(1)
#     # Load negative result
#     print("Loading file " + str(idx) + " / " + str(len(dexnet_neg_results)))
#     for g in np.load(dexnet_neg_results[idx]):
#         x1.append(g)
# for idx, dexnet_neg_result in enumerate(dexnet_neg_results):
#     print("Loading file " + str(idx) + " / " + str(len(dexnet_neg_results)))
#     neg_grasp_count.append(len(np.load(dexnet_neg_result)))
#     # file = np.load(dexnet_neg_result.replace('dex_result_neg', 'i'))
#     file = dexnet_neg_result.replace('dex_result_neg', 'ri')
#     for g in np.load(dexnet_neg_result):
#         x1.append(g)
#         # np_imgs[img_count] = file
#         # img_count += 1
#         imgs.append(file)
#         y1.append(0)
# for gen_pos_result in gen_depth_pos_results:
#     for g in np.load(gen_pos_result):
#         x2.append(g)
# for gen_neg_result in gen_depth_neg_results:
#     for g in np.load(gen_neg_result):
#         x2.append(g)
# for gen_pos_result in gen_color_pos_results:
#     for g in np.load(gen_pos_result):
#         x3.append(g)
# for gen_neg_result in gen_color_neg_results:
#     for g in np.load(gen_neg_result):
#         x3.append(g)

x = []
# x = np.empty((len(x1), 2))
for i in range(len(x1)):
    # x[i] = np.array([x1[i], x2[i]])
    x.append([x1[i], x2[i], x3[i]])

gen = ImageLoader(imgs, x, y1, 32)

# print(np_imgs.shape)
# print(len(x1))
# Input layers
# img_inputs = keras.Input(shape=(300, 300, 1,), name="img_input")

model = keras.models.load_model("./checkpoints/best_updated_model.hdf5")

model.summary()

# Plot model
keras.utils.plot_model(model, "model.png", show_shapes=True)
# keras.backend.set_value(model.optimizer.lr, 1e-5)
# model.fit_generator(generator=gen, epochs=40)

# print(model.get_weights())

gen = ImageLoader(imgs, x, y1, 32)
preds = model.predict_generator(gen)
correct = 0
wrong = 0
for i in range(len(preds)):
    if y1[i] == round(preds[i][0]):
        correct += 1
print(correct / len(preds))
count = 0
for i in range(len(dexnet_pos_results)):
    pos_output = dexnet_pos_results[i].replace('dex_result_pos', 'imenn_result_pos')
    pos = []
    neg_output = dexnet_pos_results[i].replace('dex_result_pos', 'imenn_result_neg')
    neg = []
    for y in range(len(np.load(dexnet_pos_results[i]))):
        pos.append(preds[count])
        count += 1
    for y in range(len(np.load(dexnet_neg_results[i]))):
        neg.append(preds[count])
        count += 1

    print("Saving " + pos_output)
    np.save(pos_output, pos)
    print("Saving " + neg_output)
    np.save(neg_output, neg)
# print(preds)
# print(correct)
# print(wrong)
# print(correct / (correct + wrong))

# Save model
# print("Saving model")
# model.save("./model")
