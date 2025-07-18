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
        self.index = list(range(len(img_files)))

    def __len__(self):
        return math.ceil(len(self.img_files) / self.batch_size)

    def __getitem__(self, idx):
        indices = self.index[idx * self.batch_size:(idx + 1) * self.batch_size]
        # img_set = self.img_files[idx * self.batch_size:(idx + 1) * self.batch_size]
        img_set = np.array([self.img_files[i] for i in indices])
        exp_set = np.array([self.exp_resp[i] for i in indices])
        label_set = np.array([self.labels[i] for i in indices])
        # exp_set = np.array(self.exp_resp[idx * self.batch_size:(idx + 1) * self.batch_size])
        # label_set = np.array(self.labels[idx * self.batch_size:(idx + 1) * self.batch_size])

        # Here we need to return the arrays
        img_set = np.array([np.load(f) for f in img_set])

        return [exp_set, img_set], label_set

    def on_epoch_end(self):
        pass
        # np.random.shuffle(self.index)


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
img_count = 0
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

x = []
# x = np.empty((len(x1), 2))
for i in range(len(x1)):
    # x[i] = np.array([x1[i], x2[i]])
    x.append([x1[i], x2[i], x3[i]])

gen = ImageLoader(imgs[:7250], x[:7250], y1[:7250], 32)
gen_val = ImageLoader(imgs[7250:], x[7250:], y1[7250:], 1)
# print(np_imgs.shape)
# print(len(x1))
# Input layers
# img_inputs = keras.Input(shape=(300, 300, 1,), name="img_input")
grasp_index = keras.Input(shape=(3,), name="grasp_input")
img_input = keras.Input(shape=(300, 300, 4))

# Maybe rescale/normalize as well?

preprocess = keras.layers.experimental.preprocessing.CenterCrop(height=300, width=300)(img_input)

# mnet = keras.applications.ResNet50()
# conv_pre = keras.layers.Conv2D(filters=3, kernel_size=(3, 3), activation=keras.activations.relu)(preprocess)
# preprocess = keras.applications.resnet.preprocess_input(conv_pre)
# mnetConv = mnet(conv_pre)

# reg = keras.layers.Dense(units=1000, activation=keras.activations.relu)(mnetConv)
# reg = keras.layers.Dense(units=1000, activation=keras.activations.relu)(reg)
# reg = keras.layers.Dense(units=1000, activation=keras.activations.relu)(reg)

# conv_reg = keras.layers.Dense(units=3)(reg)

# comb_out = keras.layers.Multiply()((conv_reg, grasp_index))
# comb_out = keras.layers.Dense(units=1, activation=keras.activations.sigmoid)(comb_out)

conv = keras.layers.Conv2D(filters=16, kernel_size=(3, 3), activation=keras.activations.relu)(preprocess)
# conv = keras.layers.BatchNormalization()(conv, training=True)
conv = keras.layers.Conv2D(filters=16, kernel_size=(3, 3), activation=keras.activations.relu)(conv)
# conv = keras.layers.BatchNormalization()(conv, training=True)
conv = keras.layers.MaxPooling2D(pool_size=(5, 5))(conv)
# conv = keras.layers.BatchNormalization()(conv, training=True)

conv = keras.layers.Conv2D(filters=32, kernel_size=(3, 3), activation=keras.activations.relu)(conv)
# conv = keras.layers.BatchNormalization()(conv, training=True)
conv = keras.layers.Conv2D(filters=32, kernel_size=(3, 3), activation=keras.activations.relu)(conv)
# conv = keras.layers.BatchNormalization()(conv, training=True)
conv = keras.layers.MaxPooling2D(pool_size=(5, 5))(conv)
# conv = keras.layers.BatchNormalization()(conv, training=True)

conv = keras.layers.Conv2D(filters=64, kernel_size=(3, 3), activation=keras.activations.relu)(conv)
conv = keras.layers.Conv2D(filters=64, kernel_size=(3, 3), activation=keras.activations.relu)(conv)
conv = keras.layers.BatchNormalization()(conv, training=True)
conv = keras.layers.MaxPooling2D(pool_size=(5, 5))(conv)

conv = keras.layers.GlobalAveragePooling2D()(conv)

# conv = keras.layers.BatchNormalization()(conv, training=True)
conv_reg = keras.layers.Dense(units=64, activation=keras.activations.relu)(conv)
conv_reg = keras.layers.Dense(units=64, activation=keras.activations.relu)(conv_reg)
conv_reg = keras.layers.Dropout(0.2)(conv_reg)
conv_reg = keras.layers.Dense(units=64, activation=keras.activations.relu)(conv_reg)

conv_reg = keras.layers.Dense(units=3)(conv_reg)

comb_out = keras.layers.Multiply()((conv_reg, grasp_index))
comb_out = keras.layers.Dense(units=1, activation=keras.activations.sigmoid)(comb_out)

# Model compilation
model = keras.Model(inputs=[grasp_index, img_input], outputs=[comb_out])
checkpt = keras.callbacks.ModelCheckpoint("./checkpoints/best_model.hdf5",
                                          monitor="accuracy",
                                          save_best_only=True,
                                          mode='auto',
                                          period=1)
model.compile(
    loss=keras.losses.BinaryCrossentropy(),
    optimizer=keras.optimizers.SGD(),
    metrics=[keras.metrics.BinaryAccuracy(name='accuracy')],
)

model.summary()

# Plot model
keras.utils.plot_model(model, "model.png", show_shapes=True)

model.fit(gen, validation_data=gen_val, epochs=500, callbacks=[checkpt])

# print(model.get_weights())

preds = model.predict_generator(gen)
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
print(correct / (correct + wrong))

# Save model
print("Saving model")
model.save("./model")
