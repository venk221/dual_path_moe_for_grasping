import numpy as np
import glob
import tensorflow as tf
import math
from tensorflow import keras
from scipy.ndimage.interpolation import rotate


def crop_around(img, startx, starty, crop, rot_angle):
    ret = img[startx - crop // 2:startx + crop // 2, starty - crop // 2:starty + crop // 2]
    return rotate(ret, angle=rot_angle * 180 / np.pi, reshape=False)


class ImageLoader(keras.utils.Sequence):
    def __init__(self, img_files, exp_resp, labels, grasps, batch_size):
        self.img_files = img_files
        self.exp_resp = exp_resp
        self.labels = labels
        self.grasps = grasps
        self.batch_size = batch_size

    def __len__(self):
        return math.ceil(len(self.img_files) / self.batch_size)

    def __getitem__(self, idx):
        img_set = self.img_files[idx * self.batch_size:(idx + 1) * self.batch_size]
        exp_set = np.array(self.exp_resp[idx * self.batch_size:(idx + 1) * self.batch_size])
        label_set = np.array(self.labels[idx * self.batch_size:(idx + 1) * self.batch_size])
        grasp_set = grasps[idx * self.batch_size:(idx + 1) * self.batch_size]

        # Here we need to return the arrays
        img_set = np.array([crop_around(np.load(img), int(grasp_set[idi][0]), int(grasp_set[idi][1]), 64, grasp_set[idi][2]) for idi, img in enumerate(img_set)])

        return [exp_set, img_set], label_set

dexnet_pos_results = glob.glob("../../processed_data/*/pcd*dex_result_pos.npy")
dexnet_neg_results = [f.replace('dex_result_pos', 'dex_result_neg') for f in dexnet_pos_results]
gen_depth_pos_results = [f.replace('dex_result_pos', 'gen_depth_result_pos') for f in dexnet_pos_results]
gen_depth_neg_results = [f.replace('dex_result_pos', 'gen_depth_result_neg') for f in dexnet_pos_results]
gen_color_pos_results = [f.replace('dex_result_pos', 'gen_rgb_result_pos') for f in dexnet_pos_results]
gen_color_neg_results = [f.replace('dex_result_pos', 'gen_rgb_result_neg') for f in dexnet_pos_results]

x1 = []
x2 = []
x3 = []
y1 = []
imgs = []
img_count = 0
grasps = []
for i in range(len(dexnet_pos_results)):
    # Image
    file = dexnet_pos_results[i].replace('dex_result_pos', 'rif')
    # Load positive results
    dex_pos = np.load(dexnet_pos_results[i])
    gen_depth_pos = np.load(gen_depth_pos_results[i])
    gen_rgb_pos = np.load(gen_color_pos_results[i])
    pos_grasps = np.load(dexnet_pos_results[i].replace('dex_result_pos', 'rpos'))
    for y in range(len(dex_pos)):
        imgs.append(file)
        x1.append(dex_pos[y])
        x2.append(gen_depth_pos[y])
        x3.append(gen_rgb_pos[y])
        y1.append(1)
        grasps.append(pos_grasps[y])
    # Load negative results
    dex_neg = np.load(dexnet_neg_results[i])
    gen_depth_neg = np.load(gen_depth_neg_results[i])
    gen_rgb_neg = np.load(gen_color_neg_results[i])
    neg_grasps = np.load(dexnet_neg_results[i].replace('dex_result_neg', 'rneg'))
    for y in range(len(dex_neg)):
        imgs.append(file)
        x1.append(dex_neg[y])
        x2.append(gen_depth_neg[y])
        x3.append(gen_rgb_neg[y])
        y1.append(0)
        grasps.append(neg_grasps[y])

def main():
    x = []
    # x = np.empty((len(x1), 2))
    for i in range(len(x1)):
        # x[i] = np.array([x1[i], x2[i]])
        x.append([x1[i], x2[i], x3[i]])
    gen = ImageLoader(imgs[:7250], x[:7250], y1[:7250], grasps[:7250], 64)
    val_gen = ImageLoader(imgs[7250:], x[7250:], y1[7250:], grasps[7250:], 1)

    # print(np_imgs.shape)
    # print(len(x1))
    # Input layers
    # img_inputs = keras.Input(shape=(300, 300, 1,), name="img_input")
    grasp_index = keras.Input(shape=(3,), name="grasp_input")
    img_input = keras.Input(shape=(64, 64, 4))

    # REPRESENTATION ONLY
    conv = keras.layers.Conv2D(filters=32, kernel_size=(3, 3), activation=keras.activations.relu)(img_input)
    conv = keras.layers.BatchNormalization()(conv, training=True)
    conv = keras.layers.MaxPooling2D(pool_size=(3, 3))(conv)

    # conv = keras.layers.BatchNormalization()(conv, training=True)
    conv = keras.layers.Conv2D(filters=16, kernel_size=(3, 3), activation=keras.activations.relu)(conv)
    conv = keras.layers.BatchNormalization()(conv, training=True)
    conv = keras.layers.MaxPooling2D(pool_size=(3, 3))(conv)

    # conv = keras.layers.BatchNormalization()(conv, training=True)
    conv = keras.layers.Conv2D(filters=8, kernel_size=(3, 3), activation=keras.activations.relu)(conv)
    conv = keras.layers.BatchNormalization()(conv, training=True)
    conv = keras.layers.MaxPooling2D(pool_size=(3, 3))(conv)

    conv = keras.layers.GlobalAveragePooling2D()(conv)
    conv_reg = keras.layers.Dense(units=8, use_bias=True, activation=keras.activations.relu)(conv)
    conv_reg = keras.layers.Dense(units=3, use_bias=True)(conv_reg)

    comb_out = keras.layers.Multiply()((conv_reg, grasp_index))
    # comb_out = keras.layers.Dot(axes=1)((conv_reg, conc_layer))
    comb_out = keras.layers.Dense(units=3, activation=keras.activations.relu)(comb_out)
    comb_out = keras.layers.Dense(units=1, activation=keras.activations.sigmoid)(comb_out)

    # Model compilation
    model = keras.Model(inputs=[grasp_index, img_input], outputs=[comb_out])
    model.compile(
        loss=keras.losses.BinaryCrossentropy(),
        optimizer=keras.optimizers.SGD(learning_rate=0.01),
        metrics=[keras.metrics.BinaryAccuracy(name='accuracy')]
    )

    model.summary()

    # Plot model
    keras.utils.plot_model(model, "dg_cnn_model.png", show_shapes=True)

    # model.fit(x=[x, np_imgs], y=y1, epochs=200)
    model.fit(gen, epochs=100, validation_data=val_gen)

    # print(model.get_weights())

    preds = model.predict_generator(gen)
    correct = 0
    wrong = 0
    correct = 0
    wrong = 0
    for i in range(len(preds)):
        if y1[i] == round(preds[i][0]):
            correct += 1
    print(correct / len(preds))

    print("Saving model")
    model.save("./model")


main()

