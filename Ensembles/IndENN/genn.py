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
        neg_grasp_count.append(len(np.load(dexnet_neg_result)))
        for g2 in np.load(dexnet_neg_result):
            x1.append(g2)
            y1.append(0)
    dex_neg_result = dex_pos_result.replace('pos', 'neg')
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

# Input layers
grasp_index = keras.Input(shape=(3,), name="grasp_input")

# Fit layers
fit_layer = keras.layers.Dense(units=30, activation=keras.activations.relu)(grasp_index)
fit_layer = keras.layers.Dense(units=30)(fit_layer)
fit_layer = keras.layers.Dense(units=30, activation=keras.activations.relu)(fit_layer)
fit_layer = keras.layers.Dense(units=30)(fit_layer)
fit_layer = keras.layers.Dense(units=30, activation=keras.activations.relu)(fit_layer)
fit_layer = keras.layers.Dense(units=30)(fit_layer)
fit_layer = keras.layers.Dense(units=30, activation=keras.activations.relu)(fit_layer)
fit_layer = keras.layers.Dense(units=30)(fit_layer)


# Gating layer
output = keras.layers.Dense(units=1,
                            use_bias=True,
                            activation=keras.activations.sigmoid)(fit_layer)

# Model compilation
model = keras.Model(inputs=grasp_index, outputs=[output])
model.compile(
    loss=keras.losses.BinaryCrossentropy(),
    optimizer=keras.optimizers.Adam(),
    metrics=[keras.metrics.BinaryAccuracy(name='accuracy')]
)

model.summary()

# Plot model
keras.utils.plot_model(model, "model.png", show_shapes=True)

# Combine data and fit model
x = []
for i in range(len(x1)):
    x.append([x1[i], x2[i], x3[i]])

model.fit(x, y1, epochs=25)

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

# Save model
print("Saving model")
model.save("./model")
