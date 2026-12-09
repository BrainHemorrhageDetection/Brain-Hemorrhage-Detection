import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import cv2
from tf_explain.core.integrated_gradients import IntegratedGradients

# === Load model ===
model = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=True)
model.trainable = False


def Plot_AI():
    dir = './Images/'
    for a in range(3):
        file = dir + 'Dataset' + str(a + 1) + '/'
        for j in range(3):
            img_path = file + 'Original_' + str(j + 1) + '.jpg'
            img = image.load_img(img_path, target_size=(224, 224))
            x = image.img_to_array(img)
            x_input = np.expand_dims(x, axis=0)
            x_input = tf.keras.applications.mobilenet_v2.preprocess_input(x_input)

            # === Grad-CAM ===
            last_conv_layer_name = 'Conv_1'
            grad_model = Model([model.inputs], [model.get_layer(last_conv_layer_name).output, model.output])

            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(x_input)
                class_idx = tf.argmax(predictions[0])
                loss = predictions[:, class_idx]

            grads = tape.gradient(loss, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_outputs = conv_outputs[0]
            heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

            heatmap = np.maximum(heatmap, 0)
            heatmap /= tf.reduce_max(heatmap)
            heatmap = cv2.resize(heatmap.numpy(), (224, 224))
            heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)

            img_orig = cv2.imread(img_path)
            img_orig = cv2.resize(img_orig, (224, 224))
            superimposed_img = heatmap_color * 0.4 + img_orig

            # === Integrated Gradients ===
            explainer_ig = IntegratedGradients()
            ig_vis = explainer_ig.explain(
                validation_data=(x_input, None),
                model=model,
                class_index=int(class_idx)
            )

            # === Occlusion map (from ground truth mask) ===
            mask_path = file + 'Segmeted_' + str(j + 1) + '.jpg'
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (224, 224))
            mask_bin = mask > 127  # white = affected region

            occlusion_image = img_orig.copy()
            pink_color = [255, 0, 255]  # RGB for pink
            occlusion_image[mask_bin] = pink_color

            # === PLOTTING ===
            plt.figure(figsize=(20, 5))

            # Original
            plt.subplot(1, 4, 1)
            plt.imshow(cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB))
            plt.title('Original Image')

            # Grad-CAM
            plt.subplot(1, 4, 2)
            plt.imshow(cv2.cvtColor(superimposed_img.astype(np.uint8), cv2.COLOR_BGR2RGB))
            plt.title('Grad-CAM')

            # Integrated Gradients
            plt.subplot(1, 4, 3)
            plt.imshow(ig_vis)
            plt.title('Integrated Gradients')

            # Occlusion
            plt.subplot(1, 4, 4)
            plt.imshow(cv2.cvtColor(occlusion_image.astype(np.uint8), cv2.COLOR_BGR2RGB))
            plt.title('Detected')

            plt.tight_layout()
            path = './Images/Dataset'+str(a+1)+'/ExpalianbleAI_'+str(j+1)+'.jpg'
            plt.savefig(path)
            plt.show()


if __name__ == '__main__':
    Plot_AI()
