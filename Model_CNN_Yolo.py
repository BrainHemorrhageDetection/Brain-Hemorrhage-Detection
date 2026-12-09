from keras import Input, Model
from keras.src.layers import Conv2D, BatchNormalization, Activation, Add, Multiply, MaxPooling2D, UpSampling2D, \
    concatenate
import numpy as np

from Segmentation_Evaluation import Seg_evaluation


def build_cnn_yolo_seg_model(input_shape):
    inputs = Input(shape=input_shape)

    # CNN Backbone
    x = Conv2D(32, 3, activation='relu', padding='same')(inputs)
    x = MaxPooling2D()(x)
    x = Conv2D(64, 3, activation='relu', padding='same')(x)
    x = MaxPooling2D()(x)
    x = Conv2D(128, 3, activation='relu', padding='same')(x)

    # YOLO-style Head - upsampling like U-Net
    x = UpSampling2D()(x)
    x = Conv2D(64, 3, activation='relu', padding='same')(x)
    x = UpSampling2D()(x)
    x = Conv2D(32, 3, activation='relu', padding='same')(x)

    # Output Segmentation Map
    outputs = Conv2D(1, 1, activation='sigmoid', padding='same')(x)

    return Model(inputs, outputs)

def Model_CNN_Yolo(train_data, train_target, test_data, test_target):

    input_shape = train_data.shape[1:]

    model = build_cnn_yolo_seg_model(input_shape)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    model.fit(train_data, train_target, epochs=10, batch_size=8, validation_split=0.1, verbose=1)

    pred = model.predict(test_data)
    segmented_test_images = (pred > 0.5).astype(np.uint8)  # Binary masks
    Eval = Seg_evaluation(segmented_test_images,test_target)
    return Eval,segmented_test_images
