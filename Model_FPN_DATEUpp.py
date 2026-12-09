import numpy as np
from keras import Input
from keras.src.layers import Conv2D, MaxPooling2D, UpSampling2D, Add, Concatenate
from tensorflow.keras import models
from Segmentation_Evaluation import Seg_evaluation

def build_fpn(input_tensor):
    # Bottom-up pathway
    c1 = Conv2D(64, (3, 3), activation='relu', padding='same')(input_tensor)
    c2 = MaxPooling2D((2, 2))(c1)
    c2 = Conv2D(128, (3, 3), activation='relu', padding='same')(c2)
    c3 = MaxPooling2D((2, 2))(c2)
    c3 = Conv2D(256, (3, 3), activation='relu', padding='same')(c3)

    # Top-down pathway
    p3 = c3
    p2 = UpSampling2D((2, 2))(p3)
    p2 = Add()([p2, c2])
    p1 = UpSampling2D((2, 2))(p2)
    p1 = Add()([p1, c1])

    return p1, p2, p3

def build_dateuplusplus(p1, p2, p3,sol):
    # Apply dilated convolutions
    d1 = Conv2D(int(sol[0]), (3, 3), dilation_rate=2, activation='relu', padding='same')(p1)
    d2 = Conv2D(128, (3, 3), dilation_rate=2, activation='relu', padding='same')(p2)
    d3 = Conv2D(256, (3, 3), dilation_rate=2, activation='relu', padding='same')(p3)

    # Combine features
    u2 = UpSampling2D((2, 2))(d3)
    u2 = Concatenate()([u2, d2])
    u1 = UpSampling2D((2, 2))(u2)
    u1 = Concatenate()([u1, d1])

    # Final convolution
    output = Conv2D(1, (1, 1), activation='sigmoid')(u1)
    return output

def Model_(input_shape,sol):
    inputs = Input(shape=input_shape)
    p1, p2, p3 = build_fpn(inputs)
    outputs = build_dateuplusplus(p1, p2, p3,sol)
    model = models.Model(inputs=inputs, outputs=outputs)
    return model

def Model_FPN_DATEUpp(train_data, train_target, test_data, test_target,sol=None):
    if sol is None:
        sol = [5,0.01,100]
    input_shape = train_data.shape[1:]  # e.g., (128, 128, 3)
    model = Model_(input_shape,sol)
    model.compile(optimizer='adam', loss='binary_crossentropy',lr= sol[1], metrics=['accuracy'])
    model.fit(train_data, train_target, epochs=10, steps_per_epoc=int(sol[2]), validation_split=0.1)
    predictions = model.predict(test_data)
    segmented_images = (predictions > 0.5).astype(np.uint8)
    Eval = Seg_evaluation(segmented_images,test_target)
    return Eval,segmented_images
