import numpy as np
from keras import Input, Model
from keras.src.layers import Conv2D, BatchNormalization, Activation, Add, Multiply, MaxPooling2D, UpSampling2D, \
    concatenate

from Segmentation_Evaluation import Seg_evaluation


# Residual block
def residual_block(x, filters):
    shortcut = x
    x = Conv2D(filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Add()([shortcut, x])
    return Activation('relu')(x)


# Attention block
def attention_block(x, gating, inter_shape):
    theta_x = Conv2D(inter_shape, (1, 1), padding='same')(x)
    phi_g = Conv2D(inter_shape, (1, 1), padding='same')(gating)
    add_xg = Add()([theta_x, phi_g])
    act_xg = Activation('relu')(add_xg)
    psi = Conv2D(1, (1, 1), padding='same')(act_xg)
    sigmoid_xg = Activation('sigmoid')(psi)
    return Multiply()([x, sigmoid_xg])


# Residual Attention U-Net
def residual_attention_unet(input_shape):
    inputs = Input(input_shape)

    # Encoder
    conv1 = residual_block(inputs, 64)
    pool1 = MaxPooling2D()(conv1)

    conv2 = residual_block(pool1, 128)
    pool2 = MaxPooling2D()(conv2)

    conv3 = residual_block(pool2, 256)
    pool3 = MaxPooling2D()(conv3)

    conv4 = residual_block(pool3, 512)

    # Decoder with attention
    att3 = attention_block(conv3, conv4, 256)
    up3 = UpSampling2D()(conv4)
    merge3 = concatenate([att3, up3])
    conv5 = residual_block(merge3, 256)

    att2 = attention_block(conv2, conv5, 128)
    up2 = UpSampling2D()(conv5)
    merge2 = concatenate([att2, up2])
    conv6 = residual_block(merge2, 128)

    att1 = attention_block(conv1, conv6, 64)
    up1 = UpSampling2D()(conv6)
    merge1 = concatenate([att1, up1])
    conv7 = residual_block(merge1, 64)

    output = Conv2D(1, (1, 1), activation='sigmoid')(conv7)
    return Model(inputs, output)

def Model_ResAttU_Net(train_data, train_target, test_data, test_target):
    input_shape = train_data.shape[1:]

    model = residual_attention_unet(input_shape)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    model.fit(train_data, train_target, epochs=10, batch_size=8, validation_split=0.1, verbose=1)

    segmented_images = model.predict(test_data)
    segmented_images = (segmented_images > 0.5).astype(np.uint8)  # binary mask
    Eval = Seg_evaluation(segmented_images,test_target)
    return Eval,segmented_images
