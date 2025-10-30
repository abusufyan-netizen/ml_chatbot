import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
import streamlit as st
from PIL import Image, ImageOps

MODEL_PATH = "mnist_cnn_v2.keras"

@st.cache_resource(show_spinner=False)
def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            return model
        except Exception:
            # fallback to retrain
            os.remove(MODEL_PATH)

    # load data
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = x_train.reshape(-1,28,28,1)
    x_test = x_test.reshape(-1,28,28,1)

    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    with st.spinner('Training model (this may take several minutes)...'):
        model.fit(x_train, y_train, epochs=12, batch_size=128, validation_split=0.1, verbose=2)

    model.save(MODEL_PATH)
    return model

def preprocess_pil_image(pil_img):
    # pil_img: PIL.Image in grayscale or RGBA
    img = pil_img.convert('L')
    # invert so that digit is white on black (MNIST style)
    img = ImageOps.invert(img)
    img = img.resize((28,28))
    arr = np.array(img).astype('float32') / 255.0
    arr = arr.reshape(1,28,28,1)
    return arr, img
