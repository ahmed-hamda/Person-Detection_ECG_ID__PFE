import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import RMSprop
from sklearn.model_selection import train_test_split
import pickle
from numba import jit, cuda

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    # Restrict TensorFlow to only use the first GPU
    try:
        tf.config.experimental.set_visible_devices(gpus[0], 'GPU')
        logical_gpus = tf.config.experimental.list_logical_devices('GPU')
        print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
    except RuntimeError as e:
        # Visible devices must be set before GPUs have been initialized
        print(e)


def train_model():
    dfs = []
    fixed_number = 1478

    for i in range(1, 91):
        data = pd.read_csv(fr"C:\Users\msi\Desktop\R-c\DB_conv_1seul_rec\per{i}.csv", header=None)
        data['Class'] = i
        data.rename(columns={data.columns[-1]: fixed_number}, inplace=True)
        dfs.append(data)

    df = pd.concat(dfs, ignore_index=True)

    # Séparation des caractéristiques (X) et des étiquettes (Y)
    X_train_list, X_test_list, y_train_list, y_test_list = [], [], [], []

    for i in range(len(dfs)):
        X = dfs[i].iloc[:, :-1]
        Y = dfs[i].iloc[:, -1]
        X_tr, X_ts, y_tr, y_ts = train_test_split(X, Y, test_size=0.30, random_state=42)
        X_train_list.append(X_tr)
        X_test_list.append(X_ts)
        y_train_list.append(y_tr)
        y_test_list.append(y_ts)

    X_train = pd.concat(X_train_list, ignore_index=True)
    X_test = pd.concat(X_test_list, ignore_index=True)
    y_train = pd.concat(y_train_list, ignore_index=True)
    y_test = pd.concat(y_test_list, ignore_index=True)

    # Création du modèle
    model = Sequential()
    model.add(Conv1D(input_shape=(X_train.shape[1], 1), filters=32, kernel_size=24, padding='same', activation='relu'))
    model.add(MaxPooling1D(pool_size=6, strides=2))
    model.add(MaxPooling1D(pool_size=6, strides=2))
    model.add(Dropout(0.4))
    model.add(Flatten())
    model.add(Dense(5120, activation='relu'))
    model.add(Dense(91, activation='softmax'))

    # Compilation du modèle
    model.compile(optimizer=RMSprop(), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # Entraînement du modèle
    model.fit(X_train.values.reshape((-1, X_train.shape[1], 1)), y_train, batch_size=1024, epochs=600, shuffle=True, validation_data=(X_test.values.reshape((-1, X_test.shape[1], 1)), y_test))

    return model

def save_model_weights(model, filename):
    model.save_weights(filename)

def load_model_weights(model, filename):
    model.load_weights(filename)

def predict(model, filename):
    sample_data = pd.read_csv(filename, header=None)
    predicted_probabilities = model.predict(sample_data.values.reshape((-1, sample_data.shape[1], 1)))
    predicted_classes = np.argmax(predicted_probabilities, axis=1)
    unique_classes, counts = np.unique(predicted_classes, return_counts=True)
    most_common_class = unique_classes[np.argmax(counts)]
    return most_common_class

if __name__ == "__main__":
    trained_model = train_model()
    # Sauvegarder les poids du modèle une fois qu'il est entraîné
    save_model_weights(trained_model, "trained_model_weights.weights.h5")