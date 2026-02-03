from flask import Flask, jsonify, request
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import RMSprop
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Charger le modèle et ses poids
def load_model():
    model = Sequential()
    model.add(Conv1D(input_shape=(1478, 1), filters=32, kernel_size=24, padding='same', activation='relu'))
    model.add(MaxPooling1D(pool_size=6, strides=2))
    model.add(MaxPooling1D(pool_size=6, strides=2))
    model.add(Dropout(0.4))
    model.add(Flatten())
    model.add(Dense(5120, activation='relu'))
    model.add(Dense(91, activation='softmax'))
    model.compile(optimizer=RMSprop(), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.load_weights("trained_model_weights.weights.h5")
    return model

model = load_model()

# Fonction de prédiction
def predict(filename):
    sample_data = pd.read_csv(filename, header=None)
    predicted_probabilities = model.predict(sample_data.values.reshape((-1, sample_data.shape[1], 1)))
    predicted_classes = np.argmax(predicted_probabilities, axis=1)
    max_probabilities = np.max(predicted_probabilities, axis=1)
    unique_classes, counts = np.unique(predicted_classes, return_counts=True)
    most_common_class = unique_classes[np.argmax(counts)]
    confidence = max_probabilities[np.argmax(counts)]
    return most_common_class, confidence

@app.route('/upload', methods=['POST'])
def upload_file():
    result = None
    confidence = None
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({'result': "No file uploaded"})
        file = request.files['file']
        if file.filename == '':
            return jsonify({'result': "No file selected"})
        if file:
            filename = "uploaded_file.csv"
            file.save(filename)
            # Process the file or do any ad
        # Perform your file processing here, e.g., read the file, perform prediction, etc.
        result, confidence = predict(filename)
        #result = "File uploaded successfully"
        result = np.int64(result)
        result = int(result)
        confidence = np.float32(confidence)  # Example confidence value as float32
        confidence = float(confidence)  # Convert float32 to float
        return jsonify({'result': result, 'confidence': confidence})
        

if __name__ == '__main__':
    app.run(debug=True)
