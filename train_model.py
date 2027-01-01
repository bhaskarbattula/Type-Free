import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
import os

def train_and_save():
    # Load digits (MNIST) - always works
    (X_mnist, y_mnist), (X_mnist_test, y_mnist_test) = mnist.load_data()
    X_mnist = X_mnist.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    y_mnist_cat = to_categorical(y_mnist, 10)

    # Build CNN model for digits (0-9)
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Train for 1 epoch
    model.fit(X_mnist, y_mnist_cat, epochs=1, batch_size=64, validation_split=0.1, verbose=1)

    # Save the trained model
    model.save('digit_model.keras')
    print("Model trained and saved as digit_model.keras")

    # Evaluate
    X_test = X_mnist_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    y_test_cat = to_categorical(y_mnist_test, 10)
    loss, accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Test accuracy: {accuracy*100:.2f}%")

if __name__ == '__main__':
    train_and_save()