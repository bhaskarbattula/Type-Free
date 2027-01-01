import numpy as np
import cv2
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# Load and preprocess MNIST data
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Build CNN model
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

# Train model (just 2 epochs for demo)

model.fit(X_train, y_train, epochs=1, batch_size=64, validation_split=0.1)

# Evaluate model
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Model Test Accuracy: {test_acc*100:.2f}%")

# Drawing canvas setup
canvas = np.zeros((280, 280), dtype=np.uint8)
cv2.namedWindow("Draw Digit (Press 'P' to Predict, 'C' to Clear)")

def draw(event, x, y, flags, param):
    global canvas
    if event == cv2.EVENT_LBUTTONDOWN:
        cv2.circle(canvas, (x, y), 10, 255, -1)
    elif event == cv2.EVENT_MOUSEMOVE and flags == cv2.EVENT_FLAG_LBUTTON:
        cv2.circle(canvas, (x, y), 10, 255, -1)

cv2.setMouseCallback("Draw Digit (Press 'P' to Predict, 'C' to Clear)", draw)

# Main loop
while True:
    cv2.imshow("Draw Digit (Press 'P' to Predict, 'C' to Clear)", canvas)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('p'):  # Predict
        # Preprocess drawn image
        img = cv2.resize(canvas, (28, 28))

        img = img.reshape(1, 28, 28, 1).astype('float32') / 255.0
        pred = model.predict(img)
        digit = np.argmax(pred)
        confidence = np.max(pred)

        print(f"\nPredicted Digit: {digit} (Confidence: {confidence*100:.2f}%)")
        print("Class Probabilities:")
        for i, prob in enumerate(pred[0]):
            print(f"{i}: {prob*100:.2f}%")

    elif key == ord('c'):  # Clear
        canvas.fill(0)
    elif key == 27:  # ESC to exit
        break

cv2.destroyAllWindows()