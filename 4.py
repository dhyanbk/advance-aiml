import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.regularizers import l1, l2

# Load + normalize
(trainX, trainY), (testX, testY) = fashion_mnist.load_data()
trainX, testX = trainX[..., None] / 255.0, testX[..., None] / 255.0

def build_and_evaluate(name, reg=None, drop=None):
    print(f"\n=== {name} ===")
    m = models.Sequential([
        layers.Conv2D(32, 3, activation='relu', input_shape=(28,28,1), kernel_regularizer=reg),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu', kernel_regularizer=reg),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation='relu', kernel_regularizer=reg),
        layers.Conv2D(128, 3, activation='relu', kernel_regularizer=reg),
        layers.Flatten(),
        layers.Dense(128, activation='relu', kernel_regularizer=reg),
        layers.Dense(10, activation='softmax')
    ])
    if drop:
        m.add(layers.Dropout(drop))
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    m.fit(trainX, trainY, epochs=5, batch_size=64, validation_split=0.2, verbose=1)
    loss, acc = m.evaluate(testX, testY)
    print(f"Test Accuracy: {acc*100:.2f}% | Loss: {loss:.2f}")

# Run all four models
build_and_evaluate("Base Model")
build_and_evaluate("L1 Regularization", reg=l1(0.001))
build_and_evaluate("L2 Regularization", reg=l2(0.001))
build_and_evaluate("Dropout", drop=0.5)
