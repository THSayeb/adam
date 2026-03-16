import tensorflow as tf
from tensorflow.keras import layers, models
from matplotlib import pyplot as plt

(x_test, y_test), (x_train, y_train) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

models = models.Sequential(
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dense(128, activation="softmax")
)

models.compile(optimizer='adam',
               loss='sparse_categorical_crossentropy',
               metrics=['accuracy'])

models.fit(x_train, y_train, epochs=5)
test_loss, test_acc = models.evaluate(x_test, y_test)
print('\nTest accuracy:', test_acc)

plt.show(x_test[0], cmap=plt.cm.binary)
plt.show(models.predict(x_test)[0])
plt.show()