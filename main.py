import tensorflow as tf
from tensorflow.keras import layers, models
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image

# Train using MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# Load download.png image for testing
img = Image.open('download.png').convert('L')  # Convert to grayscale
img = img.resize((28, 28))  # Resize to 28x28 to match MNIST format
img_array = np.array(img) / 255.0

# Create model (fixed variable name conflict)
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')  # 10 units for digits 0-9
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train, epochs=5)

# Test with the download.png image
# Ensure image is properly shaped (1, 28, 28) and values are in range [0,1]
img_array = img_array.reshape(1, 28, 28)
prediction = model.predict(img_array)
predicted_class = np.argmax(prediction)
confidence = np.max(prediction) * 100
print(f'\nPredicted class: {predicted_class} with {confidence:.2f}% confidence')

# Display the custom image
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(img_array.reshape(28, 28), cmap=plt.cm.binary)
plt.title('Your Image (download.png)')
plt.axis('off')

# Display a random test image for comparison
plt.subplot(1, 3, 2)
plt.imshow(x_test[0], cmap=plt.cm.binary)
plt.title('Sample Test Image')
plt.axis('off')

# Show prediction probabilities as bar chart
plt.subplot(1, 3, 3)
plt.bar(range(10), prediction[0])
plt.title(f'Prediction: Digit {predicted_class}')
plt.xlabel('Digit')
plt.ylabel('Probability')
plt.xticks(range(10))

plt.tight_layout()
plt.show()