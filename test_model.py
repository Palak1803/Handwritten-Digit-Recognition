
from sklearn.datasets import fetch_openml
import joblib
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("digit_model.pkl")

print("Model loaded successfully!")

# Load MNIST dataset
mnist = fetch_openml(
    "mnist_784",
    version=1,
    as_frame=False
)

X = mnist.data
y = mnist.target.astype(int)

# Select a few images
for i in range(10):

    image = X[i].reshape(28, 28)

    # Predict digit
    prediction = model.predict([X[i]])[0]

    actual = y[i]

    print("Actual Digit:", actual)
    print("Predicted Digit:", prediction)

    if prediction == actual:
        print("Result: Correct prediction!")
    else:
        print("Result: Incorrect prediction!")

    print("----------------------")

    # Display image
    plt.imshow(image, cmap="gray")
    plt.title(
        f"Actual: {actual} | Predicted: {prediction}"
    )
    plt.axis("off")
    plt.show()
