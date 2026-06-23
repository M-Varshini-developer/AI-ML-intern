import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

print("Current Folder:", os.getcwd())
print("Files in Folder:")
print(os.listdir())


# Load Dataset
df = pd.read_csv(r"D:\internship\Housing.csv")

# Display first few rows
print(df.head())

# Features (Input)
X = df[['area', 'bedrooms', 'bathrooms', 'stories', 'parking']]

# Target (Output)
y = df['price']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.show()

# Evaluation
print("\nModel Performance")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("R2 Score :", r2_score(y_test, y_pred))

# Custom Prediction
sample_house = [[5000, 3, 2, 2, 1]]
predicted_price = model.predict(sample_house)

print("\nPredicted House Price:", predicted_price[0])