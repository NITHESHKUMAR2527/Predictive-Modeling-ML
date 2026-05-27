import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("dataset.csv")

# Show dataset
print(data.head())

# Features and target
X = data[['Hours_Studied', 'Attendance', 'Sleep_Hours']]
y = data['Exam_Score']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict output
y_pred = model.predict(X_test)

# Accuracy
print("\nR2 Score:", r2_score(y_test, y_pred))

# Error
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))

# Visualization
plt.scatter(y_test, y_pred)

plt.xlabel("Actual Scores")
plt.ylabel("Predicted Scores")
plt.title("Actual vs Predicted Scores")

plt.show()