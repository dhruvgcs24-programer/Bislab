
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Generate sample air quality data
np.random.seed(42)

temperature = np.random.uniform(15, 40, 100)
humidity = np.random.uniform(20, 90, 100)
co = np.random.uniform(0.1, 5, 100)
pm25 = np.random.uniform(5, 150, 100)

# Air quality index (sample target)
aqi = (
    0.4 * pm25
    + 5 * co
    + 0.2 * temperature
    - 0.1 * humidity
    + np.random.normal(0, 3, 100)
)

X = np.column_stack([
    temperature, humidity, co, pm25
])

X_train, X_test, y_train, y_test = train_test_split(
    X, aqi, test_size=0.2, random_state=42
)

# Gene Expression Programming using symbolic regression
# Install: pip install gplearn
from gplearn.genetic import SymbolicRegressor

model = SymbolicRegressor(
    population_size=100,
    generations=20,
    tournament_size=10,
    function_set=['add', 'sub', 'mul', 'div'],
    metric='mean absolute error',
    random_state=42,
    verbose=1
)

# Train model
model.fit(X_train, y_train)

# Predict air quality
predictions = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nOptimized Air Quality Estimation")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

print("\nBest Evolved Expression:")
print(model._program)

# Plot actual vs predicted AQI
plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions)
plt.xlabel("Actual AQI")
plt.ylabel("Predicted AQI")
plt.title("Gene Expression Programming - Air Quality Estimation")
plt.grid()
plt.show()

# Plot prediction comparison
plt.figure(figsize=(8, 5))
plt.plot(y_test, label="Actual AQI", marker='o')
plt.plot(predictions, label="Predicted AQI", marker='x')
plt.xlabel("Test Samples")
plt.ylabel("AQI")
plt.title("Actual vs Predicted Air Quality")
plt.legend()
plt.grid()
plt.show()
