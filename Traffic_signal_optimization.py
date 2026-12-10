
import numpy as np
import matplotlib.pyplot as plt

# Traffic network parameters
NUM_INTERSECTIONS = 6
MAX_ITERATIONS = 50

# Initial traffic density at each intersection
traffic = np.array([80, 60, 90, 50, 70, 40])

# Initial signal timings
signal = np.random.randint(20, 60, NUM_INTERSECTIONS)

# Fitness function
def fitness(signal):
    waiting_time = np.sum(
        traffic / (signal + 1)
    )
    return waiting_time

history = []

# Parallel Cellular Algorithm
for iteration in range(MAX_ITERATIONS):

    new_signal = signal.copy()

    # Process all intersections
    for i in range(NUM_INTERSECTIONS):

        neighbors = []

        if i > 0:
            neighbors.append(signal[i - 1])

        if i < NUM_INTERSECTIONS - 1:
            neighbors.append(signal[i + 1])

        # Calculate neighborhood average
        if neighbors:
            avg = np.mean(neighbors)
        else:
            avg = signal[i]

        # Update signal timing
        new_signal[i] = (
            0.5 * signal[i] + 0.5 * avg
            + np.random.uniform(-3, 3)
        )

    # Apply signal timing constraints
    signal = np.clip(new_signal, 10, 90)

    history.append(fitness(signal))

    print(
        f"Iteration {iteration + 1}: "
        f"Waiting Cost = {fitness(signal):.2f}"
    )

# Display optimized signal timings
print("\nOptimized Traffic Signal Timings:")

for i, timing in enumerate(signal):
    print(f"Intersection {i+1}: {timing:.2f} seconds")

print("Total Waiting Cost:", fitness(signal))

# Plot convergence
plt.figure(figsize=(8, 4))
plt.plot(history)
plt.xlabel("Iterations")
plt.ylabel("Waiting Cost")
plt.title("Parallel Cellular Algorithm - Traffic Optimization")
plt.grid()
plt.show()

# Plot signal timings
plt.figure(figsize=(8, 4))
plt.bar(
    [f"Junction {i+1}" for i in range(NUM_INTERSECTIONS)],
    signal
)
plt.xlabel("Intersections")
plt.ylabel("Green Signal Duration (seconds)")
plt.title("Optimized Traffic Signal Timings")
plt.show()
