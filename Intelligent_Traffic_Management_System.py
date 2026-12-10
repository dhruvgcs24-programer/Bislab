
import numpy as np
import matplotlib.pyplot as plt

# Cuckoo Search Parameters
N = 15
MAX_ITER = 100
PA = 0.25

# Traffic density at four roads
traffic = np.array([80, 60, 90, 50])

# Fitness function: minimize total waiting time
def fitness(signal):
    waiting_time = np.sum(
        traffic / (signal + 1)
    )
    return waiting_time

# Generate initial nests (signal timings)
nests = np.random.uniform(10, 90, (N, 4))

best_history = []

# Cuckoo Search Algorithm
for iteration in range(MAX_ITER):

    for i in range(N):

        # Generate new solution using Levy-like random step
        step = np.random.normal(0, 1, 4)
        new_solution = nests[i] + step * 10

        new_solution = np.clip(new_solution, 10, 90)

        j = np.random.randint(N)

        if fitness(new_solution) < fitness(nests[j]):
            nests[j] = new_solution

    # Abandon some nests
    for i in range(N):
        if np.random.rand() < PA:
            nests[i] = np.random.uniform(10, 90, 4)

    # Find best solution
    scores = np.array([fitness(n) for n in nests])
    best = np.argmin(scores)

    best_history.append(scores[best])

    print(
        f"Iteration {iteration + 1}: "
        f"Best Waiting Cost = {scores[best]:.2f}"
    )

# Optimal traffic signal timings
best_signal = nests[np.argmin([
    fitness(n) for n in nests
])]

print("\nOptimal Traffic Signal Timings:")
for i, time in enumerate(best_signal):
    print(f"Road {i+1}: {time:.2f} seconds")

print("Minimum Waiting Cost:", fitness(best_signal))

# Plot convergence
plt.plot(best_history)
plt.xlabel("Iterations")
plt.ylabel("Waiting Cost")
plt.title("Cuckoo Search - Traffic Management")
plt.grid()
plt.show()

# Plot signal timings
plt.bar(
    ["Road 1", "Road 2", "Road 3", "Road 4"],
    best_signal
)
plt.xlabel("Roads")
plt.ylabel("Signal Duration (seconds)")
plt.title("Optimized Traffic Signal Timings")
plt.show()
