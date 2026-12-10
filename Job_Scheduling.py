
import numpy as np
import matplotlib.pyplot as plt

# Job processing times
jobs = np.array([5, 8, 3, 6, 4, 7, 2, 9])

# GWO Parameters
N = 20
MAX_ITER = 100
NUM_MACHINES = 3
NUM_JOBS = len(jobs)

# Initialize wolf positions
wolves = np.random.randint(
    0, NUM_MACHINES, (N, NUM_JOBS)
)

# Fitness function: minimize makespan
def fitness(schedule):
    machine_times = np.zeros(NUM_MACHINES)

    for i, machine in enumerate(schedule):
        machine_times[machine] += jobs[i]

    return np.max(machine_times)


best_history = []

# Grey Wolf Optimization
for iteration in range(MAX_ITER):

    scores = np.array([fitness(w) for w in wolves])

    # Identify Alpha, Beta and Delta wolves
    sorted_indices = np.argsort(scores)

    alpha = wolves[sorted_indices[0]].copy()
    beta = wolves[sorted_indices[1]].copy()
    delta = wolves[sorted_indices[2]].copy()

    a = 2 - 2 * iteration / MAX_ITER

    new_wolves = []

    for i in range(N):

        X1 = alpha.copy()
        X2 = beta.copy()
        X3 = delta.copy()

        for j in range(NUM_JOBS):

            r1, r2 = np.random.rand(), np.random.rand()
            A1 = 2 * a * r1 - a
            C1 = 2 * r2
            D_alpha = abs(C1 * alpha[j] - wolves[i, j])
            X1[j] = alpha[j] - A1 * D_alpha

            r1, r2 = np.random.rand(), np.random.rand()
            A2 = 2 * a * r1 - a
            C2 = 2 * r2
            D_beta = abs(C2 * beta[j] - wolves[i, j])
            X2[j] = beta[j] - A2 * D_beta

            r1, r2 = np.random.rand(), np.random.rand()
            A3 = 2 * a * r1 - a
            C3 = 2 * r2
            D_delta = abs(C3 * delta[j] - wolves[i, j])
            X3[j] = delta[j] - A3 * D_delta

        new_position = np.round(
            (X1 + X2 + X3) / 3
        ).astype(int)

        new_position = np.clip(
            new_position, 0, NUM_MACHINES - 1
        )

        new_wolves.append(new_position)

    wolves = np.array(new_wolves)

    best_history.append(fitness(alpha))

    print(
        f"Iteration {iteration + 1}: "
        f"Best Makespan = {fitness(alpha)}"
    )

# Find optimal schedule
scores = np.array([fitness(w) for w in wolves])
best_schedule = wolves[np.argmin(scores)]

print("\nOptimal Job Scheduling:")
for i, machine in enumerate(best_schedule):
    print(f"Job {i+1} -> Machine {machine+1}")

print("Minimum Makespan:", fitness(best_schedule))

# Plot convergence
plt.plot(best_history)
plt.xlabel("Iterations")
plt.ylabel("Makespan")
plt.title("GWO - Job Scheduling Optimization")
plt.grid()
plt.show()

# Plot machine workload
machine_times = np.zeros(NUM_MACHINES)

for i, machine in enumerate(best_schedule):
    machine_times[machine] += jobs[i]

plt.bar(
    [f"Machine {i+1}" for i in range(NUM_MACHINES)],
    machine_times
)

plt.xlabel("Machines")
plt.ylabel("Total Processing Time")
plt.title("Optimized Job Distribution")
plt.show()
