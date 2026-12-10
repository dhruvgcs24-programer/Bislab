
import numpy as np
import matplotlib.pyplot as plt

# Environment
START = np.array([1.0, 1.0])
GOAL = np.array([9.0, 9.0])

# Circular obstacles: (x, y, radius)
obstacles = [
    (3, 3, 1.0),
    (5, 5, 1.2),
    (7, 7, 1.0),
    (7, 3, 0.8)
]

# PSO parameters
NUM_PARTICLES = 40
ITERATIONS = 100
NUM_WAYPOINTS = 5

W = 0.7
C1 = 1.5
C2 = 1.5

DIM = NUM_WAYPOINTS * 2

# Fitness function
def fitness(position):
    points = position.reshape(NUM_WAYPOINTS, 2)

    path = np.vstack([START, points, GOAL])

    # Total path length
    distance = np.sum(
        np.linalg.norm(np.diff(path, axis=0), axis=1)
    )

    # Obstacle collision penalty and safety penalty
    penalty = 0

    for i in range(len(path) - 1):
        a = path[i]
        b = path[i + 1]
        ab = b - a

        for ox, oy, radius in obstacles:
            center = np.array([ox, oy])

            # Closest point on path segment
            t = np.dot(center - a, ab) / (
                np.dot(ab, ab) + 1e-12
            )
            t = np.clip(t, 0, 1)

            closest = a + t * ab
            d = np.linalg.norm(center - closest)

            if d < radius + 0.35:
                penalty += 10000 + 1000 * (
                    radius + 0.35 - d
                )

    # Path smoothness
    directions = np.diff(path, axis=0)
    smoothness = np.sum(
        np.linalg.norm(np.diff(directions, axis=0), axis=1)
    )

    return distance + penalty + 0.2 * smoothness


# Initialize particles
particles = np.random.uniform(
    1, 9, (NUM_PARTICLES, DIM)
)

velocities = np.zeros((NUM_PARTICLES, DIM))

pbest = particles.copy()
pbest_scores = np.array([
    fitness(p) for p in particles
])

gbest_index = np.argmin(pbest_scores)
gbest = pbest[gbest_index].copy()
gbest_score = pbest_scores[gbest_index]

history = []

# PSO optimization
for iteration in range(ITERATIONS):

    for i in range(NUM_PARTICLES):

        r1 = np.random.rand(DIM)
        r2 = np.random.rand(DIM)

        velocities[i] = (
            W * velocities[i]
            + C1 * r1 * (pbest[i] - particles[i])
            + C2 * r2 * (gbest - particles[i])
        )

        particles[i] += velocities[i]

        particles[i] = np.clip(
            particles[i], 0, 10
        )

        score = fitness(particles[i])

        if score < pbest_scores[i]:
            pbest[i] = particles[i].copy()
            pbest_scores[i] = score

            if score < gbest_score:
                gbest = particles[i].copy()
                gbest_score = score

    history.append(gbest_score)

    if (iteration + 1) % 10 == 0:
        print(
            f"Iteration {iteration + 1}: "
            f"Best Cost = {gbest_score:.2f}"
        )


# Best path
best_path = np.vstack([
    START,
    gbest.reshape(NUM_WAYPOINTS, 2),
    GOAL
])

# Plot environment and path
fig, ax = plt.subplots(figsize=(8, 8))

for ox, oy, radius in obstacles:
    circle = plt.Circle(
        (ox, oy), radius,
        color='red', alpha=0.5
    )
    ax.add_patch(circle)

ax.plot(
    best_path[:, 0],
    best_path[:, 1],
    'b-o',
    label='Optimized Robot Path'
)

ax.scatter(*START, color='green', s=100, label='Start')
ax.scatter(*GOAL, color='purple', s=100, label='Goal')

ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.set_xlabel("X Coordinate")
ax.set_ylabel("Y Coordinate")
ax.set_title("PSO Robot Obstacle Avoidance")
ax.grid(True)
ax.legend()
ax.set_aspect('equal')

plt.show()

# Convergence graph
plt.figure(figsize=(8, 4))
plt.plot(history)
plt.xlabel("Iteration")
plt.ylabel("Best Fitness")
plt.title("PSO Convergence")
plt.grid(True)
plt.show()
