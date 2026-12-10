
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

# Network topology (nodes and connections)
graph = {
    0: {1: 2, 2: 4},
    1: {0: 2, 2: 1, 3: 7},
    2: {0: 4, 1: 1, 3: 3, 4: 5},
    3: {1: 7, 2: 3, 4: 2, 5: 4},
    4: {2: 5, 3: 2, 5: 1},
    5: {3: 4, 4: 1}
}

# ACO Parameters
NUM_ANTS = 10
ITERATIONS = 50
ALPHA = 1.0
BETA = 2.0
EVAPORATION = 0.5
Q = 100

START = 0
DESTINATION = 5

# Initialize pheromone levels
pheromones = {}

for node in graph:
    for neighbor in graph[node]:
        pheromones[(node, neighbor)] = 1.0

# Calculate path distance
def path_distance(path):
    distance = 0

    for i in range(len(path) - 1):
        distance += graph[path[i]][path[i + 1]]

    return distance


# Select next node using probability
def select_next_node(current, visited):
    candidates = [
        node for node in graph[current]
        if node not in visited
    ]

    if not candidates:
        return None

    probabilities = []

    for node in candidates:
        pheromone = pheromones[(current, node)]
        heuristic = 1 / graph[current][node]

        probability = (
            (pheromone ** ALPHA) *
            (heuristic ** BETA)
        )

        probabilities.append(probability)

    probabilities = np.array(probabilities)
    probabilities /= probabilities.sum()

    return np.random.choice(candidates, p=probabilities)


# Ant Colony Optimization
best_path = None
best_distance = float('inf')

for iteration in range(ITERATIONS):

    all_paths = []

    for ant in range(NUM_ANTS):

        current = START
        path = [START]
        visited = {START}

        while current != DESTINATION:

            next_node = select_next_node(current, visited)

            if next_node is None:
                break

            path.append(next_node)
            visited.add(next_node)
            current = next_node

        # Check if destination is reached
        if current == DESTINATION:

            distance = path_distance(path)
            all_paths.append((path, distance))

            if distance < best_distance:
                best_distance = distance
                best_path = path.copy()

    # Pheromone evaporation
    for edge in pheromones:
        pheromones[edge] *= (1 - EVAPORATION)

    # Pheromone deposition
    for path, distance in all_paths:
        deposit = Q / distance

        for i in range(len(path) - 1):
            edge = (path[i], path[i + 1])
            reverse_edge = (path[i + 1], path[i])

            pheromones[edge] += deposit
            pheromones[reverse_edge] += deposit

    print(
        f"Iteration {iteration + 1}: "
        f"Best Distance = {best_distance}"
    )


# Display optimal route
print("\nOptimal Data Packet Route:", best_path)
print("Minimum Routing Cost:", best_distance)


# Visualize network
G = nx.Graph()

for node in graph:
    for neighbor, weight in graph[node].items():
        G.add_edge(node, neighbor, weight=weight)

pos = nx.spring_layout(G, seed=42)

plt.figure(figsize=(9, 6))

# Draw network nodes and edges
nx.draw(
    G, pos,
    with_labels=True,
    node_color='lightblue',
    node_size=1000,
    font_size=12
)

# Display edge weights
edge_labels = nx.get_edge_attributes(G, 'weight')
nx.draw_networkx_edge_labels(
    G, pos,
    edge_labels=edge_labels
)

# Highlight optimal route
if best_path:
    route_edges = [
        (best_path[i], best_path[i + 1])
        for i in range(len(best_path) - 1)
    ]

    nx.draw_networkx_edges(
        G, pos,
        edgelist=route_edges,
        edge_color='red',
        width=3
    )

plt.title("Ant Colony Optimization - Data Packet Routing")
plt.show()
