
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

n_features = X.shape[1]

# GA parameters
POP_SIZE = 20
GENERATIONS = 30
MUTATION_RATE = 0.05
CROSSOVER_RATE = 0.8

alpha = 0.9
beta = 0.1

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Fitness function
def fitness(chromosome):
    selected = np.where(chromosome == 1)[0]

    if len(selected) == 0:
        return 0

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    scores = cross_val_score(
        model, X[:, selected], y,
        cv=cv, scoring="accuracy"
    )

    accuracy = scores.mean()
    feature_penalty = len(selected) / n_features

    return alpha * accuracy - beta * feature_penalty


# Initialize population
population = np.random.randint(
    0, 2, (POP_SIZE, n_features)
)

# Ensure every chromosome has at least one feature
for chromosome in population:
    if not chromosome.any():
        chromosome[np.random.randint(n_features)] = 1


# Genetic Algorithm
for generation in range(GENERATIONS):

    scores = np.array([
        fitness(chromosome)
        for chromosome in population
    ])

    # Elitism: preserve best chromosome
    best_idx = np.argmax(scores)
    best_chromosome = population[best_idx].copy()

    new_population = [best_chromosome]

    while len(new_population) < POP_SIZE:

        # Tournament selection
        def select_parent():
            candidates = np.random.choice(
                POP_SIZE, 3, replace=False
            )
            winner = candidates[np.argmax(scores[candidates])]
            return population[winner].copy()

        parent1 = select_parent()
        parent2 = select_parent()

        # Crossover
        child1, child2 = parent1.copy(), parent2.copy()

        if np.random.rand() < CROSSOVER_RATE:
            point = np.random.randint(1, n_features)

            child1 = np.concatenate([
                parent1[:point], parent2[point:]
            ])

            child2 = np.concatenate([
                parent2[:point], parent1[point:]
            ])

        # Mutation
        for child in [child1, child2]:
            mutation = np.random.rand(n_features) < MUTATION_RATE
            child[mutation] = 1 - child[mutation]

            if not child.any():
                child[np.random.randint(n_features)] = 1

            new_population.append(child)

            if len(new_population) >= POP_SIZE:
                break

    population = np.array(new_population[:POP_SIZE])

    print(
        f"Generation {generation + 1}: "
        f"Best Fitness = {scores[best_idx]:.4f}"
    )


# Final best solution
final_scores = np.array([
    fitness(chromosome)
    for chromosome in population
])

best = population[np.argmax(final_scores)]

selected_features = data.feature_names[best == 1]

print("\nSelected Features:")
print(selected_features)

print("Number of selected features:", best.sum())
print("Total features:", n_features)
