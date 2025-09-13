"""
Genetic Algorithm implementation for evolving neural networks.
Implements selection, crossover, and mutation operators.
"""

import numpy as np
from typing import List, Tuple, Callable, Optional
from dataclasses import dataclass
import random
from abc import ABC, abstractmethod

@dataclass
class Individual:
    """Represents an individual in the genetic algorithm population"""
    genome: np.ndarray  # The genes (neural network weights)
    fitness: float = 0.0  # Fitness score
    age: int = 0  # Generation age

    def __len__(self) -> int:
        return len(self.genome)

class SelectionStrategy(ABC):
    """Abstract base class for selection strategies"""

    @abstractmethod
    def select(self, population: List[Individual], num_parents: int) -> List[Individual]:
        """Select parents from population for reproduction"""
        pass

class TournamentSelection(SelectionStrategy):
    """Tournament selection strategy"""

    def __init__(self, tournament_size: int = 5):
        self.tournament_size = tournament_size

    def select(self, population: List[Individual], num_parents: int) -> List[Individual]:
        """Select parents using tournament selection"""
        parents = []

        for _ in range(num_parents):
            # Random tournament
            tournament = random.sample(population, 
                                     min(self.tournament_size, len(population)))
            # Select best from tournament
            winner = max(tournament, key=lambda ind: ind.fitness)
            parents.append(winner)

        return parents

class RouletteWheelSelection(SelectionStrategy):
    """Roulette wheel (fitness proportionate) selection"""

    def select(self, population: List[Individual], num_parents: int) -> List[Individual]:
        """Select parents using roulette wheel selection"""
        # Calculate fitness sum
        total_fitness = sum(max(0, ind.fitness) for ind in population)

        if total_fitness == 0:
            # If all fitnesses are 0 or negative, use random selection
            return random.choices(population, k=num_parents)

        # Calculate selection probabilities
        probabilities = [max(0, ind.fitness) / total_fitness for ind in population]

        # Select parents based on probabilities
        parents = np.random.choice(population, size=num_parents, 
                                 p=probabilities, replace=True).tolist()

        return parents

class CrossoverStrategy(ABC):
    """Abstract base class for crossover strategies"""

    @abstractmethod
    def crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        """Create offspring from two parents"""
        pass

class UniformCrossover(CrossoverStrategy):
    """Uniform crossover strategy"""

    def __init__(self, crossover_rate: float = 0.5):
        self.crossover_rate = crossover_rate

    def crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        """Create offspring using uniform crossover"""
        genome_size = len(parent1.genome)

        # Create masks for gene selection
        mask1 = np.random.random(genome_size) < self.crossover_rate
        mask2 = ~mask1  # Inverse mask

        # Create offspring genomes
        child1_genome = np.where(mask1, parent1.genome, parent2.genome)
        child2_genome = np.where(mask1, parent2.genome, parent1.genome)

        child1 = Individual(genome=child1_genome)
        child2 = Individual(genome=child2_genome)

        return child1, child2

class SinglePointCrossover(CrossoverStrategy):
    """Single point crossover strategy"""

    def crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        """Create offspring using single-point crossover"""
        genome_size = len(parent1.genome)
        crossover_point = random.randint(1, genome_size - 1)

        # Create offspring genomes
        child1_genome = np.concatenate([
            parent1.genome[:crossover_point],
            parent2.genome[crossover_point:]
        ])

        child2_genome = np.concatenate([
            parent2.genome[:crossover_point],
            parent1.genome[crossover_point:]
        ])

        child1 = Individual(genome=child1_genome)
        child2 = Individual(genome=child2_genome)

        return child1, child2

class MutationStrategy(ABC):
    """Abstract base class for mutation strategies"""

    @abstractmethod
    def mutate(self, individual: Individual) -> Individual:
        """Apply mutation to an individual"""
        pass

class GaussianMutation(MutationStrategy):
    """Gaussian mutation strategy"""

    def __init__(self, mutation_rate: float = 0.01, mutation_strength: float = 0.1):
        self.mutation_rate = mutation_rate
        self.mutation_strength = mutation_strength

    def mutate(self, individual: Individual) -> Individual:
        """Apply Gaussian mutation to an individual"""
        mutated_genome = individual.genome.copy()

        # Create mutation mask
        mutation_mask = np.random.random(len(mutated_genome)) < self.mutation_rate

        # Apply Gaussian noise to selected genes
        noise = np.random.normal(0, self.mutation_strength, len(mutated_genome))
        mutated_genome[mutation_mask] += noise[mutation_mask]

        return Individual(genome=mutated_genome)

class GeneticAlgorithm:
    """
    Main Genetic Algorithm class for evolving neural networks.
    """

    def __init__(self,
                 population_size: int,
                 genome_size: int,
                 fitness_function: Callable[[Individual], float],
                 selection_strategy: SelectionStrategy = None,
                 crossover_strategy: CrossoverStrategy = None,
                 mutation_strategy: MutationStrategy = None,
                 elitism_ratio: float = 0.1):
        """
        Initialize the genetic algorithm.

        Args:
            population_size: Size of the population
            genome_size: Size of each individual's genome
            fitness_function: Function to evaluate individual fitness
            selection_strategy: Strategy for parent selection
            crossover_strategy: Strategy for creating offspring
            mutation_strategy: Strategy for mutation
            elitism_ratio: Fraction of best individuals to keep unchanged
        """
        self.population_size = population_size
        self.genome_size = genome_size
        self.fitness_function = fitness_function
        self.elitism_ratio = elitism_ratio

        # Default strategies if not provided
        self.selection_strategy = selection_strategy or TournamentSelection()
        self.crossover_strategy = crossover_strategy or UniformCrossover()
        self.mutation_strategy = mutation_strategy or GaussianMutation()

        # Initialize population
        self.population = self._create_initial_population()
        self.generation = 0
        self.best_individual: Optional[Individual] = None
        self.fitness_history: List[Tuple[float, float, float]] = []  # (best, avg, worst)

    def _create_initial_population(self) -> List[Individual]:
        """Create initial population with random genomes"""
        population = []

        for _ in range(self.population_size):
            # Initialize genome with small random values
            genome = np.random.normal(0, 0.5, self.genome_size)
            individual = Individual(genome=genome)
            population.append(individual)

        return population

    def evaluate_population(self) -> None:
        """Evaluate fitness for all individuals in the population"""
        for individual in self.population:
            individual.fitness = self.fitness_function(individual)

        # Update best individual
        current_best = max(self.population, key=lambda ind: ind.fitness)
        if self.best_individual is None or current_best.fitness > self.best_individual.fitness:
            self.best_individual = Individual(
                genome=current_best.genome.copy(),
                fitness=current_best.fitness,
                age=self.generation
            )

        # Update fitness history
        fitnesses = [ind.fitness for ind in self.population]
        self.fitness_history.append((
            max(fitnesses),
            np.mean(fitnesses),
            min(fitnesses)
        ))

    def evolve_generation(self) -> None:
        """Evolve the population by one generation"""
        # Sort population by fitness (descending)
        self.population.sort(key=lambda ind: ind.fitness, reverse=True)

        # Calculate number of elites to keep
        num_elites = int(self.population_size * self.elitism_ratio)
        elites = self.population[:num_elites].copy()

        # Create new population
        new_population = []

        # Keep elites
        for elite in elites:
            new_population.append(Individual(
                genome=elite.genome.copy(),
                fitness=elite.fitness,
                age=elite.age + 1
            ))

        # Generate offspring to fill remaining slots
        while len(new_population) < self.population_size:
            # Select parents
            parents = self.selection_strategy.select(self.population, 2)
            parent1, parent2 = parents[0], parents[1]

            # Create offspring through crossover
            child1, child2 = self.crossover_strategy.crossover(parent1, parent2)

            # Apply mutation
            child1 = self.mutation_strategy.mutate(child1)
            child2 = self.mutation_strategy.mutate(child2)

            # Add children to new population
            new_population.extend([child1, child2])

        # Ensure exact population size
        self.population = new_population[:self.population_size]
        self.generation += 1

    def get_statistics(self) -> dict:
        """Get current population statistics"""
        if not self.fitness_history:
            return {}

        best_fitness, avg_fitness, worst_fitness = self.fitness_history[-1]

        return {
            'generation': self.generation,
            'population_size': len(self.population),
            'best_fitness': best_fitness,
            'average_fitness': avg_fitness,
            'worst_fitness': worst_fitness,
            'fitness_std': np.std([ind.fitness for ind in self.population]),
            'best_individual': self.best_individual
        }

    def save_population(self, filepath: str) -> None:
        """Save current population to file"""
        population_data = {
            'generation': self.generation,
            'population': [(ind.genome, ind.fitness, ind.age) for ind in self.population],
            'fitness_history': self.fitness_history
        }
        np.savez(filepath, **population_data)

    def load_population(self, filepath: str) -> None:
        """Load population from file"""
        data = np.load(filepath, allow_pickle=True)

        self.generation = int(data['generation'])
        self.fitness_history = data['fitness_history'].tolist()

        # Reconstruct population
        population_data = data['population']
        self.population = []

        for genome, fitness, age in population_data:
            individual = Individual(genome=genome, fitness=fitness, age=age)
            self.population.append(individual)

# Example usage and testing
if __name__ == "__main__":
    # Define a simple fitness function (maximize sum of genome)
    def simple_fitness(individual: Individual) -> float:
        return np.sum(individual.genome)

    # Create genetic algorithm
    ga = GeneticAlgorithm(
        population_size=50,
        genome_size=10,
        fitness_function=simple_fitness,
        elitism_ratio=0.1
    )

    # Run evolution for a few generations
    print("Evolution started...")
    for gen in range(10):
        ga.evaluate_population()
        stats = ga.get_statistics()
        print(f"Generation {gen}: Best={stats['best_fitness']:.2f}, "
              f"Avg={stats['average_fitness']:.2f}")
        ga.evolve_generation()

    print(f"\nBest individual found: {ga.best_individual}")
