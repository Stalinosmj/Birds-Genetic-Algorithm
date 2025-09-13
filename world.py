"""
World implementation for the Learning to Fly simulation.
Manages the complete simulation environment including birds, food, and evolution.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import time
import os
from pathlib import Path

from bird import Bird, create_random_bird
from food import FoodManager
from neural_network import NetworkTopology
from genetic_algorithm import GeneticAlgorithm, Individual
from config import config

@dataclass
class GenerationStats:
    """Statistics for a single generation"""
    generation: int
    population_size: int
    best_fitness: float
    average_fitness: float
    worst_fitness: float
    total_food_eaten: int
    birds_that_ate: int
    simulation_time: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'generation': self.generation,
            'population_size': self.population_size,
            'best_fitness': self.best_fitness,
            'average_fitness': self.average_fitness,
            'worst_fitness': self.worst_fitness,
            'total_food_eaten': self.total_food_eaten,
            'birds_that_ate': self.birds_that_ate,
            'simulation_time': self.simulation_time
        }

class World:
    """
    Main world class that manages the complete simulation.

    Handles:
    - Bird population management
    - Food distribution and consumption
    - Genetic algorithm evolution
    - Statistics tracking
    - Simulation timing
    """

    def __init__(self, 
                 width: int = None,
                 height: int = None,
                 bird_count: int = None,
                 food_count: int = None):
        """
        Initialize the world.

        Args:
            width: World width (defaults to config)
            height: World height (defaults to config)
            bird_count: Number of birds (defaults to config)
            food_count: Number of food items (defaults to config)
        """
        # World dimensions
        self.width = width or config.WORLD_WIDTH
        self.height = height or config.WORLD_HEIGHT

        # Population settings
        self.bird_count = bird_count or config.BIRD_COUNT
        self.food_count = food_count or config.FOOD_COUNT

        # Initialize components
        self.food_manager = FoodManager(self.width, self.height, self.food_count)
        self.birds: List[Bird] = []

        # Genetic algorithm setup
        self._setup_genetic_algorithm()

        # Simulation state
        self.current_generation = 0
        self.current_step = 0
        self.generation_start_time = 0.0
        self.simulation_running = False

        # Statistics tracking
        self.generation_stats: List[GenerationStats] = []
        self.best_bird_ever: Optional[Bird] = None
        self.best_fitness_ever = -float('inf')

        # Create initial population
        self._create_initial_population()

        # Create save directories
        self._create_directories()

    def _setup_genetic_algorithm(self) -> None:
        """Setup the genetic algorithm for bird evolution"""
        # Calculate genome size from neural network topology
        topology = NetworkTopology(
            input_size=config.BRAIN_INPUT_SIZE,
            hidden_layers=config.BRAIN_HIDDEN_LAYERS,
            output_size=config.BRAIN_OUTPUT_SIZE
        )

        # Create a temporary network to get weight count
        from neural_network import NeuralNetwork
        temp_network = NeuralNetwork(topology)
        genome_size = temp_network.weight_count

        # Fitness function for genetic algorithm
        def bird_fitness_function(individual: Individual) -> float:
            """Fitness function that evaluates a bird's genome"""
            # This will be set during evaluation
            return individual.fitness

        # Create genetic algorithm
        self.genetic_algorithm = GeneticAlgorithm(
            population_size=self.bird_count,
            genome_size=genome_size,
            fitness_function=bird_fitness_function,
            elitism_ratio=config.ELITISM_RATIO
        )

        # Store topology for creating new networks
        self.network_topology = topology

    def _create_initial_population(self) -> None:
        """Create initial population of birds"""
        self.birds.clear()

        for _ in range(self.bird_count):
            # Random position
            x = np.random.uniform(0, self.width)
            y = np.random.uniform(0, self.height)

            # Create bird with random brain
            bird = create_random_bird(self.width, self.height)
            bird.x, bird.y = x, y

            self.birds.append(bird)

        print(f"Created initial population of {len(self.birds)} birds")

    def _create_directories(self) -> None:
        """Create necessary directories for saving data"""
        directories = [config.SAVE_DIR, config.STATS_DIR, "logs"]

        for directory in directories:
            Path(directory).mkdir(exist_ok=True)

    def step(self, dt: float = 1.0) -> bool:
        """
        Perform one simulation step.

        Args:
            dt: Time delta for this step

        Returns:
            True if generation should continue, False if generation is complete
        """
        if not self.simulation_running:
            return False

        # Update all birds
        food_positions = self.food_manager.get_active_food_positions()

        for bird in self.birds:
            if not bird.alive:
                continue

            # Update bird behavior
            bird.update(food_positions, dt)

            # Check for food consumption
            food_eaten, energy_gained = self.food_manager.check_food_consumption(
                bird.x, bird.y, config.BIRD_RADIUS * 2
            )

            if food_eaten:
                bird.food_eaten += 1
                bird.fitness += energy_gained

        # Update food manager
        self.food_manager.update(dt)

        # Update simulation state
        self.current_step += 1

        # Check if generation should end
        generation_complete = (self.current_step >= config.GENERATION_LENGTH)

        if generation_complete:
            self._end_generation()
            return False

        return True

    def _end_generation(self) -> None:
        """End current generation and prepare for evolution"""
        # Calculate final fitness for all birds
        for bird in self.birds:
            bird.calculate_final_fitness()

        # Record generation statistics
        self._record_generation_stats()

        # Evolve population
        self._evolve_population()

        # Reset for next generation
        self._start_new_generation()

    def _record_generation_stats(self) -> None:
        """Record statistics for the current generation"""
        fitnesses = [bird.fitness for bird in self.birds]
        food_counts = [bird.food_eaten for bird in self.birds]

        generation_time = time.time() - self.generation_start_time

        stats = GenerationStats(
            generation=self.current_generation,
            population_size=len(self.birds),
            best_fitness=max(fitnesses) if fitnesses else 0.0,
            average_fitness=np.mean(fitnesses) if fitnesses else 0.0,
            worst_fitness=min(fitnesses) if fitnesses else 0.0,
            total_food_eaten=sum(food_counts),
            birds_that_ate=sum(1 for count in food_counts if count > 0),
            simulation_time=generation_time
        )

        self.generation_stats.append(stats)

        # Track best bird ever
        best_bird = max(self.birds, key=lambda b: b.fitness)
        if best_bird.fitness > self.best_fitness_ever:
            self.best_fitness_ever = best_bird.fitness
            self.best_bird_ever = best_bird.clone()

        print(f"Generation {self.current_generation} complete:")
        print(f"  Best fitness: {stats.best_fitness:.2f}")
        print(f"  Average fitness: {stats.average_fitness:.2f}")
        print(f"  Total food eaten: {stats.total_food_eaten}")
        print(f"  Birds that ate: {stats.birds_that_ate}/{stats.population_size}")
        print(f"  Time: {stats.simulation_time:.2f}s")

    def _evolve_population(self) -> None:
        """Use genetic algorithm to evolve the bird population"""
        # Convert birds to genetic algorithm individuals
        individuals = []
        for bird in self.birds:
            individual = Individual(
                genome=bird.get_genome(),
                fitness=bird.fitness
            )
            individuals.append(individual)

        # Set population in genetic algorithm
        self.genetic_algorithm.population = individuals

        # Evolve one generation
        self.genetic_algorithm.evaluate_population()
        self.genetic_algorithm.evolve_generation()

        # Convert evolved individuals back to birds
        evolved_individuals = self.genetic_algorithm.population

        for i, (bird, individual) in enumerate(zip(self.birds, evolved_individuals)):
            bird.set_genome(individual.genome)

    def _start_new_generation(self) -> None:
        """Prepare for the next generation"""
        # Reset all birds
        for bird in self.birds:
            # Random starting position
            x = np.random.uniform(0, self.width)
            y = np.random.uniform(0, self.height)
            bird.reset_for_new_generation(x, y)

        # Reset food
        self.food_manager.reset_all_food()
        self.food_manager.redistribute_food("random")

        # Reset simulation state
        self.current_generation += 1
        self.current_step = 0
        self.generation_start_time = time.time()

    def start_simulation(self) -> None:
        """Start the simulation"""
        if not self.simulation_running:
            self.simulation_running = True
            self.generation_start_time = time.time()
            print(f"Simulation started - Generation {self.current_generation}")

    def pause_simulation(self) -> None:
        """Pause the simulation"""
        self.simulation_running = False
        print("Simulation paused")

    def reset_simulation(self) -> None:
        """Reset the simulation to initial state"""
        self.simulation_running = False
        self.current_generation = 0
        self.current_step = 0
        self.generation_stats.clear()
        self.best_bird_ever = None
        self.best_fitness_ever = -float('inf')

        # Recreate initial population
        self._create_initial_population()

        # Reset food
        self.food_manager.reset_all_food()
        self.food_manager.redistribute_food("random")

        print("Simulation reset")

    def skip_to_end_of_generation(self) -> None:
        """Fast-forward to the end of current generation"""
        if not self.simulation_running:
            return

        print("Fast-forwarding generation...")

        # Run simulation without visualization
        while self.step(dt=1.0):
            pass  # Continue until generation ends

        print("Fast-forward complete")

    def get_current_stats(self) -> Dict[str, Any]:
        """Get current simulation statistics"""
        if not self.birds:
            return {}

        fitnesses = [bird.fitness for bird in self.birds if bird.alive]
        food_counts = [bird.food_eaten for bird in self.birds if bird.alive]

        return {
            'generation': self.current_generation,
            'step': self.current_step,
            'progress': self.current_step / config.GENERATION_LENGTH,
            'alive_birds': len([b for b in self.birds if b.alive]),
            'total_birds': len(self.birds),
            'best_fitness': max(fitnesses) if fitnesses else 0.0,
            'average_fitness': np.mean(fitnesses) if fitnesses else 0.0,
            'total_food_eaten': sum(food_counts),
            'active_food': len(self.food_manager.get_active_food_positions()),
            'food_stats': self.food_manager.get_statistics()
        }

    def save_simulation(self, filepath: str) -> None:
        """Save current simulation state"""
        save_data = {
            'generation': self.current_generation,
            'step': self.current_step,
            'generation_stats': [stats.to_dict() for stats in self.generation_stats],
            'best_fitness_ever': self.best_fitness_ever,
            'config': config.__dict__,
            'birds': [(bird.get_genome(), bird.fitness, bird.food_eaten) 
                     for bird in self.birds]
        }

        np.savez_compressed(filepath, **save_data)
        print(f"Simulation saved to {filepath}")

    def load_simulation(self, filepath: str) -> None:
        """Load simulation state from file"""
        data = np.load(filepath, allow_pickle=True)

        self.current_generation = int(data['generation'])
        self.current_step = int(data['step'])
        self.best_fitness_ever = float(data['best_fitness_ever'])

        # Reconstruct generation stats
        self.generation_stats = []
        for stats_dict in data['generation_stats']:
            stats = GenerationStats(**stats_dict)
            self.generation_stats.append(stats)

        # Reconstruct birds
        bird_data = data['birds']
        self.birds = []

        for genome, fitness, food_eaten in bird_data:
            bird = create_random_bird(self.width, self.height)
            bird.set_genome(genome)
            bird.fitness = fitness
            bird.food_eaten = food_eaten
            self.birds.append(bird)

        print(f"Simulation loaded from {filepath}")
        print(f"Generation: {self.current_generation}, Step: {self.current_step}")

    def export_best_bird(self, filepath: str) -> None:
        """Export the best bird's brain to file"""
        if self.best_bird_ever is None:
            print("No best bird available to export")
            return

        self.best_bird_ever.brain.save(filepath)
        print(f"Best bird brain exported to {filepath}")

    def get_generation_history(self) -> List[Dict[str, Any]]:
        """Get complete generation history"""
        return [stats.to_dict() for stats in self.generation_stats]

# Example usage and testing
if __name__ == "__main__":
    # Create world
    world = World(width=800, height=600, bird_count=50, food_count=30)

    print(f"Created world: {world.width}x{world.height}")
    print(f"Birds: {len(world.birds)}, Food: {len(world.food_manager)}")

    # Run a few simulation steps
    world.start_simulation()

    for step in range(10):
        if not world.step():
            break

        stats = world.get_current_stats()
        print(f"Step {step + 1}: "
              f"Best fitness: {stats['best_fitness']:.2f}, "
              f"Food eaten: {stats['total_food_eaten']}")

    print("Test simulation complete")
