"""
Example usage scripts for the Learning to Fly simulation.
Shows different ways to run and customize the simulation.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from world import World
from visualizer import run_simulation_with_visualization
from config import config

def basic_simulation():
    """Run a basic simulation with default settings"""
    print("Running basic simulation...")

    # Create world with default settings
    world = World()

    # Run with visualization
    run_simulation_with_visualization(world)

def custom_simulation():
    """Run simulation with custom parameters"""
    print("Running custom simulation...")

    # Create world with custom settings
    world = World(
        width=1200,
        height=800,
        bird_count=200,  # More birds
        food_count=80    # More food
    )

    # Customize genetic algorithm parameters
    world.genetic_algorithm.mutation_strategy.mutation_rate = 0.02
    world.genetic_algorithm.elitism_ratio = 0.15

    print(f"Custom world: {world.width}x{world.height}")
    print(f"Population: {len(world.birds)} birds, {len(world.food_manager.foods)} food")

    # Run with visualization
    run_simulation_with_visualization(world)

def headless_evolution():
    """Run evolution without visualization for performance"""
    print("Running headless evolution for 10 generations...")

    world = World(bird_count=100, food_count=50)
    world.start_simulation()

    for generation in range(10):
        print(f"\nGeneration {generation + 1}:")

        # Run one complete generation
        step_count = 0
        while world.step():
            step_count += 1

            # Progress indicator
            if step_count % 1000 == 0:
                stats = world.get_current_stats()
                progress = stats['progress'] * 100
                print(f"  Progress: {progress:.1f}% - Best fitness: {stats['best_fitness']:.2f}")

        # Print generation results
        if world.generation_stats:
            latest = world.generation_stats[-1]
            print(f"  Results: Best={latest.best_fitness:.2f}, "
                  f"Avg={latest.average_fitness:.2f}, "
                  f"Food eaten={latest.total_food_eaten}")

    print(f"\nEvolution complete!")
    print(f"Best fitness ever: {world.best_fitness_ever:.2f}")

def experiment_with_parameters():
    """Experiment with different evolutionary parameters"""
    print("Running parameter experiments...")

    experiments = [
        {"name": "High Mutation", "mutation_rate": 0.05, "elitism": 0.1},
        {"name": "Low Mutation", "mutation_rate": 0.005, "elitism": 0.1},
        {"name": "High Elitism", "mutation_rate": 0.01, "elitism": 0.3},
        {"name": "Low Elitism", "mutation_rate": 0.01, "elitism": 0.05}
    ]

    results = []

    for exp in experiments:
        print(f"\nRunning experiment: {exp['name']}")

        # Create world
        world = World(bird_count=50, food_count=30)

        # Set experimental parameters
        world.genetic_algorithm.mutation_strategy.mutation_rate = exp["mutation_rate"]
        world.genetic_algorithm.elitism_ratio = exp["elitism"]

        # Run for 5 generations
        world.start_simulation()

        for gen in range(5):
            while world.step():
                pass  # Run until generation complete

        # Record results
        if world.generation_stats:
            final_fitness = world.generation_stats[-1].best_fitness
            avg_fitness = np.mean([g.best_fitness for g in world.generation_stats])

            results.append({
                "experiment": exp["name"],
                "final_fitness": final_fitness,
                "average_fitness": avg_fitness,
                "parameters": exp
            })

            print(f"  Final fitness: {final_fitness:.2f}")
            print(f"  Average fitness: {avg_fitness:.2f}")

    # Print comparison
    print("\n" + "="*50)
    print("EXPERIMENT RESULTS COMPARISON")
    print("="*50)

    results.sort(key=lambda x: x["final_fitness"], reverse=True)

    for i, result in enumerate(results):
        print(f"{i+1}. {result['experiment']}: {result['final_fitness']:.2f}")
        print(f"   Parameters: {result['parameters']}")

def save_and_load_demo():
    """Demonstrate saving and loading simulation state"""
    print("Demonstrating save/load functionality...")

    # Create and run simulation
    world = World(bird_count=30, food_count=20)
    world.start_simulation()

    # Run for 3 generations
    for gen in range(3):
        while world.step():
            pass
        print(f"Generation {gen + 1} complete")

    # Save the simulation
    save_path = "demo_simulation.npz"
    world.save_simulation(save_path)
    print(f"Simulation saved to {save_path}")

    # Create new world and load the saved state
    new_world = World(bird_count=30, food_count=20)
    new_world.load_simulation(save_path)

    print(f"Simulation loaded - Generation: {new_world.current_generation}")
    print(f"Best fitness: {new_world.best_fitness_ever:.2f}")

    # Continue simulation
    print("Continuing simulation...")
    run_simulation_with_visualization(new_world)

if __name__ == "__main__":
    print("Learning to Fly - Example Usage")
    print("=" * 40)
    print("1. Basic simulation")
    print("2. Custom simulation")
    print("3. Headless evolution")
    print("4. Parameter experiments")
    print("5. Save/Load demo")
    print("=" * 40)

    choice = input("Enter choice (1-5): ").strip()

    if choice == "1":
        basic_simulation()
    elif choice == "2":
        custom_simulation()
    elif choice == "3":
        headless_evolution()
    elif choice == "4":
        experiment_with_parameters()
    elif choice == "5":
        save_and_load_demo()
    else:
        print("Invalid choice. Running basic simulation...")
        basic_simulation()
