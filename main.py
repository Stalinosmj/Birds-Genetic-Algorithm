"""
Main entry point for the Learning to Fly simulation.
Provides command-line interface and runs the complete simulation.
"""

import argparse
import sys
import os
from pathlib import Path
import numpy as np

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from world import World
from visualizer import run_simulation_with_visualization
from config import config, Config
from data_analyzer import SimulationAnalyzer

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Learning to Fly - Evolution Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                              # Run with default settings
  python main.py --birds 200 --food 100     # Custom population
  python main.py --headless --generations 50 # Run without GUI for 50 generations
  python main.py --load simulation.npz       # Load saved simulation
  python main.py --analyze stats/            # Analyze saved statistics
        """
    )

    # Simulation parameters
    parser.add_argument('--birds', type=int, default=config.BIRD_COUNT,
                       help=f'Number of birds (default: {config.BIRD_COUNT})')
    parser.add_argument('--food', type=int, default=config.FOOD_COUNT,
                       help=f'Number of food items (default: {config.FOOD_COUNT})')
    parser.add_argument('--width', type=int, default=config.WORLD_WIDTH,
                       help=f'World width (default: {config.WORLD_WIDTH})')
    parser.add_argument('--height', type=int, default=config.WORLD_HEIGHT,
                       help=f'World height (default: {config.WORLD_HEIGHT})')

    # Evolution parameters
    parser.add_argument('--mutation-rate', type=float, default=config.MUTATION_RATE,
                       help=f'Mutation rate (default: {config.MUTATION_RATE})')
    parser.add_argument('--crossover-rate', type=float, default=config.CROSSOVER_RATE,
                       help=f'Crossover rate (default: {config.CROSSOVER_RATE})')
    parser.add_argument('--elitism', type=float, default=config.ELITISM_RATIO,
                       help=f'Elitism ratio (default: {config.ELITISM_RATIO})')

    # Runtime options
    parser.add_argument('--headless', action='store_true',
                       help='Run without visualization')
    parser.add_argument('--generations', type=int, default=None,
                       help='Number of generations to run (default: unlimited)')
    parser.add_argument('--fast', action='store_true',
                       help='Enable fast mode (skip some visualization)')

    # File operations
    parser.add_argument('--load', type=str,
                       help='Load simulation from file')
    parser.add_argument('--save', type=str,
                       help='Save simulation to file after running')
    parser.add_argument('--config', type=str,
                       help='Load configuration from JSON file')
    parser.add_argument('--export-best', type=str,
                       help='Export best bird brain to file')

    # Analysis
    parser.add_argument('--analyze', type=str,
                       help='Analyze saved simulation data directory')

    # Debug options
    parser.add_argument('--seed', type=int,
                       help='Random seed for reproducibility')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')

    return parser.parse_args()

def setup_environment(args):
    """Setup environment based on arguments"""
    # Set random seed if provided
    if args.seed is not None:
        np.random.seed(args.seed)
        print(f"Random seed set to: {args.seed}")

    # Load custom configuration if provided
    if args.config:
        global config
        config = Config.from_json(args.config)
        print(f"Configuration loaded from: {args.config}")

    # Override config with command line arguments
    if hasattr(config, 'BIRD_COUNT'):
        config.BIRD_COUNT = args.birds
    if hasattr(config, 'FOOD_COUNT'):
        config.FOOD_COUNT = args.food
    if hasattr(config, 'WORLD_WIDTH'):
        config.WORLD_WIDTH = args.width
    if hasattr(config, 'WORLD_HEIGHT'):
        config.WORLD_HEIGHT = args.height
    if hasattr(config, 'MUTATION_RATE'):
        config.MUTATION_RATE = args.mutation_rate
    if hasattr(config, 'CROSSOVER_RATE'):
        config.CROSSOVER_RATE = args.crossover_rate
    if hasattr(config, 'ELITISM_RATIO'):
        config.ELITISM_RATIO = args.elitism

def create_world(args) -> World:
    """Create world instance based on arguments"""
    world = World(
        width=args.width,
        height=args.height,
        bird_count=args.birds,
        food_count=args.food
    )

    # Load simulation if specified
    if args.load:
        if not os.path.exists(args.load):
            print(f"Error: Simulation file '{args.load}' not found")
            sys.exit(1)

        world.load_simulation(args.load)
        print(f"Simulation loaded from: {args.load}")

    return world

def run_headless_simulation(world: World, generations: int = None, verbose: bool = False):
    """Run simulation without visualization"""
    print("Running headless simulation...")
    print(f"World: {world.width}x{world.height}")
    print(f"Birds: {world.bird_count}, Food: {world.food_count}")

    if generations:
        print(f"Target generations: {generations}")
    else:
        print("Running until interrupted (Ctrl+C)")

    world.start_simulation()

    try:
        generation_count = 0
        while True:
            # Check if we should stop
            if generations and generation_count >= generations:
                print(f"Completed {generations} generations")
                break

            # Run one generation
            step_count = 0
            while world.step():
                step_count += 1

                # Progress update
                if verbose and step_count % 1000 == 0:
                    stats = world.get_current_stats()
                    print(f"  Step {step_count}: Best fitness: {stats['best_fitness']:.2f}")

            generation_count += 1

            # Print generation summary
            if world.generation_stats:
                latest_stats = world.generation_stats[-1]
                print(f"Generation {latest_stats.generation}: "
                      f"Best: {latest_stats.best_fitness:.2f}, "
                      f"Avg: {latest_stats.average_fitness:.2f}, "
                      f"Food eaten: {latest_stats.total_food_eaten}")

    except KeyboardInterrupt:
        print("\nSimulation interrupted by user")

    print(f"Simulation completed after {len(world.generation_stats)} generations")

def run_visual_simulation(world: World, fast_mode: bool = False):
    """Run simulation with visualization"""
    print("Starting visual simulation...")
    print("Press H in the simulation window for help")

    try:
        run_simulation_with_visualization(world)
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user")

def analyze_simulation_data(data_directory: str):
    """Analyze saved simulation data"""
    if not os.path.exists(data_directory):
        print(f"Error: Data directory '{data_directory}' not found")
        return

    print(f"Analyzing simulation data in: {data_directory}")

    try:
        analyzer = SimulationAnalyzer(data_directory)
        analyzer.generate_full_report()
    except Exception as e:
        print(f"Error analyzing data: {e}")

def save_simulation_data(world: World, filepath: str):
    """Save simulation data to file"""
    try:
        world.save_simulation(filepath)
        print(f"Simulation saved to: {filepath}")
    except Exception as e:
        print(f"Error saving simulation: {e}")

def export_best_bird(world: World, filepath: str):
    """Export best bird brain"""
    try:
        world.export_best_bird(filepath)
        print(f"Best bird exported to: {filepath}")
    except Exception as e:
        print(f"Error exporting best bird: {e}")

def print_simulation_summary(world: World):
    """Print final simulation summary"""
    if not world.generation_stats:
        return

    print("\n" + "="*50)
    print("SIMULATION SUMMARY")
    print("="*50)

    # Overall stats
    total_generations = len(world.generation_stats)
    best_generation_stats = max(world.generation_stats, key=lambda x: x.best_fitness)

    print(f"Total generations: {total_generations}")
    print(f"Best fitness ever: {world.best_fitness_ever:.2f}")
    print(f"Best generation: {best_generation_stats.generation}")
    print(f"Best generation fitness: {best_generation_stats.best_fitness:.2f}")

    # Recent performance
    if len(world.generation_stats) >= 5:
        recent_stats = world.generation_stats[-5:]
        avg_recent_fitness = np.mean([s.average_fitness for s in recent_stats])
        print(f"Average fitness (last 5 gen): {avg_recent_fitness:.2f}")

    # Population stats
    if world.birds:
        total_food_eaten = sum(bird.food_eaten for bird in world.birds)
        birds_that_ate = sum(1 for bird in world.birds if bird.food_eaten > 0)
        print(f"Total food eaten (current gen): {total_food_eaten}")
        print(f"Birds that ate food: {birds_that_ate}/{len(world.birds)}")

    print("="*50)

def main():
    """Main function"""
    print("Learning to Fly - Evolution Simulation")
    print("=" * 50)

    args = parse_arguments()

    # Handle analysis mode
    if args.analyze:
        analyze_simulation_data(args.analyze)
        return

    # Setup environment
    setup_environment(args)

    # Create world
    world = create_world(args)

    try:
        # Run simulation
        if args.headless:
            run_headless_simulation(world, args.generations, args.verbose)
        else:
            run_visual_simulation(world, args.fast)

    except Exception as e:
        print(f"Error during simulation: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()

    finally:
        # Save results if requested
        if args.save:
            save_simulation_data(world, args.save)

        # Export best bird if requested
        if args.export_best:
            export_best_bird(world, args.export_best)

        # Print summary
        print_simulation_summary(world)

if __name__ == "__main__":
    main()
