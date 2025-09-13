"""
Basic tests for the Learning to Fly simulation components.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from neural_network import NeuralNetwork, NetworkTopology
from genetic_algorithm import GeneticAlgorithm, Individual, GaussianMutation
from bird import Bird, create_random_bird
from food import FoodManager
from world import World

def test_neural_network():
    """Test neural network functionality"""
    print("Testing Neural Network...")

    # Create network topology
    topology = NetworkTopology(input_size=5, hidden_layers=(8, 4), output_size=2)
    network = NeuralNetwork(topology)

    # Test forward pass
    test_input = np.array([0.1, 0.5, 0.8, 0.3, 0.9])
    output = network.forward(test_input)

    assert len(output) == 2, f"Expected 2 outputs, got {len(output)}"
    assert network.weight_count > 0, "Network should have weights"

    print(f"  ✓ Network created with {network.weight_count} weights")
    print(f"  ✓ Forward pass: {test_input} -> {output}")

def test_genetic_algorithm():
    """Test genetic algorithm functionality"""
    print("Testing Genetic Algorithm...")

    def simple_fitness(individual):
        return np.sum(individual.genome)

    ga = GeneticAlgorithm(
        population_size=20,
        genome_size=10,
        fitness_function=simple_fitness
    )

    # Test evolution
    for gen in range(3):
        ga.evaluate_population()
        best_fitness = max(ind.fitness for ind in ga.population)
        ga.evolve_generation()

    assert len(ga.population) == 20, "Population size should remain constant"
    assert ga.generation == 3, f"Should be at generation 3, got {ga.generation}"

    print(f"  ✓ Population evolved for 3 generations")
    print(f"  ✓ Final best fitness: {best_fitness:.2f}")

def test_bird():
    """Test bird functionality"""
    print("Testing Bird...")

    bird = create_random_bird(800, 600)

    # Test vision
    food_positions = [(100, 100), (200, 200), (300, 150)]
    vision = bird.see(food_positions)

    assert len(vision) == 5, f"Expected 5 vision values, got {len(vision)}"
    assert all(0 <= v <= 1 for v in vision), "Vision values should be normalized [0,1]"

    # Test movement
    initial_x, initial_y = bird.x, bird.y
    bird.update(food_positions)

    # Bird should have moved (unless speed is 0)
    moved = (bird.x != initial_x) or (bird.y != initial_y)

    print(f"  ✓ Vision working: {vision}")
    print(f"  ✓ Bird moved: {moved}")
    print(f"  ✓ Brain has {bird.brain.weight_count} weights")

def test_food_manager():
    """Test food manager functionality"""
    print("Testing Food Manager...")

    food_manager = FoodManager(800, 600, 20)

    # Test food creation
    assert len(food_manager.foods) == 20, "Should create 20 food items"

    # Test food consumption
    food = food_manager.foods[0]
    original_count = len(food_manager.get_active_food_positions())

    eaten, energy = food_manager.check_food_consumption(food.x, food.y, 10.0)

    if eaten:
        new_count = len(food_manager.get_active_food_positions())
        assert new_count == original_count - 1, "Food count should decrease after eating"

    print(f"  ✓ Created {len(food_manager.foods)} food items")
    print(f"  ✓ Food consumption test: eaten={eaten}, energy={energy}")

def test_world():
    """Test world integration"""
    print("Testing World...")

    world = World(width=400, height=300, bird_count=10, food_count=15)

    # Test initialization
    assert len(world.birds) == 10, "Should create 10 birds"
    assert len(world.food_manager.foods) == 15, "Should create 15 food items"

    # Test simulation step
    world.start_simulation()

    initial_step = world.current_step
    world.step()

    assert world.current_step == initial_step + 1, "Step counter should increment"

    print(f"  ✓ World created: {world.width}x{world.height}")
    print(f"  ✓ Population: {len(world.birds)} birds, {len(world.food_manager.foods)} food")
    print(f"  ✓ Simulation step successful")

def run_all_tests():
    """Run all tests"""
    print("=" * 50)
    print("RUNNING LEARNING TO FLY TESTS")
    print("=" * 50)

    tests = [
        test_neural_network,
        test_genetic_algorithm,
        test_bird,
        test_food_manager,
        test_world
    ]

    passed = 0
    total = len(tests)

    for test_func in tests:
        try:
            test_func()
            passed += 1
            print("")
        except Exception as e:
            print(f"  ✗ Test failed: {e}")
            print("")

    print("=" * 50)
    print(f"TESTS COMPLETED: {passed}/{total} passed")
    print("=" * 50)

    if passed == total:
        print("🎉 All tests passed! The simulation is ready to run.")
    else:
        print("❌ Some tests failed. Please check the implementation.")

if __name__ == "__main__":
    run_all_tests()
