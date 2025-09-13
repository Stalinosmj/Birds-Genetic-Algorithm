"""
Bird implementation for the Learning to Fly simulation.
Each bird has vision (eyes) and a brain (neural network) to navigate the world.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
import math

from neural_network import NeuralNetwork, NetworkTopology
from config import config

@dataclass
class Eye:
    """Represents a single eye with a specific field of view angle"""
    fov_angle: float  # Field of view angle in degrees
    max_range: float  # Maximum vision distance

    def cast_ray(self, bird_x: float, bird_y: float, bird_rotation: float, 
                 food_positions: List[Tuple[float, float]]) -> float:
        """
        Cast a ray from the bird's position in the eye's direction.
        Returns the distance to the nearest food (normalized to [0, 1]).

        Args:
            bird_x, bird_y: Bird's position
            bird_rotation: Bird's rotation in degrees
            food_positions: List of food positions

        Returns:
            Normalized distance (0.0 = food at max range or beyond, 1.0 = food right next to bird)
        """
        # Calculate ray direction
        ray_angle = math.radians(bird_rotation + self.fov_angle)
        ray_dx = math.cos(ray_angle)
        ray_dy = math.sin(ray_angle)

        min_distance = self.max_range

        # Check distance to each food
        for food_x, food_y in food_positions:
            # Vector from bird to food
            to_food_x = food_x - bird_x
            to_food_y = food_y - bird_y

            # Calculate distance
            distance = math.sqrt(to_food_x * to_food_x + to_food_y * to_food_y)

            if distance < min_distance:
                # Check if food is in the ray direction (simplified)
                # Project food position onto ray direction
                dot_product = to_food_x * ray_dx + to_food_y * ray_dy

                # If the dot product is positive, food is roughly in ray direction
                if dot_product > 0:
                    # Calculate cross product to check if food is close to ray line
                    cross_product = abs(to_food_x * ray_dy - to_food_y * ray_dx)

                    # If cross product is small, food is close to ray line
                    if cross_product < 20:  # Tolerance for "being on the ray"
                        min_distance = distance

        # Normalize distance: 1.0 when food is very close, 0.0 when at max range
        return max(0.0, 1.0 - (min_distance / self.max_range))

class Bird:
    """
    Represents a bird in the simulation.

    Each bird has:
    - Position and velocity
    - A set of eyes for vision
    - A brain (neural network) for decision making
    - Fitness tracking
    """

    def __init__(self, x: float, y: float, brain: Optional[NeuralNetwork] = None):
        """
        Initialize a bird.

        Args:
            x, y: Initial position
            brain: Neural network brain. If None, a random brain is created.
        """
        # Position and movement
        self.x = x
        self.y = y
        self.rotation = np.random.uniform(0, 360)  # degrees
        self.speed = (config.BIRD_SPEED_MIN + config.BIRD_SPEED_MAX) / 2

        # Vision system
        self.eyes = [Eye(fov_angle=angle, max_range=config.EYE_RANGE) 
                     for angle in config.EYE_FOVS]

        # Brain (neural network)
        if brain is None:
            topology = NetworkTopology(
                input_size=config.BRAIN_INPUT_SIZE,
                hidden_layers=config.BRAIN_HIDDEN_LAYERS,
                output_size=config.BRAIN_OUTPUT_SIZE
            )
            self.brain = NeuralNetwork(topology)
        else:
            self.brain = brain

        # Fitness and statistics
        self.fitness = 0.0
        self.food_eaten = 0
        self.age = 0
        self.alive = True

        # Movement history for visualization
        self.trail: List[Tuple[float, float]] = []
        self.max_trail_length = 50

    def see(self, food_positions: List[Tuple[float, float]]) -> np.ndarray:
        """
        Use eyes to see the environment.

        Args:
            food_positions: List of food positions in the world

        Returns:
            Vision input array for the neural network
        """
        vision = []
        for eye in self.eyes:
            distance = eye.cast_ray(self.x, self.y, self.rotation, food_positions)
            vision.append(distance)

        return np.array(vision)

    def think(self, vision: np.ndarray) -> Tuple[float, float]:
        """
        Process vision through the brain to make decisions.

        Args:
            vision: Vision input from eyes

        Returns:
            Tuple of (speed_delta, rotation_delta)
        """
        brain_output = self.brain.forward(vision)

        # Extract speed and rotation changes
        speed_delta = brain_output[0]
        rotation_delta = brain_output[1] if len(brain_output) > 1 else 0.0

        return speed_delta, rotation_delta

    def update(self, food_positions: List[Tuple[float, float]], dt: float = 1.0) -> None:
        """
        Update bird's state for one simulation step.

        Args:
            food_positions: List of food positions in the world
            dt: Time step (for consistent physics)
        """
        if not self.alive:
            return

        # See the environment
        vision = self.see(food_positions)

        # Make decisions based on vision
        speed_delta, rotation_delta = self.think(vision)

        # Update speed (with limits)
        self.speed += speed_delta * dt
        self.speed = np.clip(self.speed, config.BIRD_SPEED_MIN, config.BIRD_SPEED_MAX)

        # Update rotation
        self.rotation += rotation_delta * config.BIRD_ROTATION_SPEED * dt
        self.rotation = self.rotation % 360  # Keep rotation in [0, 360) degrees

        # Move bird based on current speed and rotation
        angle_rad = math.radians(self.rotation)
        self.x += math.cos(angle_rad) * self.speed * dt
        self.y += math.sin(angle_rad) * self.speed * dt

        # Wrap around world boundaries
        self.x = self.x % config.WORLD_WIDTH
        self.y = self.y % config.WORLD_HEIGHT

        # Update trail for visualization
        self.trail.append((self.x, self.y))
        if len(self.trail) > self.max_trail_length:
            self.trail.pop(0)

        # Update age
        self.age += dt

    def eat_food(self, food_x: float, food_y: float) -> bool:
        """
        Check if bird can eat food at given position.

        Args:
            food_x, food_y: Food position

        Returns:
            True if food was eaten, False otherwise
        """
        distance = math.sqrt((self.x - food_x) ** 2 + (self.y - food_y) ** 2)

        if distance < config.BIRD_RADIUS * 2:  # Bird can eat food
            self.food_eaten += 1
            self.fitness += 10.0  # Reward for eating food
            return True

        return False

    def calculate_final_fitness(self) -> float:
        """
        Calculate final fitness score for this bird.
        Considers food eaten, age, and movement efficiency.
        """
        base_fitness = self.food_eaten * 100  # Primary reward for eating
        age_bonus = min(self.age * 0.1, 50)   # Small bonus for surviving longer

        self.fitness = base_fitness + age_bonus
        return self.fitness

    def clone(self) -> 'Bird':
        """Create a copy of this bird with the same brain"""
        new_bird = Bird(self.x, self.y, brain=self.brain.clone())
        return new_bird

    def get_genome(self) -> np.ndarray:
        """Get the bird's brain weights as a flat genome array"""
        return self.brain.get_weights_flat()

    def set_genome(self, genome: np.ndarray) -> None:
        """Set the bird's brain weights from a flat genome array"""
        self.brain.set_weights_from_flat(genome)

    def reset_for_new_generation(self, x: Optional[float] = None, 
                                y: Optional[float] = None) -> None:
        """Reset bird state for a new generation"""
        if x is not None:
            self.x = x
        if y is not None:
            self.y = y

        self.rotation = np.random.uniform(0, 360)
        self.speed = (config.BIRD_SPEED_MIN + config.BIRD_SPEED_MAX) / 2
        self.fitness = 0.0
        self.food_eaten = 0
        self.age = 0
        self.alive = True
        self.trail.clear()

    def get_vision_rays(self) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """
        Get vision rays for visualization.

        Returns:
            List of ray lines as ((start_x, start_y), (end_x, end_y)) tuples
        """
        rays = []

        for eye in self.eyes:
            # Calculate ray end point
            angle_rad = math.radians(self.rotation + eye.fov_angle)
            end_x = self.x + math.cos(angle_rad) * eye.max_range
            end_y = self.y + math.sin(angle_rad) * eye.max_range

            rays.append(((self.x, self.y), (end_x, end_y)))

        return rays

    def __str__(self) -> str:
        """String representation of the bird"""
        return f"Bird(pos=({self.x:.1f}, {self.y:.1f}), fitness={self.fitness:.1f}, food={self.food_eaten})"

    def __repr__(self) -> str:
        return self.__str__()

# Factory function for creating random birds
def create_random_bird(world_width: int = None, world_height: int = None) -> Bird:
    """Create a bird with random position and brain"""
    if world_width is None:
        world_width = config.WORLD_WIDTH
    if world_height is None:
        world_height = config.WORLD_HEIGHT

    x = np.random.uniform(0, world_width)
    y = np.random.uniform(0, world_height)

    return Bird(x, y)

# Example usage and testing
if __name__ == "__main__":
    # Create a test bird
    bird = create_random_bird()

    # Create some test food positions
    food_positions = [(100, 100), (200, 150), (300, 200)]

    print(f"Created bird: {bird}")
    print(f"Brain: {bird.brain}")

    # Test vision
    vision = bird.see(food_positions)
    print(f"Vision: {vision}")

    # Test movement for a few steps
    for step in range(5):
        bird.update(food_positions)
        print(f"Step {step + 1}: pos=({bird.x:.1f}, {bird.y:.1f}), rot={bird.rotation:.1f}")
