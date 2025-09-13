"""
Food implementation for the Learning to Fly simulation.
Food items are scattered throughout the world for birds to consume.
"""

import numpy as np
from typing import List, Tuple
from dataclasses import dataclass
import random

from config import config

@dataclass
class Food:
    """Represents a food item in the world"""
    x: float
    y: float
    energy_value: float = 10.0  # Energy/fitness gained when eaten
    radius: float = 5.0  # Visual radius for rendering
    consumed: bool = False  # Whether this food has been eaten
    respawn_timer: float = 0.0  # Timer for respawning (if used)

    def is_near(self, x: float, y: float, distance_threshold: float) -> bool:
        """Check if a position is within eating distance of this food"""
        if self.consumed:
            return False

        distance = np.sqrt((self.x - x) ** 2 + (self.y - y) ** 2)
        return distance <= distance_threshold

    def consume(self) -> float:
        """Mark food as consumed and return energy value"""
        if not self.consumed:
            self.consumed = True
            return self.energy_value
        return 0.0

    def respawn(self, world_width: int, world_height: int) -> None:
        """Respawn the food at a random location"""
        self.x = random.uniform(0, world_width)
        self.y = random.uniform(0, world_height)
        self.consumed = False
        self.respawn_timer = 0.0

    def update(self, dt: float) -> None:
        """Update food state (mainly for respawn mechanics)"""
        if self.consumed and self.respawn_timer > 0:
            self.respawn_timer -= dt
            if self.respawn_timer <= 0:
                self.consumed = False

class FoodManager:
    """Manages all food items in the world"""

    def __init__(self, world_width: int, world_height: int, food_count: int = None):
        """
        Initialize the food manager.

        Args:
            world_width: Width of the world
            world_height: Height of the world  
            food_count: Number of food items to create
        """
        self.world_width = world_width
        self.world_height = world_height
        self.food_count = food_count or config.FOOD_COUNT

        self.foods: List[Food] = []
        self.respawn_enabled = True  # Whether consumed food should respawn
        self.respawn_delay = 100.0  # Steps before respawning

        # Initialize food items
        self._create_initial_food()

    def _create_initial_food(self) -> None:
        """Create initial food distribution"""
        self.foods.clear()

        for _ in range(self.food_count):
            x = random.uniform(0, self.world_width)
            y = random.uniform(0, self.world_height)
            food = Food(x=x, y=y)
            self.foods.append(food)

    def get_active_food_positions(self) -> List[Tuple[float, float]]:
        """Get positions of all non-consumed food items"""
        return [(food.x, food.y) for food in self.foods if not food.consumed]

    def get_all_food_positions(self) -> List[Tuple[float, float]]:
        """Get positions of all food items (including consumed ones)"""
        return [(food.x, food.y) for food in self.foods]

    def check_food_consumption(self, x: float, y: float, 
                              eating_distance: float) -> Tuple[bool, float]:
        """
        Check if any food can be consumed at the given position.

        Args:
            x, y: Position to check
            eating_distance: Maximum distance for eating food

        Returns:
            Tuple of (food_was_eaten, energy_gained)
        """
        total_energy = 0.0
        food_eaten = False

        for food in self.foods:
            if food.is_near(x, y, eating_distance):
                energy = food.consume()
                if energy > 0:
                    total_energy += energy
                    food_eaten = True

                    # Set respawn timer if respawning is enabled
                    if self.respawn_enabled:
                        food.respawn_timer = self.respawn_delay

        return food_eaten, total_energy

    def update(self, dt: float = 1.0) -> None:
        """Update all food items"""
        for food in self.foods:
            food.update(dt)

            # Handle respawning
            if (self.respawn_enabled and food.consumed and 
                food.respawn_timer <= 0):
                food.respawn(self.world_width, self.world_height)

    def reset_all_food(self) -> None:
        """Reset all food to unconsumed state (for new generation)"""
        for food in self.foods:
            food.consumed = False
            food.respawn_timer = 0.0

    def redistribute_food(self, distribution_strategy: str = "random") -> None:
        """
        Redistribute all food items.

        Args:
            distribution_strategy: Strategy for food placement
                - "random": Random uniform distribution
                - "clustered": Create food clusters
                - "sparse_center": Sparse food near center
        """
        if distribution_strategy == "random":
            self._distribute_random()
        elif distribution_strategy == "clustered":
            self._distribute_clustered()
        elif distribution_strategy == "sparse_center":
            self._distribute_sparse_center()
        else:
            self._distribute_random()  # Default fallback

    def _distribute_random(self) -> None:
        """Randomly distribute food across the world"""
        for food in self.foods:
            food.x = random.uniform(0, self.world_width)
            food.y = random.uniform(0, self.world_height)
            food.consumed = False

    def _distribute_clustered(self, num_clusters: int = 5) -> None:
        """Distribute food in clusters"""
        # Create cluster centers
        cluster_centers = []
        for _ in range(num_clusters):
            center_x = random.uniform(0, self.world_width)
            center_y = random.uniform(0, self.world_height)
            cluster_centers.append((center_x, center_y))

        # Assign food to clusters
        for food in self.foods:
            # Choose random cluster
            center_x, center_y = random.choice(cluster_centers)

            # Place food near cluster center
            cluster_radius = min(self.world_width, self.world_height) * 0.1
            angle = random.uniform(0, 2 * np.pi)
            distance = random.uniform(0, cluster_radius)

            food.x = center_x + np.cos(angle) * distance
            food.y = center_y + np.sin(angle) * distance

            # Ensure food stays within world bounds
            food.x = np.clip(food.x, 0, self.world_width)
            food.y = np.clip(food.y, 0, self.world_height)
            food.consumed = False

    def _distribute_sparse_center(self) -> None:
        """Distribute food sparsely around the center"""
        center_x = self.world_width / 2
        center_y = self.world_height / 2
        max_radius = min(self.world_width, self.world_height) * 0.3

        for food in self.foods:
            # Random angle and distance from center
            angle = random.uniform(0, 2 * np.pi)
            distance = random.uniform(max_radius * 0.5, max_radius)

            food.x = center_x + np.cos(angle) * distance
            food.y = center_y + np.sin(angle) * distance

            # Ensure food stays within world bounds
            food.x = np.clip(food.x, 0, self.world_width)
            food.y = np.clip(food.y, 0, self.world_height)
            food.consumed = False

    def get_statistics(self) -> dict:
        """Get statistics about the food"""
        total_food = len(self.foods)
        consumed_food = sum(1 for food in self.foods if food.consumed)
        active_food = total_food - consumed_food

        return {
            'total_food': total_food,
            'active_food': active_food,
            'consumed_food': consumed_food,
            'consumption_rate': consumed_food / total_food if total_food > 0 else 0.0
        }

    def add_food(self, x: float, y: float) -> Food:
        """Add a new food item at specified location"""
        food = Food(x=x, y=y)
        self.foods.append(food)
        return food

    def remove_consumed_food(self) -> int:
        """Remove all consumed food items and return count removed"""
        initial_count = len(self.foods)
        self.foods = [food for food in self.foods if not food.consumed]
        return initial_count - len(self.foods)

    def __len__(self) -> int:
        return len(self.foods)

    def __iter__(self):
        return iter(self.foods)

# Utility functions
def create_food_grid(world_width: int, world_height: int, 
                    grid_spacing: int = 100) -> List[Food]:
    """Create food items in a regular grid pattern"""
    foods = []

    x_positions = range(grid_spacing, world_width, grid_spacing)
    y_positions = range(grid_spacing, world_height, grid_spacing)

    for x in x_positions:
        for y in y_positions:
            # Add some randomness to avoid perfect grid
            noise_x = random.uniform(-grid_spacing * 0.2, grid_spacing * 0.2)
            noise_y = random.uniform(-grid_spacing * 0.2, grid_spacing * 0.2)

            food_x = np.clip(x + noise_x, 0, world_width)
            food_y = np.clip(y + noise_y, 0, world_height)

            foods.append(Food(x=food_x, y=food_y))

    return foods

def create_food_circle(world_width: int, world_height: int,
                      center_x: float, center_y: float,
                      radius: float, count: int) -> List[Food]:
    """Create food items in a circular pattern"""
    foods = []

    for i in range(count):
        angle = (2 * np.pi * i) / count
        distance = radius * (0.5 + 0.5 * random.random())  # Vary distance

        x = center_x + np.cos(angle) * distance
        y = center_y + np.sin(angle) * distance

        # Ensure food stays within bounds
        x = np.clip(x, 0, world_width)
        y = np.clip(y, 0, world_height)

        foods.append(Food(x=x, y=y))

    return foods

# Example usage and testing
if __name__ == "__main__":
    # Create food manager
    food_manager = FoodManager(world_width=800, world_height=600, food_count=20)

    print(f"Created food manager with {len(food_manager)} food items")
    print(f"Active food positions: {len(food_manager.get_active_food_positions())}")

    # Test food consumption
    food_eaten, energy = food_manager.check_food_consumption(
        food_manager.foods[0].x, food_manager.foods[0].y, eating_distance=10.0
    )

    print(f"Food eaten: {food_eaten}, Energy gained: {energy}")
    print(f"Food statistics: {food_manager.get_statistics()}")

    # Test redistribution
    food_manager.redistribute_food("clustered")
    print("Food redistributed in clusters")
