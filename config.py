"""
Configuration settings for the Learning to Fly simulation.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np

@dataclass
class Config:
    """Main configuration class for the simulation"""

    # World settings
    WORLD_WIDTH: int = 1200
    WORLD_HEIGHT: int = 800
    FOOD_COUNT: int = 50

    # Bird settings
    BIRD_COUNT: int = 100
    BIRD_RADIUS: int = 8
    BIRD_SPEED_MIN: float = 1.0
    BIRD_SPEED_MAX: float = 3.0
    BIRD_ROTATION_SPEED: float = 5.0  # degrees per frame

    # Vision settings
    EYE_FOVS: Tuple[float, ...] = (-90, -45, 0, 45, 90)  # Field of view angles in degrees
    EYE_RANGE: float = 150.0  # Maximum vision distance

    # Neural Network settings
    BRAIN_INPUT_SIZE: int = len(EYE_FOVS)  # Number of eyes
    BRAIN_HIDDEN_LAYERS: Tuple[int, ...] = (16, 8)  # Hidden layer sizes
    BRAIN_OUTPUT_SIZE: int = 2  # [speed_delta, rotation_delta]

    # Genetic Algorithm settings
    GENERATION_LENGTH: float = 5000  # Simulation steps per generation
    MUTATION_RATE: float = 0.01
    CROSSOVER_RATE: float = 0.7
    ELITISM_RATIO: float = 0.1  # Top % of population to keep unchanged
    TOURNAMENT_SIZE: int = 5

    # Visualization settings
    FPS: int = 60
    BACKGROUND_COLOR: Tuple[int, int, int] = (20, 20, 30)
    BIRD_COLOR: Tuple[int, int, int] = (100, 149, 237)  # Cornflower blue
    FOOD_COLOR: Tuple[int, int, int] = (255, 215, 0)    # Gold
    VISION_COLOR: Tuple[int, int, int] = (255, 255, 255, 50)  # Semi-transparent white
    TEXT_COLOR: Tuple[int, int, int] = (255, 255, 255)

    # Performance settings
    ENABLE_VISION_VISUALIZATION: bool = True
    ENABLE_STATS_DISPLAY: bool = True

    # File paths
    SAVE_DIR: str = "saves"
    STATS_DIR: str = "stats"

    @classmethod
    def from_json(cls, json_path: str) -> 'Config':
        """Load configuration from JSON file"""
        import json
        with open(json_path, 'r') as f:
            data = json.load(f)
        return cls(**data)

    def to_json(self, json_path: str) -> None:
        """Save configuration to JSON file"""
        import json
        import dataclasses
        with open(json_path, 'w') as f:
            json.dump(dataclasses.asdict(self), f, indent=2)

# Default configuration instance
config = Config()
