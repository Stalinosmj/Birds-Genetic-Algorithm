"""
Neural Network implementation for the Learning to Fly simulation.
Implements a feedforward neural network with ReLU activation.
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
import copy

@dataclass
class NetworkTopology:
    """Defines the structure of a neural network"""
    input_size: int
    hidden_layers: Tuple[int, ...]
    output_size: int

    @property
    def all_layers(self) -> Tuple[int, ...]:
        """Returns all layer sizes including input and output"""
        return (self.input_size,) + self.hidden_layers + (self.output_size,)

class NeuralNetwork:
    """
    Feedforward Neural Network with ReLU activation function.

    This implementation follows the design from the original Rust tutorial,
    using ReLU activation for hidden layers and linear activation for output.
    """

    def __init__(self, topology: NetworkTopology, weights: Optional[List[np.ndarray]] = None):
        """
        Initialize the neural network.

        Args:
            topology: Network structure definition
            weights: Optional pre-trained weights. If None, random weights are generated.
        """
        self.topology = topology

        if weights is not None:
            self.weights = weights
        else:
            self.weights = self._initialize_random_weights()

    def _initialize_random_weights(self) -> List[np.ndarray]:
        """Initialize random weights using Xavier/Glorot initialization"""
        weights = []
        layers = self.topology.all_layers

        for i in range(len(layers) - 1):
            # Xavier initialization: weights ~ N(0, 2/(fan_in + fan_out))
            fan_in, fan_out = layers[i], layers[i + 1]
            std = np.sqrt(2.0 / (fan_in + fan_out))

            # Shape: (output_neurons, input_neurons + 1) 
            # +1 for bias term
            weight_matrix = np.random.normal(0, std, (fan_out, fan_in + 1))
            weights.append(weight_matrix)

        return weights

    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        """ReLU activation function: f(x) = max(0, x)"""
        return np.maximum(0, x)

    @staticmethod
    def linear(x: np.ndarray) -> np.ndarray:
        """Linear activation function: f(x) = x"""
        return x

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        Forward pass through the network.

        Args:
            inputs: Input values as numpy array

        Returns:
            Output values as numpy array
        """
        if len(inputs) != self.topology.input_size:
            raise ValueError(f"Expected {self.topology.input_size} inputs, got {len(inputs)}")

        # Current layer activations
        current_layer = inputs.copy()

        # Forward pass through all layers
        for i, weight_matrix in enumerate(self.weights):
            # Add bias term (constant 1.0) to inputs
            current_layer_with_bias = np.append(current_layer, 1.0)

            # Compute weighted sum: W * x + b
            weighted_sum = np.dot(weight_matrix, current_layer_with_bias)

            # Apply activation function
            if i < len(self.weights) - 1:  # Hidden layers
                current_layer = self.relu(weighted_sum)
            else:  # Output layer
                current_layer = self.linear(weighted_sum)

        return current_layer

    def get_weights_flat(self) -> np.ndarray:
        """Get all weights as a flat numpy array (for genetic algorithm)"""
        flat_weights = []
        for weight_matrix in self.weights:
            flat_weights.extend(weight_matrix.flatten())
        return np.array(flat_weights)

    def set_weights_from_flat(self, flat_weights: np.ndarray) -> None:
        """Set weights from a flat numpy array (for genetic algorithm)"""
        weight_idx = 0
        layers = self.topology.all_layers

        for i in range(len(layers) - 1):
            fan_in, fan_out = layers[i], layers[i + 1]
            weight_count = fan_out * (fan_in + 1)  # +1 for bias

            weight_slice = flat_weights[weight_idx:weight_idx + weight_count]
            self.weights[i] = weight_slice.reshape((fan_out, fan_in + 1))
            weight_idx += weight_count

    @property
    def weight_count(self) -> int:
        """Total number of weights in the network"""
        return sum(w.size for w in self.weights)

    def clone(self) -> 'NeuralNetwork':
        """Create a deep copy of this network"""
        return NeuralNetwork(
            topology=self.topology,
            weights=[w.copy() for w in self.weights]
        )

    def save(self, filepath: str) -> None:
        """Save network weights to file"""
        np.savez(filepath, topology=self.topology, weights=self.weights)

    @classmethod
    def load(cls, filepath: str) -> 'NeuralNetwork':
        """Load network from file"""
        data = np.load(filepath, allow_pickle=True)
        topology = data['topology'].item()
        weights = data['weights']
        return cls(topology=topology, weights=weights)

    def __str__(self) -> str:
        """String representation of the network"""
        layers_str = " -> ".join(map(str, self.topology.all_layers))
        return f"NeuralNetwork({layers_str}, weights={self.weight_count})"

# Example usage and testing
if __name__ == "__main__":
    # Create a simple network for testing
    topology = NetworkTopology(input_size=3, hidden_layers=(4, 2), output_size=1)
    network = NeuralNetwork(topology)

    # Test forward pass
    test_input = np.array([0.5, 0.8, 0.2])
    output = network.forward(test_input)

    print(f"Network: {network}")
    print(f"Test input: {test_input}")
    print(f"Output: {output}")
    print(f"Total weights: {network.weight_count}")
