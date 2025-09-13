# 🐦 Learning to Fly - Evolution Simulation in Python

A comprehensive implementation of neural network evolution using genetic algorithms, inspired by the original [Learning to Fly Rust tutorial](https://pwy.io/posts/learning-to-fly-pt1/). Watch as birds learn to navigate their world, find food, and evolve over generations using artificial intelligence and evolutionary computation.

![Learning to Fly Demo](https://via.placeholder.com/800x400?text=Birds+Learning+to+Navigate+%26+Evolve)

## 🌟 Features

### Core Simulation
- **Neural Network Brains**: Each bird has a feedforward neural network that processes visual input
- **Genetic Algorithm Evolution**: Population evolves through selection, crossover, and mutation
- **Realistic Physics**: Birds have speed, rotation, and momentum in a 2D world
- **Vision System**: Multi-ray vision system allows birds to detect food in their environment
- **Dynamic Food System**: Food spawns, gets consumed, and can respawn during simulation

### Visualization & Interaction
- **Real-time Visualization**: Beautiful pygame-based rendering with interactive controls
- **Vision Ray Display**: See what each bird sees with configurable vision rays
- **Bird Trails**: Track bird movement patterns with colorful trails
- **Statistics Panel**: Real-time fitness, population, and performance metrics
- **Interactive Controls**: Pause, fast-forward, reset, and modify simulation parameters

### Advanced Analysis
- **Comprehensive Statistics**: Track fitness evolution, convergence patterns, and performance metrics
- **Data Export**: Save simulation data for later analysis
- **Interactive Dashboards**: Plotly-based interactive visualizations
- **Multi-run Comparisons**: Compare results across different simulation runs
- **Parameter Experimentation**: Built-in tools for testing different evolutionary parameters

### Modern Python Features
- **Type Hints**: Full type annotation throughout the codebase
- **Dataclasses**: Clean, modern Python data structures
- **Configurable**: JSON-based configuration system
- **Modular Design**: Well-structured, extensible architecture
- **Performance Optimized**: Numpy-based computations for speed

## 🚀 Quick Start

### Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd learning-to-fly-python
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Run the simulation**:
```bash
python main.py
```

### Basic Usage

**Start with visualization** (recommended for first time):
```bash
python main.py
```

**Headless simulation** for performance:
```bash
python main.py --headless --generations 50
```

**Custom parameters**:
```bash
python main.py --birds 200 --food 100 --mutation-rate 0.02
```

## 🎮 Controls

| Key | Action |
|-----|--------|
| `SPACE` | Pause/Resume simulation |
| `R` | Reset simulation |
| `F` | Toggle fast mode |
| `N` | Skip to next generation |
| `V` | Toggle vision rays |
| `T` | Toggle bird trails |
| `S` | Toggle statistics panel |
| `H` | Show/hide help |
| `ESC` | Quit simulation |

### Mouse Controls
- **Left Click**: Add food at cursor position
- **Right Click**: Add bird at cursor position

## 🧠 How It Works

### Neural Network Architecture
Each bird's brain is a feedforward neural network:
- **Input Layer**: 5 vision rays (configurable angles)
- **Hidden Layers**: Configurable depth and width
- **Output Layer**: 2 outputs (speed change, rotation change)
- **Activation**: ReLU for hidden layers, linear for output

### Genetic Algorithm Process
1. **Initialize**: Random population of birds with random neural networks
2. **Simulate**: Birds navigate the world for a fixed number of steps
3. **Evaluate**: Fitness based on food consumed and survival time
4. **Select**: Choose best performers for reproduction
5. **Reproduce**: Create offspring through crossover and mutation
6. **Repeat**: New generation starts with evolved population

### Vision System
Birds see the world through multiple "eyes":
- Each eye casts a ray at a specific angle relative to the bird's heading
- Rays detect the nearest food within range
- Distance to food is normalized to [0,1] and fed to the neural network
- Default configuration: 5 eyes at angles [-90°, -45°, 0°, 45°, 90°]

## 📁 Project Structure

```
learning-to-fly-python/
├── src/
│   ├── __init__.py              # Package initialization
│   ├── config.py                # Configuration management
│   ├── neural_network.py        # Neural network implementation
│   ├── genetic_algorithm.py     # Genetic algorithm engine
│   ├── bird.py                  # Bird entity with brain and vision
│   ├── food.py                  # Food management system
│   ├── world.py                 # Main simulation environment
│   ├── visualizer.py           # Pygame-based visualization
│   └── data_analyzer.py        # Analysis and statistics tools
├── tests/
│   └── test_basic.py           # Basic functionality tests
├── examples/
│   ├── usage_examples.py       # Example usage scripts
│   └── config_advanced.json    # Advanced configuration example
├── docs/                       # Documentation (generated)
├── saves/                      # Saved simulation states
├── stats/                      # Statistics and analysis results
├── main.py                     # Main entry point
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## ⚙️ Configuration

### Default Configuration
The simulation uses sensible defaults, but everything can be customized:

```python
# World settings
WORLD_WIDTH = 1200
WORLD_HEIGHT = 800
BIRD_COUNT = 100
FOOD_COUNT = 50

# Evolution settings
MUTATION_RATE = 0.01
CROSSOVER_RATE = 0.7
ELITISM_RATIO = 0.1

# Neural network architecture
BRAIN_HIDDEN_LAYERS = (16, 8)
EYE_FOVS = (-90, -45, 0, 45, 90)
```

### Custom Configuration
Create a JSON configuration file:

```json
{
  "WORLD_WIDTH": 1600,
  "WORLD_HEIGHT": 1000,
  "BIRD_COUNT": 200,
  "FOOD_COUNT": 80,
  "MUTATION_RATE": 0.015,
  "BRAIN_HIDDEN_LAYERS": [32, 16, 8],
  "GENERATION_LENGTH": 8000
}
```

Load with: `python main.py --config my_config.json`

## 📊 Analysis & Statistics

### Real-time Statistics
- Current generation and progress
- Best, average, and worst fitness
- Population alive count
- Food consumption rates
- Performance metrics (FPS)

### Data Analysis Tools
```bash
# Analyze saved simulation data
python main.py --analyze stats/

# Export best bird brain
python main.py --export-best best_bird.npz

# Save simulation state
python main.py --save my_simulation.npz

# Load and continue simulation
python main.py --load my_simulation.npz
```

### Visualization Options
- Fitness evolution plots
- Interactive dashboards (Plotly)
- Multi-run comparisons
- Convergence analysis
- Parameter sensitivity analysis

## 🔬 Advanced Usage

### Running Experiments

```python
from src.world import World
from src.visualizer import run_simulation_with_visualization

# Create custom world
world = World(
    width=1200, 
    height=800, 
    bird_count=150, 
    food_count=75
)

# Modify genetic algorithm parameters
world.genetic_algorithm.mutation_strategy.mutation_rate = 0.02
world.genetic_algorithm.elitism_ratio = 0.15

# Run simulation
run_simulation_with_visualization(world)
```

### Headless Evolution for Research

```python
from src.world import World

def run_evolution_experiment(generations=100):
    world = World(bird_count=100, food_count=50)
    world.start_simulation()

    for gen in range(generations):
        # Run one generation
        while world.step():
            pass

        # Log progress
        if world.generation_stats:
            stats = world.generation_stats[-1]
            print(f"Gen {gen}: Best={stats.best_fitness:.2f}")

    return world.generation_stats

# Run experiment
results = run_evolution_experiment(50)
```

### Custom Neural Network Architectures

```python
from src.config import config

# Modify network architecture
config.BRAIN_HIDDEN_LAYERS = (32, 24, 16)  # Deeper network
config.EYE_FOVS = (-120, -60, -30, 0, 30, 60, 120)  # More vision rays
config.EYE_RANGE = 200.0  # Longer vision range
```

## 📈 Performance Tips

### For Fast Evolution
- Use `--headless` mode
- Reduce `GENERATION_LENGTH`
- Use fewer birds initially
- Disable vision visualization

### For Beautiful Visualization
- Enable all visual features
- Use larger window size
- Increase trail lengths
- Enable vision rays

### For Research
- Save simulation states regularly
- Use multiple random seeds
- Export data for external analysis
- Run parameter sweeps

## 🧪 Testing

Run the test suite to verify installation:

```bash
cd tests
python test_basic.py
```

Expected output:
```
RUNNING LEARNING TO FLY TESTS
==================================================
Testing Neural Network...
  ✓ Network created with 178 weights
  ✓ Forward pass: [0.1 0.5 0.8 0.3 0.9] -> [0.42 -0.15]

Testing Genetic Algorithm...
  ✓ Population evolved for 3 generations
  ✓ Final best fitness: 8.34

[... more tests ...]

TESTS COMPLETED: 5/5 passed
🎉 All tests passed! The simulation is ready to run.
```

## 🔧 Troubleshooting

### Common Issues

**"No module named pygame"**
```bash
pip install pygame
```

**"Simulation runs too slow"**
- Use `--headless` mode
- Reduce bird count: `--birds 50`
- Disable vision rays: Press `V` in simulation

**"Window doesn't appear"**
- Check if you're running in a headless environment
- Ensure pygame is properly installed
- Try `--headless` mode first

**"Out of memory errors"**
- Reduce population size
- Reduce neural network size
- Use shorter generation lengths

### Getting Help

1. Check the example files in `examples/`
2. Run tests to verify installation
3. Try headless mode first
4. Check configuration settings

## 🤝 Contributing

This project is designed to be educational and extensible. Areas for contribution:

### Easy Contributions
- Add new visualization options
- Create new food distribution patterns
- Implement additional statistics
- Add more configuration options

### Advanced Contributions
- Alternative neural network architectures
- New genetic algorithm operators
- Multi-objective optimization
- Predator-prey dynamics

### Research Extensions
- Speciation and niching
- Cooperative behaviors
- Environmental changes
- Learning algorithms

## 📚 Learning Resources

### Understanding the Concepts
- [Neural Networks Explained](https://playground.tensorflow.org/)
- [Genetic Algorithms Tutorial](https://towardsdatascience.com/introduction-to-genetic-algorithms-including-example-code-e396e98d8bf3)
- [Evolution Simulation Basics](https://boxcar2d.com/)

### Technical References
- Original Rust tutorial: [Learning to Fly](https://pwy.io/posts/learning-to-fly-pt1/)
- NEAT algorithm: [Evolving Neural Networks](http://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf)
- Genetic Programming: [A Field Guide](https://www.genetic-programming.org/)

## 📄 License

This project is open source and available under the MIT License. See the LICENSE file for details.

## 🙏 Acknowledgments

- Original inspiration from the [Learning to Fly Rust tutorial](https://pwy.io/posts/learning-to-fly-pt1/)
- Neural network concepts from various machine learning resources
- Pygame community for visualization capabilities
- The broader evolutionary computation research community

## 🔮 Future Plans

- [ ] Web-based visualization using JavaScript
- [ ] Multi-threaded simulation for performance
- [ ] Advanced neural architectures (LSTM, attention)
- [ ] Reinforcement learning integration
- [ ] 3D visualization and physics
- [ ] Distributed evolution across multiple machines

---

**Happy Evolving! 🐦✨**

*Watch your digital birds discover the secrets of flight through the power of artificial evolution.*
