"""
Data analysis and visualization tools for the Learning to Fly simulation.
Provides comprehensive analysis of evolution progress and statistics.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Optional, Tuple
import os
import json
from pathlib import Path
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

class SimulationAnalyzer:
    """
    Comprehensive analyzer for Learning to Fly simulation data.
    Provides statistical analysis, visualization, and insights.
    """

    def __init__(self, data_directory: str = "stats"):
        """
        Initialize the analyzer.

        Args:
            data_directory: Directory containing simulation data files
        """
        self.data_directory = Path(data_directory)
        self.simulation_files = []
        self.combined_data = []

        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # Load all simulation data
        self._load_simulation_data()

    def _load_simulation_data(self) -> None:
        """Load all simulation data files from directory"""
        if not self.data_directory.exists():
            print(f"Data directory {self.data_directory} does not exist")
            return

        # Find all .npz files
        simulation_files = list(self.data_directory.glob("*.npz"))

        for file_path in simulation_files:
            try:
                data = np.load(file_path, allow_pickle=True)

                # Extract generation stats
                if 'generation_stats' in data:
                    generation_stats = data['generation_stats']

                    for gen_data in generation_stats:
                        gen_dict = dict(gen_data) if hasattr(gen_data, 'keys') else gen_data
                        gen_dict['simulation_file'] = file_path.name
                        self.combined_data.append(gen_dict)

                self.simulation_files.append(file_path)

            except Exception as e:
                print(f"Error loading {file_path}: {e}")

        print(f"Loaded {len(self.simulation_files)} simulation files")
        print(f"Total generation records: {len(self.combined_data)}")

    def get_dataframe(self) -> pd.DataFrame:
        """Convert combined data to pandas DataFrame for analysis"""
        if not self.combined_data:
            return pd.DataFrame()

        df = pd.DataFrame(self.combined_data)

        # Ensure numeric columns
        numeric_columns = ['generation', 'best_fitness', 'average_fitness', 
                          'worst_fitness', 'total_food_eaten', 'birds_that_ate']

        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        return df

    def plot_fitness_evolution(self, save_path: Optional[str] = None) -> None:
        """Plot fitness evolution over generations"""
        df = self.get_dataframe()

        if df.empty:
            print("No data to plot")
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Fitness Evolution Analysis', fontsize=16, fontweight='bold')

        # Plot 1: Best fitness over generations
        axes[0, 0].plot(df['generation'], df['best_fitness'], 'g-', linewidth=2, label='Best Fitness')
        axes[0, 0].plot(df['generation'], df['average_fitness'], 'b-', linewidth=2, label='Average Fitness')
        axes[0, 0].fill_between(df['generation'], df['worst_fitness'], df['best_fitness'], alpha=0.3)
        axes[0, 0].set_title('Fitness Over Generations')
        axes[0, 0].set_xlabel('Generation')
        axes[0, 0].set_ylabel('Fitness')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: Fitness distribution
        axes[0, 1].hist(df['best_fitness'], bins=30, alpha=0.7, color='green', label='Best')
        axes[0, 1].hist(df['average_fitness'], bins=30, alpha=0.7, color='blue', label='Average')
        axes[0, 1].set_title('Fitness Distribution')
        axes[0, 1].set_xlabel('Fitness')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Food consumption over generations
        axes[1, 0].plot(df['generation'], df['total_food_eaten'], 'r-', linewidth=2, label='Total Food Eaten')
        axes[1, 0].plot(df['generation'], df['birds_that_ate'], 'm-', linewidth=2, label='Birds That Ate')
        axes[1, 0].set_title('Food Consumption Over Generations')
        axes[1, 0].set_xlabel('Generation')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Plot 4: Fitness improvement rate
        if len(df) > 1:
            fitness_diff = df['best_fitness'].diff()
            axes[1, 1].plot(df['generation'][1:], fitness_diff[1:], 'orange', linewidth=2)
            axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            axes[1, 1].set_title('Fitness Improvement Rate')
            axes[1, 1].set_xlabel('Generation')
            axes[1, 1].set_ylabel('Fitness Change')
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Fitness evolution plot saved to {save_path}")

        plt.show()

    def plot_interactive_dashboard(self, save_path: Optional[str] = None) -> None:
        """Create interactive dashboard using Plotly"""
        df = self.get_dataframe()

        if df.empty:
            print("No data to plot")
            return

        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Fitness Evolution', 'Food Consumption', 
                           'Fitness Distribution', 'Performance Metrics'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )

        # Fitness evolution
        fig.add_trace(
            go.Scatter(x=df['generation'], y=df['best_fitness'],
                      mode='lines', name='Best Fitness', line=dict(color='green')),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=df['generation'], y=df['average_fitness'],
                      mode='lines', name='Average Fitness', line=dict(color='blue')),
            row=1, col=1
        )

        # Food consumption
        fig.add_trace(
            go.Scatter(x=df['generation'], y=df['total_food_eaten'],
                      mode='lines', name='Food Eaten', line=dict(color='red')),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=df['generation'], y=df['birds_that_ate'],
                      mode='lines', name='Birds That Ate', line=dict(color='purple')),
            row=1, col=2
        )

        # Fitness distribution
        fig.add_trace(
            go.Histogram(x=df['best_fitness'], name='Best Fitness Dist', 
                        marker=dict(color='green', opacity=0.7)),
            row=2, col=1
        )

        # Performance correlation
        if 'simulation_time' in df.columns:
            fig.add_trace(
                go.Scatter(x=df['simulation_time'], y=df['best_fitness'],
                          mode='markers', name='Time vs Fitness',
                          marker=dict(color='orange')),
                row=2, col=2
            )

        # Update layout
        fig.update_layout(
            title_text="Learning to Fly - Evolution Dashboard",
            showlegend=True,
            height=800
        )

        if save_path:
            fig.write_html(save_path)
            print(f"Interactive dashboard saved to {save_path}")

        fig.show()

    def analyze_convergence(self) -> Dict[str, Any]:
        """Analyze convergence patterns in the evolution"""
        df = self.get_dataframe()

        if df.empty or len(df) < 10:
            return {"error": "Insufficient data for convergence analysis"}

        # Calculate moving averages
        window_size = min(10, len(df) // 3)
        df['ma_best'] = df['best_fitness'].rolling(window=window_size).mean()
        df['ma_avg'] = df['average_fitness'].rolling(window=window_size).mean()

        # Find convergence point (where improvement rate becomes very small)
        fitness_diff = df['ma_best'].diff()
        convergence_threshold = fitness_diff.std() * 0.1  # 10% of standard deviation

        convergence_gen = None
        for i in range(window_size, len(fitness_diff)):
            if all(abs(fitness_diff[i-j]) < convergence_threshold for j in range(5)):
                convergence_gen = df.iloc[i]['generation']
                break

        # Calculate improvement statistics
        total_improvement = df['best_fitness'].iloc[-1] - df['best_fitness'].iloc[0]
        max_improvement_rate = fitness_diff.max()
        avg_improvement_rate = fitness_diff.mean()

        # Analyze plateau periods
        plateaus = []
        plateau_threshold = convergence_threshold
        in_plateau = False
        plateau_start = None

        for i, diff in enumerate(fitness_diff):
            if pd.notna(diff) and abs(diff) < plateau_threshold:
                if not in_plateau:
                    in_plateau = True
                    plateau_start = i
            else:
                if in_plateau:
                    plateau_length = i - plateau_start
                    if plateau_length >= 5:  # At least 5 generations
                        plateaus.append({
                            'start_gen': df.iloc[plateau_start]['generation'],
                            'end_gen': df.iloc[i]['generation'],
                            'length': plateau_length
                        })
                    in_plateau = False

        return {
            'convergence_generation': convergence_gen,
            'total_improvement': total_improvement,
            'max_improvement_rate': max_improvement_rate,
            'average_improvement_rate': avg_improvement_rate,
            'num_plateaus': len(plateaus),
            'plateaus': plateaus,
            'final_best_fitness': df['best_fitness'].iloc[-1],
            'generations_analyzed': len(df)
        }

    def generate_statistical_report(self) -> Dict[str, Any]:
        """Generate comprehensive statistical report"""
        df = self.get_dataframe()

        if df.empty:
            return {"error": "No data available for analysis"}

        report = {}

        # Basic statistics
        report['basic_stats'] = {
            'total_generations': len(df),
            'total_simulations': df['simulation_file'].nunique(),
            'best_fitness_ever': df['best_fitness'].max(),
            'worst_fitness_ever': df['best_fitness'].min(),
            'average_best_fitness': df['best_fitness'].mean(),
            'fitness_std': df['best_fitness'].std()
        }

        # Food consumption analysis
        report['food_analysis'] = {
            'max_food_eaten': df['total_food_eaten'].max(),
            'avg_food_eaten': df['total_food_eaten'].mean(),
            'food_eating_efficiency': (df['birds_that_ate'] / df['population_size']).mean() if 'population_size' in df.columns else None
        }

        # Evolution trends
        if len(df) > 1:
            # Linear regression on fitness evolution
            generations = df['generation'].values
            best_fitness = df['best_fitness'].values

            slope, intercept, r_value, p_value, std_err = stats.linregress(generations, best_fitness)

            report['evolution_trends'] = {
                'fitness_slope': slope,
                'fitness_r_squared': r_value**2,
                'fitness_p_value': p_value,
                'trend_significant': p_value < 0.05
            }

        # Convergence analysis
        convergence = self.analyze_convergence()
        report['convergence'] = convergence

        return report

    def export_analysis_results(self, output_dir: str = "analysis_results") -> None:
        """Export all analysis results to files"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # Export raw data as CSV
        df = self.get_dataframe()
        if not df.empty:
            df.to_csv(output_path / "simulation_data.csv", index=False)

        # Generate and save statistical report
        report = self.generate_statistical_report()
        with open(output_path / "statistical_report.json", 'w') as f:
            json.dump(report, f, indent=2, default=str)

        # Generate plots
        self.plot_fitness_evolution(output_path / "fitness_evolution.png")
        self.plot_interactive_dashboard(output_path / "interactive_dashboard.html")

        print(f"Analysis results exported to {output_path}")

    def compare_multiple_runs(self, group_by: str = 'simulation_file') -> None:
        """Compare results from multiple simulation runs"""
        df = self.get_dataframe()

        if df.empty:
            print("No data to compare")
            return

        # Group by simulation file
        grouped = df.groupby(group_by)

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Multi-Run Comparison', fontsize=16, fontweight='bold')

        # Plot fitness evolution for each run
        for name, group in grouped:
            axes[0, 0].plot(group['generation'], group['best_fitness'], 
                           label=f'Run {name}', alpha=0.7)

        axes[0, 0].set_title('Best Fitness Evolution by Run')
        axes[0, 0].set_xlabel('Generation')
        axes[0, 0].set_ylabel('Best Fitness')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Final fitness comparison
        final_fitness = []
        run_names = []

        for name, group in grouped:
            final_fitness.append(group['best_fitness'].iloc[-1])
            run_names.append(str(name)[:10])  # Truncate long names

        axes[0, 1].bar(range(len(final_fitness)), final_fitness, 
                       color=plt.cm.Set3(np.linspace(0, 1, len(final_fitness))))
        axes[0, 1].set_title('Final Best Fitness by Run')
        axes[0, 1].set_xlabel('Simulation Run')
        axes[0, 1].set_ylabel('Final Best Fitness')
        axes[0, 1].set_xticks(range(len(run_names)))
        axes[0, 1].set_xticklabels(run_names, rotation=45)

        # Average performance comparison
        avg_performance = [group['average_fitness'].mean() for name, group in grouped]

        axes[1, 0].bar(range(len(avg_performance)), avg_performance,
                       color=plt.cm.Set2(np.linspace(0, 1, len(avg_performance))))
        axes[1, 0].set_title('Average Performance by Run')
        axes[1, 0].set_xlabel('Simulation Run')
        axes[1, 0].set_ylabel('Mean Average Fitness')
        axes[1, 0].set_xticks(range(len(run_names)))
        axes[1, 0].set_xticklabels(run_names, rotation=45)

        # Food consumption comparison
        total_food = [group['total_food_eaten'].sum() for name, group in grouped]

        axes[1, 1].bar(range(len(total_food)), total_food,
                       color=plt.cm.Pastel1(np.linspace(0, 1, len(total_food))))
        axes[1, 1].set_title('Total Food Consumption by Run')
        axes[1, 1].set_xlabel('Simulation Run')
        axes[1, 1].set_ylabel('Total Food Eaten')
        axes[1, 1].set_xticks(range(len(run_names)))
        axes[1, 1].set_xticklabels(run_names, rotation=45)

        plt.tight_layout()
        plt.show()

    def generate_full_report(self) -> None:
        """Generate complete analysis report"""
        print("\n" + "="*60)
        print("LEARNING TO FLY - SIMULATION ANALYSIS REPORT")
        print("="*60)

        # Load and display basic info
        df = self.get_dataframe()

        if df.empty:
            print("No simulation data found for analysis")
            return

        print(f"\nData Summary:")
        print(f"  Simulation files analyzed: {df['simulation_file'].nunique()}")
        print(f"  Total generations: {len(df)}")
        print(f"  Generation range: {df['generation'].min()} - {df['generation'].max()}")

        # Statistical analysis
        report = self.generate_statistical_report()

        print(f"\nPerformance Summary:")
        if 'basic_stats' in report:
            stats = report['basic_stats']
            print(f"  Best fitness achieved: {stats['best_fitness_ever']:.2f}")
            print(f"  Average best fitness: {stats['average_best_fitness']:.2f}")
            print(f"  Fitness standard deviation: {stats['fitness_std']:.2f}")

        # Evolution analysis
        if 'evolution_trends' in report:
            trends = report['evolution_trends']
            print(f"\nEvolution Trends:")
            print(f"  Fitness improvement rate: {trends['fitness_slope']:.4f} per generation")
            print(f"  Trend correlation (R²): {trends['fitness_r_squared']:.3f}")
            print(f"  Trend statistically significant: {'Yes' if trends['trend_significant'] else 'No'}")

        # Convergence analysis
        if 'convergence' in report:
            conv = report['convergence']
            print(f"\nConvergence Analysis:")
            if conv.get('convergence_generation'):
                print(f"  Convergence detected at generation: {conv['convergence_generation']}")
            print(f"  Total fitness improvement: {conv.get('total_improvement', 0):.2f}")
            print(f"  Number of plateau periods: {conv.get('num_plateaus', 0)}")

        # Generate visualizations
        print(f"\nGenerating visualizations...")
        self.plot_fitness_evolution()

        if len(df['simulation_file'].unique()) > 1:
            print("Generating multi-run comparison...")
            self.compare_multiple_runs()

        # Export results
        print(f"\nExporting analysis results...")
        self.export_analysis_results()

        print(f"\nAnalysis complete!")

# Utility functions
def analyze_saved_simulation(filepath: str) -> Dict[str, Any]:
    """Analyze a single saved simulation file"""
    try:
        data = np.load(filepath, allow_pickle=True)

        if 'generation_stats' not in data:
            return {"error": "No generation statistics found in file"}

        generation_stats = data['generation_stats']

        # Convert to DataFrame for analysis
        df = pd.DataFrame([dict(stat) if hasattr(stat, 'keys') else stat 
                          for stat in generation_stats])

        # Basic analysis
        analysis = {
            'filename': os.path.basename(filepath),
            'total_generations': len(df),
            'best_fitness_achieved': df['best_fitness'].max(),
            'final_best_fitness': df['best_fitness'].iloc[-1],
            'average_fitness_final': df['average_fitness'].iloc[-1],
            'total_improvement': df['best_fitness'].iloc[-1] - df['best_fitness'].iloc[0],
            'peak_food_consumption': df['total_food_eaten'].max()
        }

        return analysis

    except Exception as e:
        return {"error": f"Error analyzing file: {e}"}

# Example usage
if __name__ == "__main__":
    # Create analyzer
    analyzer = SimulationAnalyzer("stats")

    # Generate full analysis report
    analyzer.generate_full_report()
