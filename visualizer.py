"""
Visualization and rendering for the Learning to Fly simulation.
Uses pygame for interactive and beautiful graphics.
"""

import pygame
import numpy as np
import math
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import time

from world import World
from bird import Bird
from food import Food
from config import config

@dataclass
class RenderSettings:
    """Settings for visualization and rendering"""
    show_vision_rays: bool = True
    show_bird_trails: bool = True
    show_statistics: bool = True
    show_generation_info: bool = True
    show_best_bird_highlight: bool = True
    trail_length: int = 30
    vision_ray_alpha: int = 50
    font_size: int = 16
    stats_panel_width: int = 300

class SimulationRenderer:
    """
    Main renderer for the Learning to Fly simulation.
    Provides interactive visualization with pygame.
    """

    def __init__(self, world: World, window_title: str = "Learning to Fly - Evolution Simulation"):
        """
        Initialize the renderer.

        Args:
            world: The world to visualize
            window_title: Title for the pygame window
        """
        self.world = world
        self.window_title = window_title

        # Pygame initialization
        pygame.init()

        # Display setup
        self.render_settings = RenderSettings()
        self.screen_width = self.world.width + self.render_settings.stats_panel_width
        self.screen_height = self.world.height

        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        pygame.display.set_caption(self.window_title)

        # Fonts
        self.font = pygame.font.Font(None, self.render_settings.font_size)
        self.small_font = pygame.font.Font(None, 14)
        self.large_font = pygame.font.Font(None, 24)

        # Colors
        self.colors = {
            'background': config.BACKGROUND_COLOR,
            'bird': config.BIRD_COLOR,
            'bird_best': (255, 100, 100),  # Red for best bird
            'food': config.FOOD_COLOR,
            'food_consumed': (100, 100, 100),  # Gray for consumed food
            'vision_ray': config.VISION_COLOR,
            'text': config.TEXT_COLOR,
            'panel_bg': (40, 40, 50),
            'trail': (150, 150, 255),
            'grid': (60, 60, 80)
        }

        # Simulation control
        self.clock = pygame.time.Clock()
        self.running = True
        self.paused = False
        self.fast_mode = False
        self.show_help = False

        # Statistics tracking
        self.frame_count = 0
        self.fps_counter = 0
        self.last_fps_update = time.time()

        # Camera (for future panning/zooming)
        self.camera_x = 0
        self.camera_y = 0
        self.zoom = 1.0

        print("Renderer initialized")
        print(f"Window size: {self.screen_width}x{self.screen_height}")

    def handle_events(self) -> None:
        """Handle pygame events and user input"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.KEYDOWN:
                self._handle_keypress(event.key)

            elif event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouseclick(event.pos, event.button)

    def _handle_keypress(self, key: int) -> None:
        """Handle keyboard input"""
        if key == pygame.K_SPACE:
            # Toggle pause
            if self.world.simulation_running:
                self.world.pause_simulation()
                self.paused = True
            else:
                self.world.start_simulation()
                self.paused = False

        elif key == pygame.K_r:
            # Reset simulation
            self.world.reset_simulation()
            self.paused = False

        elif key == pygame.K_f:
            # Toggle fast mode
            self.fast_mode = not self.fast_mode

        elif key == pygame.K_n:
            # Skip to next generation
            if self.world.simulation_running:
                self.world.skip_to_end_of_generation()

        elif key == pygame.K_v:
            # Toggle vision rays
            self.render_settings.show_vision_rays = not self.render_settings.show_vision_rays

        elif key == pygame.K_t:
            # Toggle trails
            self.render_settings.show_bird_trails = not self.render_settings.show_bird_trails

        elif key == pygame.K_s:
            # Toggle statistics
            self.render_settings.show_statistics = not self.render_settings.show_statistics

        elif key == pygame.K_h:
            # Toggle help
            self.show_help = not self.show_help

        elif key == pygame.K_ESCAPE:
            # Quit
            self.running = False

    def _handle_mouseclick(self, pos: Tuple[int, int], button: int) -> None:
        """Handle mouse clicks"""
        x, y = pos

        # Check if click is in world area (not stats panel)
        if x < self.world.width and y < self.world.height:
            if button == 1:  # Left click - add food
                self.world.food_manager.add_food(x, y)
            elif button == 3:  # Right click - add bird
                new_bird = Bird(x, y)
                self.world.birds.append(new_bird)

    def render_frame(self) -> None:
        """Render one complete frame"""
        # Clear screen
        self.screen.fill(self.colors['background'])

        # Draw world elements
        self._draw_grid()
        self._draw_food()

        if self.render_settings.show_bird_trails:
            self._draw_bird_trails()

        self._draw_birds()

        if self.render_settings.show_vision_rays:
            self._draw_vision_rays()

        # Draw UI elements
        if self.render_settings.show_statistics:
            self._draw_statistics_panel()

        if self.render_settings.show_generation_info:
            self._draw_generation_info()

        if self.show_help:
            self._draw_help_panel()

        # Update display
        pygame.display.flip()

        # Update frame counter
        self.frame_count += 1
        self._update_fps()

    def _draw_grid(self) -> None:
        """Draw background grid"""
        grid_spacing = 50

        # Vertical lines
        for x in range(0, self.world.width, grid_spacing):
            pygame.draw.line(self.screen, self.colors['grid'], 
                           (x, 0), (x, self.world.height))

        # Horizontal lines
        for y in range(0, self.world.height, grid_spacing):
            pygame.draw.line(self.screen, self.colors['grid'], 
                           (0, y), (self.world.width, y))

    def _draw_food(self) -> None:
        """Draw all food items"""
        for food in self.world.food_manager.foods:
            if food.consumed:
                color = self.colors['food_consumed']
                radius = int(food.radius * 0.5)  # Smaller when consumed
            else:
                color = self.colors['food']
                radius = int(food.radius)

            # Draw food as a circle
            pygame.draw.circle(self.screen, color, 
                             (int(food.x), int(food.y)), radius)

            # Draw small highlight for active food
            if not food.consumed:
                highlight_color = (255, 255, 255)
                pygame.draw.circle(self.screen, highlight_color,
                                 (int(food.x - radius * 0.3), int(food.y - radius * 0.3)),
                                 max(1, radius // 3))

    def _draw_birds(self) -> None:
        """Draw all birds"""
        if not self.world.birds:
            return

        # Find best bird for highlighting
        best_bird = max(self.world.birds, key=lambda b: b.fitness)

        for bird in self.world.birds:
            if not bird.alive:
                continue

            # Choose color
            if bird == best_bird and self.render_settings.show_best_bird_highlight:
                color = self.colors['bird_best']
            else:
                color = self.colors['bird']

            # Draw bird body
            pygame.draw.circle(self.screen, color,
                             (int(bird.x), int(bird.y)), config.BIRD_RADIUS)

            # Draw bird direction indicator
            angle_rad = math.radians(bird.rotation)
            end_x = bird.x + math.cos(angle_rad) * config.BIRD_RADIUS * 1.5
            end_y = bird.y + math.sin(angle_rad) * config.BIRD_RADIUS * 1.5

            pygame.draw.line(self.screen, (255, 255, 255),
                           (int(bird.x), int(bird.y)),
                           (int(end_x), int(end_y)), 2)

            # Draw fitness indicator (small text above bird)
            if bird.fitness > 0:
                fitness_text = self.small_font.render(f"{bird.fitness:.0f}", True, self.colors['text'])
                self.screen.blit(fitness_text, (int(bird.x - 10), int(bird.y - config.BIRD_RADIUS - 15)))

    def _draw_bird_trails(self) -> None:
        """Draw trails behind moving birds"""
        for bird in self.world.birds:
            if not bird.alive or len(bird.trail) < 2:
                continue

            # Draw trail as connected lines with fading alpha
            for i in range(1, len(bird.trail)):
                alpha = int(255 * (i / len(bird.trail)) * 0.5)
                color = (*self.colors['trail'][:3], alpha)

                # Create surface for alpha blending
                trail_surface = pygame.Surface((self.world.width, self.world.height), pygame.SRCALPHA)

                start_pos = (int(bird.trail[i-1][0]), int(bird.trail[i-1][1]))
                end_pos = (int(bird.trail[i][0]), int(bird.trail[i][1]))

                pygame.draw.line(trail_surface, color, start_pos, end_pos, 2)
                self.screen.blit(trail_surface, (0, 0))

    def _draw_vision_rays(self) -> None:
        """Draw vision rays for all birds"""
        # Create surface for alpha blending
        vision_surface = pygame.Surface((self.world.width, self.world.height), pygame.SRCALPHA)

        for bird in self.world.birds:
            if not bird.alive:
                continue

            # Get vision rays
            rays = bird.get_vision_rays()

            for ray_start, ray_end in rays:
                color = (*self.colors['vision_ray'][:3], self.render_settings.vision_ray_alpha)
                pygame.draw.line(vision_surface, color,
                               (int(ray_start[0]), int(ray_start[1])),
                               (int(ray_end[0]), int(ray_end[1])), 1)

        self.screen.blit(vision_surface, (0, 0))

    def _draw_statistics_panel(self) -> None:
        """Draw statistics panel on the right side"""
        panel_x = self.world.width
        panel_rect = pygame.Rect(panel_x, 0, self.render_settings.stats_panel_width, self.world.height)
        pygame.draw.rect(self.screen, self.colors['panel_bg'], panel_rect)

        # Get current statistics
        stats = self.world.get_current_stats()

        y_offset = 10
        line_height = 20

        # Helper function to draw text
        def draw_stat(text: str, y: int) -> int:
            surface = self.font.render(text, True, self.colors['text'])
            self.screen.blit(surface, (panel_x + 10, y))
            return y + line_height

        # Current generation info
        y_offset = draw_stat(f"Generation: {stats.get('generation', 0)}", y_offset)
        y_offset = draw_stat(f"Step: {stats.get('step', 0)}/{int(config.GENERATION_LENGTH)}", y_offset)

        progress = stats.get('progress', 0)
        y_offset = draw_stat(f"Progress: {progress*100:.1f}%", y_offset)

        # Progress bar
        bar_width = self.render_settings.stats_panel_width - 20
        bar_height = 10
        bar_x = panel_x + 10
        bar_y = y_offset

        # Background
        pygame.draw.rect(self.screen, (100, 100, 100), 
                        (bar_x, bar_y, bar_width, bar_height))
        # Progress
        if progress > 0:
            pygame.draw.rect(self.screen, (0, 255, 0),
                           (bar_x, bar_y, int(bar_width * progress), bar_height))

        y_offset += 30

        # Population info
        y_offset = draw_stat("Population:", y_offset)
        y_offset = draw_stat(f"  Alive: {stats.get('alive_birds', 0)}", y_offset)
        y_offset = draw_stat(f"  Total: {stats.get('total_birds', 0)}", y_offset)
        y_offset += 10

        # Fitness info
        y_offset = draw_stat("Fitness:", y_offset)
        y_offset = draw_stat(f"  Best: {stats.get('best_fitness', 0):.2f}", y_offset)
        y_offset = draw_stat(f"  Average: {stats.get('average_fitness', 0):.2f}", y_offset)
        y_offset += 10

        # Food info
        y_offset = draw_stat("Food:", y_offset)
        y_offset = draw_stat(f"  Eaten: {stats.get('total_food_eaten', 0)}", y_offset)
        y_offset = draw_stat(f"  Remaining: {stats.get('active_food', 0)}", y_offset)
        y_offset += 10

        # Performance info
        y_offset = draw_stat("Performance:", y_offset)
        y_offset = draw_stat(f"  FPS: {self.fps_counter}", y_offset)

        if self.fast_mode:
            y_offset = draw_stat("  FAST MODE", y_offset)

        y_offset += 20

        # Controls help (compact)
        y_offset = draw_stat("Controls:", y_offset)
        controls = [
            "SPACE: Pause/Resume",
            "R: Reset",
            "F: Fast mode",
            "N: Next generation",
            "V: Toggle vision",
            "T: Toggle trails",
            "H: Help"
        ]

        for control in controls:
            if y_offset < self.world.height - 20:
                surface = self.small_font.render(control, True, self.colors['text'])
                self.screen.blit(surface, (panel_x + 10, y_offset))
                y_offset += 15

    def _draw_generation_info(self) -> None:
        """Draw generation info overlay on the world"""
        if self.paused:
            status_text = "PAUSED"
            color = (255, 255, 0)
        elif self.fast_mode:
            status_text = "FAST MODE"
            color = (0, 255, 0)
        elif not self.world.simulation_running:
            status_text = "STOPPED"
            color = (255, 0, 0)
        else:
            status_text = "RUNNING"
            color = (0, 255, 0)

        # Status indicator
        surface = self.large_font.render(status_text, True, color)
        self.screen.blit(surface, (10, 10))

        # Generation info
        gen_text = f"Generation {self.world.current_generation}"
        surface = self.font.render(gen_text, True, self.colors['text'])
        self.screen.blit(surface, (10, 40))

    def _draw_help_panel(self) -> None:
        """Draw help overlay"""
        # Semi-transparent background
        help_surface = pygame.Surface((self.world.width, self.world.height), pygame.SRCALPHA)
        help_surface.fill((0, 0, 0, 180))
        self.screen.blit(help_surface, (0, 0))

        # Help text
        help_lines = [
            "Learning to Fly - Help",
            "",
            "Controls:",
            "  SPACE - Pause/Resume simulation",
            "  R - Reset simulation",
            "  F - Toggle fast mode",
            "  N - Skip to next generation",
            "  V - Toggle vision rays",
            "  T - Toggle bird trails",
            "  S - Toggle statistics panel",
            "  H - Toggle this help",
            "  ESC - Quit",
            "",
            "Mouse:",
            "  Left click - Add food",
            "  Right click - Add bird",
            "",
            "Press H to close help"
        ]

        y_start = 100
        for i, line in enumerate(help_lines):
            if line.startswith("Learning to Fly"):
                surface = self.large_font.render(line, True, (255, 255, 0))
            elif line.endswith(":"):
                surface = self.font.render(line, True, (0, 255, 255))
            else:
                surface = self.font.render(line, True, self.colors['text'])

            self.screen.blit(surface, (50, y_start + i * 25))

    def _update_fps(self) -> None:
        """Update FPS counter"""
        current_time = time.time()
        if current_time - self.last_fps_update >= 1.0:
            self.fps_counter = self.frame_count
            self.frame_count = 0
            self.last_fps_update = current_time

    def run(self) -> None:
        """Main rendering loop"""
        print("Starting visualization...")
        print("Press H for help")

        self.world.start_simulation()

        while self.running:
            # Handle events
            self.handle_events()

            # Update simulation
            if not self.paused and self.world.simulation_running:
                # Run multiple steps in fast mode
                steps = 5 if self.fast_mode else 1
                for _ in range(steps):
                    if not self.world.step():
                        break

            # Render frame
            if not self.fast_mode or self.frame_count % 3 == 0:  # Reduce rendering in fast mode
                self.render_frame()

            # Control frame rate
            if self.fast_mode:
                self.clock.tick(120)  # Higher FPS in fast mode
            else:
                self.clock.tick(config.FPS)

        print("Visualization ended")
        pygame.quit()

# Utility function for running visualization
def run_simulation_with_visualization(world: World = None, **kwargs) -> None:
    """
    Run the simulation with interactive visualization.

    Args:
        world: World instance to visualize. If None, a new world is created.
        **kwargs: Additional arguments for world creation
    """
    if world is None:
        world = World(**kwargs)

    renderer = SimulationRenderer(world)
    renderer.run()

# Example usage
if __name__ == "__main__":
    # Create and run simulation
    world = World(width=1000, height=700, bird_count=100, food_count=40)
    run_simulation_with_visualization(world)
