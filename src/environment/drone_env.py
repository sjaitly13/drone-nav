"""
Drone Navigation Environment
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
import math
from typing import Dict, Any, Tuple, Optional


class DroneEnvironment(gym.Env):
    """3D Drone Navigation Environment"""
    
    def __init__(self, grid_size: int = 50, max_steps: int = 1000, 
                 obstacle_density: float = 0.2, reward_structure: Dict[str, float] = None):
        super(DroneEnvironment, self).__init__()
        
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.obstacle_density = obstacle_density
        self.reward_structure = reward_structure or {
            'goal_reached': 100,
            'obstacle_hit': -50,
            'step_penalty': -1,
            'progress_reward': 1
        }
        
        # Environment state
        self.grid = None
        self.drone_pos = None
        self.goal_pos = None
        self.steps = 0
        self.render_mode = None
        
        # Action space: [forward, backward, left, right, up, down, stay]
        self.action_space = spaces.Discrete(7)
        
        # Observation space: drone position (3) + goal position (3) + obstacle distances (6) + goal distance (1)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(13,), dtype=np.float32
        )
        
        # Pygame for rendering
        self.screen = None
        self.clock = None
        
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment"""
        super().reset(seed=seed)
        
        # Generate new environment
        self._generate_environment()
        
        # Reset drone position
        self.drone_pos = np.array([0, 0, 0], dtype=np.float32)
        
        # Reset steps
        self.steps = 0
        
        # Get initial observation
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step in the environment"""
        self.steps += 1
        
        # Get old position
        old_pos = self.drone_pos.copy()
        
        # Apply action
        self._apply_action(action)
        
        # Check collision
        collision = self._check_collision()
        
        # Check if goal reached
        goal_reached = self._check_goal_reached()
        
        # Calculate reward
        reward = self._calculate_reward(old_pos, collision, goal_reached)
        
        # Check if episode is done
        done = goal_reached or collision or self.steps >= self.max_steps
        
        # Get observation and info
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, done, False, info
    
    def _generate_environment(self):
        """Generate a new environment with obstacles and goal"""
        # Initialize grid
        self.grid = np.zeros((self.grid_size, self.grid_size, self.grid_size), dtype=bool)
        
        # Generate obstacles
        num_obstacles = int(self.grid_size ** 3 * self.obstacle_density)
        obstacle_positions = []
        
        for _ in range(num_obstacles):
            while True:
                pos = np.random.randint(0, self.grid_size, 3)
                # Don't place obstacles at origin or too close to origin
                if np.linalg.norm(pos) > 5:
                    self.grid[pos[0], pos[1], pos[2]] = True
                    obstacle_positions.append(pos)
                    break
        
        # Generate goal position
        while True:
            goal_pos = np.random.randint(0, self.grid_size, 3)
            # Don't place goal at origin or on obstacles
            if np.linalg.norm(goal_pos) > 10 and not self.grid[goal_pos[0], goal_pos[1], goal_pos[2]]:
                self.goal_pos = goal_pos.astype(np.float32)
                break
    
    def _apply_action(self, action: int):
        """Apply the given action to move the drone"""
        # Action mapping: [forward, backward, left, right, up, down, stay]
        action_vectors = {
            0: np.array([1, 0, 0]),   # forward (x+)
            1: np.array([-1, 0, 0]),  # backward (x-)
            2: np.array([0, 1, 0]),   # left (y+)
            3: np.array([0, -1, 0]),  # right (y-)
            4: np.array([0, 0, 1]),   # up (z+)
            5: np.array([0, 0, -1]),  # down (z-)
            6: np.array([0, 0, 0])    # stay
        }
        
        # Calculate new position
        new_pos = self.drone_pos + action_vectors[action]
        
        # Check bounds
        if (0 <= new_pos[0] < self.grid_size and 
            0 <= new_pos[1] < self.grid_size and 
            0 <= new_pos[2] < self.grid_size):
            self.drone_pos = new_pos
    
    def _check_collision(self) -> bool:
        """Check if drone collides with obstacle"""
        pos = self.drone_pos.astype(int)
        return self.grid[pos[0], pos[1], pos[2]]
    
    def _check_goal_reached(self) -> bool:
        """Check if drone reached the goal"""
        return np.linalg.norm(self.drone_pos - self.goal_pos) < 1.0
    
    def _calculate_reward(self, old_pos: np.ndarray, collision: bool, goal_reached: bool) -> float:
        """Calculate reward for the current state"""
        reward = 0
        
        if goal_reached:
            reward += self.reward_structure['goal_reached']
        elif collision:
            reward += self.reward_structure['obstacle_hit']
        else:
            # Step penalty
            reward += self.reward_structure['step_penalty']
            
            # Progress reward (closer to goal)
            old_distance = np.linalg.norm(old_pos - self.goal_pos)
            new_distance = np.linalg.norm(self.drone_pos - self.goal_pos)
            if new_distance < old_distance:
                reward += self.reward_structure['progress_reward']
        
        return reward
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation"""
        # Drone position (3)
        drone_pos = self.drone_pos
        
        # Goal position (3)
        goal_pos = self.goal_pos
        
        # Obstacle distances in 6 directions (6)
        obstacle_distances = self._get_obstacle_distances()
        
        # Distance to goal (1)
        goal_distance = np.linalg.norm(self.drone_pos - self.goal_pos)
        
        return np.concatenate([
            drone_pos,
            goal_pos,
            obstacle_distances,
            [goal_distance]
        ]).astype(np.float32)
    
    def _get_obstacle_distances(self) -> np.ndarray:
        """Get distances to obstacles in 6 directions"""
        directions = [
            [1, 0, 0], [-1, 0, 0],  # forward, backward
            [0, 1, 0], [0, -1, 0],  # left, right
            [0, 0, 1], [0, 0, -1]   # up, down
        ]
        
        distances = []
        pos = self.drone_pos.astype(int)
        
        for direction in directions:
            distance = 0
            current_pos = pos.copy()
            
            while True:
                current_pos += direction
                if (current_pos[0] < 0 or current_pos[0] >= self.grid_size or
                    current_pos[1] < 0 or current_pos[1] >= self.grid_size or
                    current_pos[2] < 0 or current_pos[2] >= self.grid_size):
                    break
                
                if self.grid[current_pos[0], current_pos[1], current_pos[2]]:
                    break
                
                distance += 1
            
            distances.append(distance)
        
        return np.array(distances, dtype=np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information"""
        return {
            'drone_position': self.drone_pos.copy(),
            'goal_position': self.goal_pos.copy(),
            'goal_distance': np.linalg.norm(self.drone_pos - self.goal_pos),
            'steps': self.steps,
            'max_steps': self.max_steps
        }
    
    def render(self, mode: str = "human"):
        """Render the environment"""
        if mode == "human":
            if self.screen is None:
                pygame.init()
                self.screen = pygame.display.set_mode((800, 600))
                pygame.display.set_caption("Drone Navigation Environment")
                self.clock = pygame.time.Clock()
            
            # Clear screen
            self.screen.fill((0, 0, 0))
            
            # Draw 2D projection (top-down view)
            scale = 600 / self.grid_size
            
            # Draw obstacles
            for x in range(self.grid_size):
                for y in range(self.grid_size):
                    for z in range(self.grid_size):
                        if self.grid[x, y, z]:
                            screen_x = int(x * scale)
                            screen_y = int(y * scale)
                            pygame.draw.circle(self.screen, (100, 100, 100), 
                                            (screen_x, screen_y), 2)
            
            # Draw drone
            drone_screen_x = int(self.drone_pos[0] * scale)
            drone_screen_y = int(self.drone_pos[1] * scale)
            pygame.draw.circle(self.screen, (0, 255, 0), 
                             (drone_screen_x, drone_screen_y), 5)
            
            # Draw goal
            goal_screen_x = int(self.goal_pos[0] * scale)
            goal_screen_y = int(self.goal_pos[1] * scale)
            pygame.draw.circle(self.screen, (255, 0, 0), 
                             (goal_screen_x, goal_screen_y), 8)
            
            # Draw path line
            pygame.draw.line(self.screen, (0, 255, 255), 
                           (drone_screen_x, drone_screen_y),
                           (goal_screen_x, goal_screen_y), 2)
            
            # Update display
            pygame.display.flip()
            self.clock.tick(30)
    
    def close(self):
        """Close the environment"""
        if self.screen is not None:
            pygame.quit()
    
    def get_info(self) -> Dict[str, Any]:
        """Get environment information"""
        return {
            'grid_size': self.grid_size,
            'max_steps': self.max_steps,
            'obstacle_density': self.obstacle_density,
            'action_space': self.action_space.n,
            'observation_space': self.observation_space.shape[0]
        }
