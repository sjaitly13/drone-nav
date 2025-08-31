"""
Main system class for Autonomous Drone Navigation
"""

import os
import yaml
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional

from .agents.dqn_agent import DQNAgent
from .agents.ppo_agent import PPOAgent
from .environment.drone_env import DroneEnvironment
from .vision.obstacle_detector import ObstacleDetector
from .utils.logger import setup_logger
from .utils.metrics import MetricsTracker


class DroneNavigationSystem:
    """Main system class that orchestrates all components"""
    
    def __init__(self, config_path: str = "src/config/default_config.yaml"):
        """Initialize the drone navigation system"""
        self.logger = setup_logger()
        self.config = self._load_config(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize components
        self.env = None
        self.agent = None
        self.obstacle_detector = None
        self.metrics = MetricsTracker()
        
        self._initialize_components()
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            self.logger.info(f"Configuration loaded from {config_path}")
            return config
        except Exception as e:
            self.logger.error(f"Error loading config: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            'environment': {
                'max_steps': 1000,
                'grid_size': 50,
                'obstacle_density': 0.2,
                'reward_structure': {
                    'goal_reached': 100,
                    'obstacle_hit': -50,
                    'step_penalty': -1,
                    'progress_reward': 1
                }
            },
            'agent': {
                'dqn': {
                    'learning_rate': 0.001,
                    'gamma': 0.99,
                    'epsilon_start': 1.0,
                    'epsilon_end': 0.01,
                    'epsilon_decay': 0.995,
                    'memory_size': 10000,
                    'batch_size': 64,
                    'target_update': 100
                },
                'ppo': {
                    'learning_rate': 0.0003,
                    'gamma': 0.99,
                    'gae_lambda': 0.95,
                    'clip_ratio': 0.2,
                    'value_loss_coef': 0.5,
                    'entropy_coef': 0.01,
                    'max_grad_norm': 0.5
                }
            },
            'vision': {
                'detection_threshold': 0.5,
                'max_detections': 10,
                'camera_fov': 90
            }
        }
    
    def _initialize_components(self):
        """Initialize all system components"""
        self.logger.info("Initializing system components...")
        
        # Initialize environment
        self.env = DroneEnvironment(
            grid_size=self.config['environment']['grid_size'],
            max_steps=self.config['environment']['max_steps'],
            obstacle_density=self.config['environment']['obstacle_density'],
            reward_structure=self.config['environment']['reward_structure']
        )
        
        # Initialize obstacle detector
        self.obstacle_detector = ObstacleDetector(
            threshold=self.config['vision']['detection_threshold'],
            max_detections=self.config['vision']['max_detections'],
            fov=self.config['vision']['camera_fov']
        )
        
        self.logger.info("System components initialized successfully")
    
    def train_agent(self, agent_type: str = "dqn", episodes: int = 1000):
        """Train the RL agent"""
        self.logger.info(f"Starting training with {agent_type} agent for {episodes} episodes")
        
        # Initialize agent
        if agent_type == "dqn":
            self.agent = DQNAgent(
                state_size=self.env.observation_space.shape[0],
                action_size=self.env.action_space.n,
                config=self.config['agent']['dqn'],
                device=self.device
            )
        elif agent_type == "ppo":
            self.agent = PPOAgent(
                state_size=self.env.observation_space.shape[0],
                action_size=self.env.action_space.n,
                config=self.config['agent']['ppo'],
                device=self.device
            )
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")
        
        # Training loop
        best_reward = float('-inf')
        for episode in range(episodes):
            state = self.env.reset()
            total_reward = 0
            steps = 0
            
            while True:
                # Get action from agent
                action = self.agent.act(state)
                
                # Take step in environment
                next_state, reward, done, info = self.env.step(action)
                
                # Store experience (for DQN)
                if hasattr(self.agent, 'remember'):
                    self.agent.remember(state, action, reward, next_state, done)
                
                # Update state and metrics
                state = next_state
                total_reward += reward
                steps += 1
                
                # Train agent
                if hasattr(self.agent, 'replay') and len(self.agent.memory) > self.agent.batch_size:
                    self.agent.replay()
                
                if done:
                    break
            
            # Log progress
            self.metrics.update(episode, total_reward, steps, info)
            
            if episode % 100 == 0:
                avg_reward = self.metrics.get_average_reward(100)
                self.logger.info(f"Episode {episode}: Reward = {total_reward:.2f}, "
                               f"Avg Reward (last 100) = {avg_reward:.2f}")
                
                # Save best model
                if total_reward > best_reward:
                    best_reward = total_reward
                    self.save_model(f"models/{agent_type}_best.pth")
        
        self.logger.info("Training completed")
        self.metrics.plot_training_progress()
    
    def run_inference(self, episodes: int = 10):
        """Run inference with trained agent"""
        if self.agent is None:
            raise ValueError("No agent loaded. Please train or load a model first.")
        
        self.logger.info(f"Running inference for {episodes} episodes")
        
        for episode in range(episodes):
            state = self.env.reset()
            total_reward = 0
            steps = 0
            
            while True:
                action = self.agent.act(state, training=False)
                state, reward, done, info = self.env.step(action)
                total_reward += reward
                steps += 1
                
                if done:
                    break
            
            self.logger.info(f"Inference Episode {episode}: Reward = {total_reward:.2f}, Steps = {steps}")
    
    def run_demo(self):
        """Run a visual demo of the system"""
        if self.agent is None:
            self.logger.warning("No agent loaded. Running random policy demo.")
            self.agent = None
        
        self.logger.info("Starting demo mode")
        self.env.render_mode = "human"
        
        state = self.env.reset()
        total_reward = 0
        
        while True:
            if self.agent:
                action = self.agent.act(state, training=False)
            else:
                action = self.env.action_space.sample()  # Random action
            
            state, reward, done, info = self.env.step(action)
            total_reward += reward
            
            if done:
                self.logger.info(f"Demo completed. Total reward: {total_reward:.2f}")
                break
    
    def save_model(self, path: str):
        """Save the trained model"""
        if self.agent:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.agent.save(path)
            self.logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a trained model"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        
        # Determine agent type from filename
        if "dqn" in path.lower():
            self.agent = DQNAgent(
                state_size=self.env.observation_space.shape[0],
                action_size=self.env.action_space.n,
                config=self.config['agent']['dqn'],
                device=self.device
            )
        elif "ppo" in path.lower():
            self.agent = PPOAgent(
                state_size=self.env.observation_space.shape[0],
                action_size=self.env.action_space.n,
                config=self.config['agent']['ppo'],
                device=self.device
            )
        else:
            raise ValueError("Could not determine agent type from filename")
        
        self.agent.load(path)
        self.logger.info(f"Model loaded from {path}")
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get system information"""
        return {
            'device': str(self.device),
            'environment': self.env.get_info(),
            'agent': self.agent.get_info() if self.agent else None,
            'obstacle_detector': self.obstacle_detector.get_info(),
            'metrics': self.metrics.get_summary()
        }
