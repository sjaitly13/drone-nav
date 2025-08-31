"""
Metrics tracking for Drone Navigation System
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, Any, List, Optional
from pathlib import Path
import json


class MetricsTracker:
    """Track and analyze training metrics"""
    
    def __init__(self):
        self.episodes = []
        self.rewards = []
        self.steps = []
        self.goal_reached = []
        self.collisions = []
        self.avg_rewards = []
        self.success_rate = []
        
        # Additional metrics
        self.losses = []
        self.epsilon_values = []
        self.episode_times = []
        
    def update(self, episode: int, reward: float, steps: int, info: Dict[str, Any]):
        """Update metrics with new episode data"""
        self.episodes.append(episode)
        self.rewards.append(reward)
        self.steps.append(steps)
        
        # Extract additional info
        self.goal_reached.append(info.get('goal_reached', False))
        self.collisions.append(info.get('collision', False))
        
        # Calculate running averages
        if len(self.rewards) >= 100:
            self.avg_rewards.append(np.mean(self.rewards[-100:]))
        else:
            self.avg_rewards.append(np.mean(self.rewards))
        
        # Calculate success rate
        if len(self.goal_reached) >= 100:
            recent_successes = sum(self.goal_reached[-100:])
            self.success_rate.append(recent_successes / 100)
        else:
            self.success_rate.append(sum(self.goal_reached) / len(self.goal_reached))
    
    def get_average_reward(self, window: int = 100) -> float:
        """Get average reward over the last window episodes"""
        if len(self.rewards) < window:
            return np.mean(self.rewards)
        return np.mean(self.rewards[-window:])
    
    def get_success_rate(self, window: int = 100) -> float:
        """Get success rate over the last window episodes"""
        if len(self.goal_reached) < window:
            return sum(self.goal_reached) / len(self.goal_reached)
        return sum(self.goal_reached[-window:]) / window
    
    def get_best_reward(self) -> float:
        """Get the best reward achieved"""
        return max(self.rewards) if self.rewards else 0
    
    def get_episode_with_best_reward(self) -> int:
        """Get episode number with best reward"""
        if not self.rewards:
            return 0
        return self.episodes[np.argmax(self.rewards)]
    
    def plot_training_progress(self, save_path: Optional[str] = None):
        """Plot training progress"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Reward plot
        axes[0, 0].plot(self.episodes, self.rewards, alpha=0.6, label='Episode Reward')
        axes[0, 0].plot(self.episodes, self.avg_rewards, 'r-', linewidth=2, label='Average Reward (100 ep)')
        axes[0, 0].set_title('Training Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Steps plot
        axes[0, 1].plot(self.episodes, self.steps, alpha=0.6)
        axes[0, 1].set_title('Steps per Episode')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Steps')
        axes[0, 1].grid(True)
        
        # Success rate plot
        axes[1, 0].plot(self.episodes, self.success_rate, 'g-', linewidth=2)
        axes[1, 0].set_title('Success Rate (100 episode window)')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Success Rate')
        axes[1, 0].grid(True)
        
        # Collision rate plot
        collision_rate = []
        for i in range(len(self.collisions)):
            if i >= 99:
                recent_collisions = sum(self.collisions[i-99:i+1])
                collision_rate.append(recent_collisions / 100)
            else:
                collision_rate.append(sum(self.collisions[:i+1]) / (i+1))
        
        axes[1, 1].plot(self.episodes, collision_rate, 'r-', linewidth=2)
        axes[1, 1].set_title('Collision Rate (100 episode window)')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Collision Rate')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training progress plot saved to {save_path}")
        
        plt.show()
    
    def plot_reward_distribution(self, save_path: Optional[str] = None):
        """Plot reward distribution"""
        plt.figure(figsize=(10, 6))
        plt.hist(self.rewards, bins=50, alpha=0.7, edgecolor='black')
        plt.axvline(np.mean(self.rewards), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(self.rewards):.2f}')
        plt.axvline(np.median(self.rewards), color='green', linestyle='--', 
                   label=f'Median: {np.median(self.rewards):.2f}')
        plt.title('Reward Distribution')
        plt.xlabel('Reward')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Reward distribution plot saved to {save_path}")
        
        plt.show()
    
    def save_metrics(self, file_path: str):
        """Save metrics to JSON file"""
        metrics_data = {
            'episodes': self.episodes,
            'rewards': self.rewards,
            'steps': self.steps,
            'goal_reached': self.goal_reached,
            'collisions': self.collisions,
            'avg_rewards': self.avg_rewards,
            'success_rate': self.success_rate,
            'summary': self.get_summary()
        }
        
        # Create directory if it doesn't exist
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w') as f:
            json.dump(metrics_data, f, indent=2)
        
        print(f"Metrics saved to {file_path}")
    
    def load_metrics(self, file_path: str):
        """Load metrics from JSON file"""
        with open(file_path, 'r') as f:
            metrics_data = json.load(f)
        
        self.episodes = metrics_data['episodes']
        self.rewards = metrics_data['rewards']
        self.steps = metrics_data['steps']
        self.goal_reached = metrics_data['goal_reached']
        self.collisions = metrics_data['collisions']
        self.avg_rewards = metrics_data['avg_rewards']
        self.success_rate = metrics_data['success_rate']
        
        print(f"Metrics loaded from {file_path}")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics"""
        if not self.rewards:
            return {}
        
        return {
            'total_episodes': len(self.episodes),
            'total_successes': sum(self.goal_reached),
            'total_collisions': sum(self.collisions),
            'overall_success_rate': sum(self.goal_reached) / len(self.goal_reached),
            'overall_collision_rate': sum(self.collisions) / len(self.collisions),
            'best_reward': max(self.rewards),
            'worst_reward': min(self.rewards),
            'mean_reward': np.mean(self.rewards),
            'std_reward': np.std(self.rewards),
            'mean_steps': np.mean(self.steps),
            'std_steps': np.std(self.steps),
            'final_avg_reward': self.avg_rewards[-1] if self.avg_rewards else 0,
            'final_success_rate': self.success_rate[-1] if self.success_rate else 0
        }
    
    def print_summary(self):
        """Print summary statistics"""
        summary = self.get_summary()
        if not summary:
            print("No metrics available")
            return
        
        print("\n" + "="*50)
        print("TRAINING SUMMARY")
        print("="*50)
        print(f"Total Episodes: {summary['total_episodes']}")
        print(f"Total Successes: {summary['total_successes']}")
        print(f"Total Collisions: {summary['total_collisions']}")
        print(f"Overall Success Rate: {summary['overall_success_rate']:.2%}")
        print(f"Overall Collision Rate: {summary['overall_collision_rate']:.2%}")
        print(f"Best Reward: {summary['best_reward']:.2f}")
        print(f"Worst Reward: {summary['worst_reward']:.2f}")
        print(f"Mean Reward: {summary['mean_reward']:.2f} ± {summary['std_reward']:.2f}")
        print(f"Mean Steps: {summary['mean_steps']:.1f} ± {summary['std_steps']:.1f}")
        print(f"Final Average Reward: {summary['final_avg_reward']:.2f}")
        print(f"Final Success Rate: {summary['final_success_rate']:.2%}")
        print("="*50)
