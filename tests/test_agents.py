"""
Unit tests for RL agents
"""

import unittest
import numpy as np
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from agents.dqn_agent import DQNAgent, DQNNetwork
from agents.ppo_agent import PPOAgent, PPONetwork


class TestDQNAgent(unittest.TestCase):
    """Test DQN Agent"""
    
    def setUp(self):
        self.state_size = 13
        self.action_size = 7
        self.config = {
            'learning_rate': 0.001,
            'gamma': 0.99,
            'epsilon_start': 1.0,
            'epsilon_end': 0.01,
            'epsilon_decay': 0.995,
            'memory_size': 1000,
            'batch_size': 32,
            'target_update': 100
        }
        self.device = torch.device('cpu')
        self.agent = DQNAgent(self.state_size, self.action_size, self.config, self.device)
    
    def test_network_architecture(self):
        """Test DQN network architecture"""
        network = DQNNetwork(self.state_size, self.action_size)
        state = torch.randn(1, self.state_size)
        output = network(state)
        
        self.assertEqual(output.shape, (1, self.action_size))
    
    def test_agent_initialization(self):
        """Test agent initialization"""
        self.assertEqual(self.agent.state_size, self.state_size)
        self.assertEqual(self.agent.action_size, self.action_size)
        self.assertEqual(self.agent.epsilon, 1.0)
        self.assertEqual(len(self.agent.memory), 0)
    
    def test_act_method(self):
        """Test action selection"""
        state = np.random.randn(self.state_size)
        action = self.agent.act(state)
        
        self.assertIsInstance(action, int)
        self.assertGreaterEqual(action, 0)
        self.assertLess(action, self.action_size)
    
    def test_remember_method(self):
        """Test experience storage"""
        state = np.random.randn(self.state_size)
        action = 0
        reward = 1.0
        next_state = np.random.randn(self.state_size)
        done = False
        
        self.agent.remember(state, action, reward, next_state, done)
        self.assertEqual(len(self.agent.memory), 1)
    
    def test_replay_method(self):
        """Test training on replay buffer"""
        # Fill memory
        for _ in range(50):
            state = np.random.randn(self.state_size)
            action = np.random.randint(0, self.action_size)
            reward = np.random.randn()
            next_state = np.random.randn(self.state_size)
            done = np.random.choice([True, False])
            self.agent.remember(state, action, reward, next_state, done)
        
        # Test replay
        initial_epsilon = self.agent.epsilon
        self.agent.replay()
        self.assertLess(self.agent.epsilon, initial_epsilon)


class TestPPOAgent(unittest.TestCase):
    """Test PPO Agent"""
    
    def setUp(self):
        self.state_size = 13
        self.action_size = 7
        self.config = {
            'learning_rate': 0.0003,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_ratio': 0.2,
            'value_loss_coef': 0.5,
            'entropy_coef': 0.01,
            'max_grad_norm': 0.5,
            'ppo_epochs': 4,
            'batch_size': 32
        }
        self.device = torch.device('cpu')
        self.agent = PPOAgent(self.state_size, self.action_size, self.config, self.device)
    
    def test_network_architecture(self):
        """Test PPO network architecture"""
        network = PPONetwork(self.state_size, self.action_size)
        state = torch.randn(1, self.state_size)
        policy_logits, value = network(state)
        
        self.assertEqual(policy_logits.shape, (1, self.action_size))
        self.assertEqual(value.shape, (1, 1))
    
    def test_agent_initialization(self):
        """Test agent initialization"""
        self.assertEqual(self.agent.state_size, self.state_size)
        self.assertEqual(self.agent.action_size, self.action_size)
        self.assertEqual(len(self.agent.memory), 0)
    
    def test_act_method(self):
        """Test action selection"""
        state = np.random.randn(self.state_size)
        action, log_prob, value = self.agent.act(state)
        
        self.assertIsInstance(action, int)
        self.assertGreaterEqual(action, 0)
        self.assertLess(action, self.action_size)
        self.assertIsInstance(log_prob, float)
        self.assertIsInstance(value, float)
    
    def test_remember_method(self):
        """Test experience storage"""
        state = np.random.randn(self.state_size)
        action = 0
        reward = 1.0
        value = 0.5
        log_prob = 0.1
        done = False
        
        self.agent.remember(state, action, reward, value, log_prob, done)
        self.assertEqual(len(self.agent.memory), 1)
    
    def test_compute_gae(self):
        """Test GAE computation"""
        rewards = [1.0, 0.5, -0.5]
        values = [0.8, 0.6, 0.4]
        dones = [False, False, True]
        
        advantages, returns = self.agent.compute_gae(rewards, values, dones)
        
        self.assertEqual(len(advantages), len(rewards))
        self.assertEqual(len(returns), len(rewards))


if __name__ == '__main__':
    unittest.main()
