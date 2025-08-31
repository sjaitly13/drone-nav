#!/usr/bin/env python3
"""
Main execution script for Autonomous Drone Navigation System
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.main import DroneNavigationSystem
from src.utils.logger import setup_logger

def main():
    """Main function to run the drone navigation system"""
    parser = argparse.ArgumentParser(description="Autonomous Drone Navigation System")
    parser.add_argument("--mode", choices=["train", "test", "demo"], default="demo",
                       help="Mode to run the system in")
    parser.add_argument("--agent", choices=["dqn", "ppo"], default="dqn",
                       help="Type of RL agent to use")
    parser.add_argument("--episodes", type=int, default=100,
                       help="Number of episodes to run")
    parser.add_argument("--model_path", type=str, default=None,
                       help="Path to pre-trained model")
    parser.add_argument("--config", type=str, default="src/config/default_config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], 
                       default="INFO", help="Logging level")
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logger(level=args.log_level)
    logger.info("Starting Autonomous Drone Navigation System")
    
    # Initialize the system
    try:
        system = DroneNavigationSystem(config_path=args.config)
        logger.info(f"System initialized successfully")
        
        if args.mode == "train":
            logger.info(f"Starting training with {args.agent} agent for {args.episodes} episodes")
            system.train_agent(agent_type=args.agent, episodes=args.episodes)
            
        elif args.mode == "test":
            if args.model_path:
                logger.info(f"Loading model from {args.model_path}")
                system.load_model(args.model_path)
            logger.info(f"Starting testing for {args.episodes} episodes")
            system.run_inference(episodes=args.episodes)
            
        elif args.mode == "demo":
            if args.model_path:
                logger.info(f"Loading model from {args.model_path}")
                system.load_model(args.model_path)
            logger.info("Starting demo mode")
            system.run_demo()
            
    except Exception as e:
        logger.error(f"Error running system: {e}")
        sys.exit(1)
    
    logger.info("System execution completed")

if __name__ == "__main__":
    main()
