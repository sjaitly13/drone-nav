#!/usr/bin/env python3
"""
Demo script for Autonomous Drone Navigation System
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.main import DroneNavigationSystem
from src.utils.logger import setup_logger


def run_demo():
    """Run a demonstration of the drone navigation system"""
    logger = setup_logger()
    logger.info("Starting Drone Navigation System Demo")
    
    # Initialize the system
    system = DroneNavigationSystem()
    
    # Print system information
    info = system.get_system_info()
    logger.info("System Information:")
    for key, value in info.items():
        logger.info(f"  {key}: {value}")
    
    # Run a quick training demo
    logger.info("\nRunning quick training demo (50 episodes)...")
    system.train_agent(agent_type='dqn', episodes=50)
    
    # Run inference demo
    logger.info("\nRunning inference demo (5 episodes)...")
    system.run_inference(episodes=5)
    
    # Run visual demo
    logger.info("\nRunning visual demo...")
    system.run_demo()
    
    logger.info("Demo completed!")


def run_vision_demo():
    """Run a computer vision demo"""
    import cv2
    import numpy as np
    from src.vision.obstacle_detector import ObstacleDetector
    
    logger = setup_logger()
    logger.info("Starting Computer Vision Demo")
    
    # Initialize obstacle detector
    detector = ObstacleDetector()
    
    # Create a synthetic image with obstacles
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Draw some synthetic obstacles
    cv2.rectangle(image, (100, 100), (200, 200), (255, 255, 255), -1)
    cv2.rectangle(image, (400, 150), (500, 250), (255, 255, 255), -1)
    cv2.circle(image, (320, 240), 50, (255, 255, 255), -1)
    
    # Detect obstacles
    detections = detector.detect_obstacles(image)
    
    # Visualize detections
    vis_image = detector.visualize_detections(image, detections)
    
    # Display results
    cv2.imshow('Obstacle Detection Demo', vis_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    logger.info(f"Detected {len(detections)} obstacles")
    for i, detection in enumerate(detections):
        logger.info(f"  Obstacle {i+1}: Distance={detection['distance']:.1f}m, "
                   f"Confidence={detection['confidence']:.2f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Drone Navigation System Demo")
    parser.add_argument("--mode", choices=["full", "vision"], default="full",
                       help="Demo mode to run")
    
    args = parser.parse_args()
    
    if args.mode == "full":
        run_demo()
    elif args.mode == "vision":
        run_vision_demo()
