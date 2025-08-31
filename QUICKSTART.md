# Quick Start Guide

## Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/drone-nav.git
cd drone-nav
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Verify installation:**
```bash
python -c "import torch; import cv2; import gymnasium; print('Installation successful!')"
```

## Quick Demo

### Run the Full Demo
```bash
python demo.py
```

### Run Vision Demo Only
```bash
python demo.py --mode vision
```

## Basic Usage

### 1. Initialize the System
```python
from src.main import DroneNavigationSystem

# Initialize with default configuration
system = DroneNavigationSystem()
```

### 2. Train a DQN Agent
```python
# Train for 500 episodes
system.train_agent(agent_type='dqn', episodes=500)
```

### 3. Train a PPO Agent
```python
# Train for 500 episodes
system.train_agent(agent_type='ppo', episodes=500)
```

### 4. Run Inference
```python
# Load a trained model and run inference
system.load_model('models/dqn_best.pth')
system.run_inference(episodes=10)
```

### 5. Visual Demo
```python
# Run a visual demonstration
system.run_demo()
```

## Command Line Interface

### Training
```bash
# Train DQN agent
python main.py --mode train --agent dqn --episodes 1000

# Train PPO agent
python main.py --mode train --agent ppo --episodes 1000
```

### Testing
```bash
# Test with a trained model
python main.py --mode test --model_path models/dqn_best.pth --episodes 100
```

### Demo
```bash
# Run demo mode
python main.py --mode demo --model_path models/dqn_best.pth
```

## Configuration

The system uses YAML configuration files. The default configuration is in `src/config/default_config.yaml`.

### Key Configuration Options

```yaml
environment:
  grid_size: 50              # Size of the 3D grid
  obstacle_density: 0.2      # Density of obstacles
  max_steps: 1000           # Maximum steps per episode

agent:
  dqn:
    learning_rate: 0.001     # Learning rate for DQN
    epsilon_start: 1.0       # Initial exploration rate
    batch_size: 64          # Batch size for training

  ppo:
    learning_rate: 0.0003    # Learning rate for PPO
    clip_ratio: 0.2         # PPO clip ratio
```

## Project Structure

```
drone-nav/
├── src/                    # Source code
│   ├── agents/            # RL agents (DQN, PPO)
│   ├── environment/       # Simulation environment
│   ├── vision/           # Computer vision modules
│   ├── utils/            # Utility functions
│   └── config/           # Configuration files
├── models/               # Trained models (created during training)
├── data/                # Training data and logs
├── tests/               # Unit tests
├── docs/                # Documentation
├── main.py              # Main execution script
├── demo.py              # Demo script
└── requirements.txt     # Python dependencies
```

## Troubleshooting

### Common Issues

1. **Import errors:**
   - Make sure you're in the project root directory
   - Check that all dependencies are installed

2. **CUDA/GPU issues:**
   - The system automatically uses CPU if CUDA is not available
   - Check PyTorch installation: `python -c "import torch; print(torch.cuda.is_available())"`

3. **Pygame rendering issues:**
   - On headless servers, use `--mode test` instead of `--mode demo`
   - Install X11 forwarding for remote visualization

4. **YOLO model not loading:**
   - The system falls back to basic detection if YOLO is not available
   - Install ultralytics: `pip install ultralytics`

### Performance Tips

1. **For faster training:**
   - Reduce `grid_size` in configuration
   - Reduce `obstacle_density`
   - Use fewer episodes for initial testing

2. **For better results:**
   - Increase training episodes
   - Adjust learning rates
   - Experiment with different reward structures

## Next Steps

1. **Read the full documentation** in `docs/API.md`
2. **Explore the configuration** in `src/config/default_config.yaml`
3. **Run the tests** with `python -m pytest tests/`
4. **Experiment with different parameters** and reward structures
5. **Extend the system** with your own custom components

## Support

- Check the documentation in `docs/`
- Run tests to verify your installation
- Open an issue on GitHub for bugs
- Contribute by submitting pull requests
