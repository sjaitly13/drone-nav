# API Documentation

## DroneNavigationSystem

The main system class that orchestrates all components of the autonomous drone navigation system.

### Constructor

```python
DroneNavigationSystem(config_path: str = "src/config/default_config.yaml")
```

**Parameters:**
- `config_path` (str): Path to the configuration YAML file

### Methods

#### train_agent(agent_type: str, episodes: int)

Train a reinforcement learning agent.

**Parameters:**
- `agent_type` (str): Type of agent ('dqn' or 'ppo')
- `episodes` (int): Number of training episodes

**Example:**
```python
system = DroneNavigationSystem()
system.train_agent(agent_type='dqn', episodes=1000)
```

#### run_inference(episodes: int)

Run inference with a trained agent.

**Parameters:**
- `episodes` (int): Number of episodes to run

**Example:**
```python
system.load_model('models/dqn_best.pth')
system.run_inference(episodes=10)
```

#### run_demo()

Run a visual demo of the system.

**Example:**
```python
system.run_demo()
```

#### save_model(path: str)

Save the trained model.

**Parameters:**
- `path` (str): Path to save the model

#### load_model(path: str)

Load a trained model.

**Parameters:**
- `path` (str): Path to the model file

#### get_system_info() -> Dict[str, Any]

Get system information.

**Returns:**
- Dictionary containing system information

## DQNAgent

Deep Q-Network agent for reinforcement learning.

### Constructor

```python
DQNAgent(state_size: int, action_size: int, config: Dict[str, Any], device: torch.device)
```

### Methods

#### act(state: np.ndarray, training: bool = True) -> int

Choose an action using epsilon-greedy policy.

**Parameters:**
- `state` (np.ndarray): Current state
- `training` (bool): Whether in training mode

**Returns:**
- Action index

#### remember(state, action, reward, next_state, done)

Store experience in replay buffer.

#### replay()

Train the network on a batch of experiences.

## PPOAgent

Proximal Policy Optimization agent for reinforcement learning.

### Constructor

```python
PPOAgent(state_size: int, action_size: int, config: Dict[str, Any], device: torch.device)
```

### Methods

#### act(state: np.ndarray, training: bool = True) -> Tuple[int, float, float]

Choose an action and return action, log_prob, and value.

**Returns:**
- Tuple of (action, log_prob, value)

#### remember(state, action, reward, value, log_prob, done)

Store experience in memory.

#### update()

Update the policy and value networks.

## DroneEnvironment

3D drone navigation environment.

### Constructor

```python
DroneEnvironment(grid_size: int = 50, max_steps: int = 1000, 
                 obstacle_density: float = 0.2, reward_structure: Dict[str, float] = None)
```

### Methods

#### reset() -> Tuple[np.ndarray, Dict[str, Any]]

Reset the environment.

**Returns:**
- Tuple of (observation, info)

#### step(action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]

Take a step in the environment.

**Parameters:**
- `action` (int): Action to take

**Returns:**
- Tuple of (observation, reward, done, truncated, info)

#### render(mode: str = "human")

Render the environment.

## ObstacleDetector

Computer vision-based obstacle detection.

### Constructor

```python
ObstacleDetector(threshold: float = 0.5, max_detections: int = 10, fov: float = 90)
```

### Methods

#### detect_obstacles(image: np.ndarray) -> List[Dict[str, Any]]

Detect obstacles in the given image.

**Parameters:**
- `image` (np.ndarray): Input image

**Returns:**
- List of detection dictionaries

#### visualize_detections(image: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray

Visualize detections on the image.

**Returns:**
- Image with detections visualized

## MetricsTracker

Track and analyze training metrics.

### Methods

#### update(episode: int, reward: float, steps: int, info: Dict[str, Any])

Update metrics with new episode data.

#### plot_training_progress(save_path: Optional[str] = None)

Plot training progress.

#### get_summary() -> Dict[str, Any]

Get summary statistics.

#### print_summary()

Print summary statistics to console.
