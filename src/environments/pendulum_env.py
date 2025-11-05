"""
Normalized Pendulum Environment Wrapper
Normalizes states and actions for better neural network training
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class NormalizedPendulumEnv(gym.Wrapper):
    """
    Wrapper for Pendulum-v1 that normalizes observations and actions.

    State: [cos(theta), sin(theta), theta_dot]
    - cos(theta), sin(theta) already in [-1, 1]
    - theta_dot needs normalization (typically in [-8, 8])

    Action: torque in [-2, 2] (already normalized to [-1, 1] internally)
    """

    def __init__(self, env_name="Pendulum-v1", normalize_states=True, normalize_actions=True):
        """
        Args:
            env_name: Name of the gymnasium environment
            normalize_states: Whether to normalize observations
            normalize_actions: Whether to normalize actions
        """
        env = gym.make(env_name)
        super().__init__(env)

        self.normalize_states = normalize_states
        self.normalize_actions = normalize_actions

        # Pendulum state bounds
        # cos(theta): [-1, 1], sin(theta): [-1, 1], theta_dot: ~[-8, 8]
        self.state_mean = np.array([0.0, 0.0, 0.0])
        self.state_std = np.array([1.0, 1.0, 8.0])  # theta_dot normalization

        # Pendulum action bounds: [-2, 2]
        self.action_low = self.env.action_space.low[0]  # -2
        self.action_high = self.env.action_space.high[0]  # 2

        # Update action space to normalized [-1, 1] if needed
        if self.normalize_actions:
            self.action_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(1,),
                dtype=np.float32
            )

    def normalize_state(self, state):
        """Normalize state to roughly [-1, 1] range"""
        if not self.normalize_states:
            return state
        return (state - self.state_mean) / self.state_std

    def denormalize_state(self, normalized_state):
        """Convert normalized state back to original scale"""
        if not self.normalize_states:
            return normalized_state
        return normalized_state * self.state_std + self.state_mean

    def normalize_action(self, action):
        """Convert action from [-1, 1] to environment's action space"""
        if not self.normalize_actions:
            return action
        # Map from [-1, 1] to [action_low, action_high]
        return self.action_low + (action + 1.0) * 0.5 * (self.action_high - self.action_low)

    def denormalize_action(self, env_action):
        """Convert environment action to [-1, 1] range"""
        if not self.normalize_actions:
            return env_action
        # Map from [action_low, action_high] to [-1, 1]
        return 2.0 * (env_action - self.action_low) / (self.action_high - self.action_low) - 1.0

    def reset(self, **kwargs):
        """Reset environment and return normalized state"""
        state, info = self.env.reset(**kwargs)
        return self.normalize_state(state), info

    def step(self, action):
        """
        Take a step with normalized action

        Args:
            action: Normalized action in [-1, 1]

        Returns:
            normalized_state, reward, terminated, truncated, info
        """
        # Denormalize action for environment
        env_action = self.normalize_action(action)
        env_action = np.clip(env_action, self.action_low, self.action_high)

        # Ensure action is properly shaped for Pendulum
        if isinstance(env_action, np.ndarray):
            env_action = np.array([env_action.item()], dtype=np.float32)
        else:
            env_action = np.array([float(env_action)], dtype=np.float32)

        # Take step in environment
        state, reward, terminated, truncated, info = self.env.step(env_action)

        # Ensure state is 1D array
        state = np.array(state, dtype=np.float32).reshape(-1)

        # Normalize state
        normalized_state = self.normalize_state(state)

        # Extract scalar reward if it's an array
        if isinstance(reward, np.ndarray):
            reward = float(reward.item())

        return normalized_state, reward, terminated, truncated, info

    def get_state_bounds(self):
        """Get normalized state bounds"""
        if self.normalize_states:
            # After normalization, states are roughly in these ranges
            low = np.array([-1.0, -1.0, -1.0])
            high = np.array([1.0, 1.0, 1.0])
        else:
            low = self.env.observation_space.low
            high = self.env.observation_space.high
        return low, high

    def get_action_bounds(self):
        """Get action bounds (normalized or original)"""
        if self.normalize_actions:
            return -1.0, 1.0
        else:
            return self.action_low, self.action_high


def make_pendulum_env(normalize_states=True, normalize_actions=True):
    """
    Convenience function to create normalized Pendulum environment

    Args:
        normalize_states: Whether to normalize observations
        normalize_actions: Whether to normalize actions

    Returns:
        NormalizedPendulumEnv instance
    """
    return NormalizedPendulumEnv(
        env_name="Pendulum-v1",
        normalize_states=normalize_states,
        normalize_actions=normalize_actions
    )
