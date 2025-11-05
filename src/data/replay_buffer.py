"""
Replay Buffer for storing and sampling transitions
Used for training the dynamics model and PPO
"""
import numpy as np
from collections import deque
import random


class ReplayBuffer:
    """
    Simple replay buffer for storing (s, a, s', r, done) transitions
    """

    def __init__(self, capacity=100000):
        """
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, next_state, reward, done):
        """
        Add a transition to the buffer

        Args:
            state: Current state
            action: Action taken
            next_state: Resulting next state
            reward: Reward received
            done: Whether episode terminated
        """
        # Convert to numpy arrays and ensure correct shapes
        state = np.array(state, dtype=np.float32).reshape(-1)
        action = np.array(action, dtype=np.float32).reshape(-1)
        next_state = np.array(next_state, dtype=np.float32).reshape(-1)

        # Extract scalar reward (handle both scalar and array)
        if isinstance(reward, np.ndarray):
            reward = float(reward.item())
        else:
            reward = float(reward)

        transition = {
            'state': state,
            'action': action,
            'next_state': next_state,
            'reward': reward,
            'done': bool(done)
        }
        self.buffer.append(transition)

    def add_batch(self, states, actions, next_states, rewards, dones):
        """
        Add a batch of transitions

        Args:
            states: Array of states (N, state_dim)
            actions: Array of actions (N, action_dim)
            next_states: Array of next states (N, state_dim)
            rewards: Array of rewards (N,)
            dones: Array of done flags (N,)
        """
        for s, a, ns, r, d in zip(states, actions, next_states, rewards, dones):
            self.add(s, a, ns, r, d)

    def sample(self, batch_size):
        """
        Sample a random batch of transitions

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Dictionary with batched transitions
        """
        batch_size = min(batch_size, len(self.buffer))
        samples = random.sample(self.buffer, batch_size)

        # Convert list of dicts to dict of arrays
        batch = {
            'states': np.vstack([s['state'] for s in samples]).astype(np.float32),
            'actions': np.vstack([s['action'] for s in samples]).astype(np.float32),
            'next_states': np.vstack([s['next_state'] for s in samples]).astype(np.float32),
            'rewards': np.array([s['reward'] for s in samples], dtype=np.float32),
            'dones': np.array([s['done'] for s in samples], dtype=np.float32)
        }
        return batch

    def get_all(self):
        """
        Get all transitions in the buffer

        Returns:
            Dictionary with all transitions
        """
        if len(self.buffer) == 0:
            return None

        # Use vstack to properly stack arrays
        batch = {
            'states': np.vstack([s['state'] for s in self.buffer]).astype(np.float32),
            'actions': np.vstack([s['action'] for s in self.buffer]).astype(np.float32),
            'next_states': np.vstack([s['next_state'] for s in self.buffer]).astype(np.float32),
            'rewards': np.array([s['reward'] for s in self.buffer], dtype=np.float32),
            'dones': np.array([s['done'] for s in self.buffer], dtype=np.float32)
        }
        return batch

    def __len__(self):
        """Return current size of buffer"""
        return len(self.buffer)

    def clear(self):
        """Clear all transitions from buffer"""
        self.buffer.clear()

    def save(self, filepath):
        """
        Save buffer to file

        Args:
            filepath: Path to save buffer
        """
        data = self.get_all()
        if data is not None:
            np.savez(filepath, **data)

    def load(self, filepath):
        """
        Load buffer from file

        Args:
            filepath: Path to load buffer from
        """
        data = np.load(filepath)
        self.add_batch(
            data['states'],
            data['actions'],
            data['next_states'],
            data['rewards'],
            data['dones']
        )

    def get_statistics(self):
        """
        Get statistics about the buffer contents

        Returns:
            Dictionary with statistics
        """
        if len(self.buffer) == 0:
            return None

        all_data = self.get_all()

        stats = {
            'size': len(self.buffer),
            'capacity': self.capacity,
            'state_mean': np.mean(all_data['states'], axis=0),
            'state_std': np.std(all_data['states'], axis=0),
            'action_mean': np.mean(all_data['actions'], axis=0),
            'action_std': np.std(all_data['actions'], axis=0),
            'reward_mean': np.mean(all_data['rewards']),
            'reward_std': np.std(all_data['rewards']),
            'done_ratio': np.mean(all_data['dones'])
        }
        return stats


class TrajectoryBuffer:
    """
    Buffer for storing complete trajectories (for PPO)
    Stores full episodes instead of individual transitions
    """

    def __init__(self):
        """Initialize empty trajectory buffer"""
        self.trajectories = []

    def start_trajectory(self):
        """Start a new trajectory"""
        self.current_trajectory = {
            'states': [],
            'actions': [],
            'rewards': [],
            'dones': [],
            'values': [],
            'log_probs': []
        }

    def add_step(self, state, action, reward, done, value=None, log_prob=None):
        """
        Add a step to the current trajectory

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            done: Whether episode terminated
            value: Value estimate (for PPO)
            log_prob: Log probability of action (for PPO)
        """
        self.current_trajectory['states'].append(state)
        self.current_trajectory['actions'].append(action)
        self.current_trajectory['rewards'].append(reward)
        self.current_trajectory['dones'].append(done)

        if value is not None:
            self.current_trajectory['values'].append(value)
        if log_prob is not None:
            self.current_trajectory['log_probs'].append(log_prob)

    def end_trajectory(self):
        """Finish current trajectory and add to buffer"""
        # Convert lists to numpy arrays
        trajectory = {
            'states': np.array(self.current_trajectory['states'], dtype=np.float32),
            'actions': np.array(self.current_trajectory['actions'], dtype=np.float32),
            'rewards': np.array(self.current_trajectory['rewards'], dtype=np.float32),
            'dones': np.array(self.current_trajectory['dones'], dtype=np.float32)
        }

        if self.current_trajectory['values']:
            trajectory['values'] = np.array(self.current_trajectory['values'], dtype=np.float32)
        if self.current_trajectory['log_probs']:
            trajectory['log_probs'] = np.array(self.current_trajectory['log_probs'], dtype=np.float32)

        self.trajectories.append(trajectory)
        self.current_trajectory = None

    def get_all_trajectories(self):
        """Get all stored trajectories"""
        return self.trajectories

    def clear(self):
        """Clear all trajectories"""
        self.trajectories = []
        self.current_trajectory = None

    def __len__(self):
        """Return number of trajectories"""
        return len(self.trajectories)
