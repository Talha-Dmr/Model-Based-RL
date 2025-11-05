"""
Model-Based RL Agent
Uses learned dynamics model + CEM planner for control
"""
import numpy as np
import torch
from pathlib import Path


class ModelBasedAgent:
    """
    Model-Based RL Agent using:
    - Learned dynamics model
    - CEM planner for action selection
    - Optional online model retraining
    """

    def __init__(
        self,
        dynamics_model,
        planner,
        env,
        buffer=None,
        online_training=False,
        retrain_frequency=1000,
        retrain_epochs=10,
        batch_size=256
    ):
        """
        Args:
            dynamics_model: DynamicsModel instance
            planner: CEMPlanner instance
            env: Gymnasium environment
            buffer: ReplayBuffer for online data collection
            online_training: Whether to retrain dynamics model online
            retrain_frequency: Retrain every N steps
            retrain_epochs: Number of epochs for each retrain
            batch_size: Batch size for retraining
        """
        self.dynamics_model = dynamics_model
        self.planner = planner
        self.env = env
        self.buffer = buffer
        self.online_training = online_training
        self.retrain_frequency = retrain_frequency
        self.retrain_epochs = retrain_epochs
        self.batch_size = batch_size

        self.total_steps = 0
        self.episode_rewards = []
        self.episode_lengths = []

    def select_action(self, state, deterministic=True, verbose=False):
        """
        Select action using CEM planning

        Args:
            state: Current state
            deterministic: Whether to use deterministic planning
            verbose: Print planning info

        Returns:
            action: Selected action
        """
        action, planning_info = self.planner.plan(state, verbose=verbose)
        return action

    def train_episode(self, max_steps=200, verbose=False):
        """
        Run one episode with model-based control

        Args:
            max_steps: Maximum steps per episode
            verbose: Print episode info

        Returns:
            episode_stats: Dictionary with episode statistics
        """
        state, _ = self.env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        while not done and episode_length < max_steps:
            # Select action using planner
            action = self.select_action(state, verbose=False)

            # Take step in environment
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated

            # Store transition if buffer available
            if self.buffer is not None:
                self.buffer.add(state, action, next_state, reward, done)

            episode_reward += reward
            episode_length += 1
            self.total_steps += 1

            # Online retraining
            if (self.online_training and
                self.buffer is not None and
                len(self.buffer) >= self.batch_size and
                self.total_steps % self.retrain_frequency == 0):

                if verbose:
                    print(f"\n[Step {self.total_steps}] Retraining dynamics model...")

                retrain_loss = self._retrain_dynamics_model()

                if verbose:
                    print(f"  Retrain loss: {retrain_loss:.6f}")

            state = next_state

        self.episode_rewards.append(episode_reward)
        self.episode_lengths.append(episode_length)

        episode_stats = {
            'reward': episode_reward,
            'length': episode_length,
            'total_steps': self.total_steps
        }

        return episode_stats

    def _retrain_dynamics_model(self):
        """
        Retrain dynamics model on collected data

        Returns:
            avg_loss: Average training loss
        """
        # Get all data from buffer
        all_data = self.buffer.get_all()

        # Sample batches and train
        losses = []
        num_samples = len(self.buffer)
        num_batches = num_samples // self.batch_size

        for epoch in range(self.retrain_epochs):
            # Shuffle data
            indices = np.random.permutation(num_samples)

            for i in range(num_batches):
                start_idx = i * self.batch_size
                end_idx = start_idx + self.batch_size

                batch_indices = indices[start_idx:end_idx]

                batch_states = all_data['states'][batch_indices]
                batch_actions = all_data['actions'][batch_indices]
                batch_next_states = all_data['next_states'][batch_indices]

                loss = self.dynamics_model.train_step(
                    batch_states,
                    batch_actions,
                    batch_next_states
                )
                losses.append(loss)

        return np.mean(losses)

    def evaluate(self, num_episodes=10, max_steps=200, deterministic=True, render=False):
        """
        Evaluate agent performance

        Args:
            num_episodes: Number of evaluation episodes
            max_steps: Max steps per episode
            deterministic: Use deterministic policy
            render: Render environment

        Returns:
            eval_stats: Dictionary with evaluation statistics
        """
        eval_rewards = []
        eval_lengths = []

        for episode in range(num_episodes):
            state, _ = self.env.reset()
            episode_reward = 0
            episode_length = 0
            done = False

            while not done and episode_length < max_steps:
                if render:
                    self.env.render()

                # Select action
                action = self.select_action(state, deterministic=deterministic)

                # Take step
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                episode_reward += reward
                episode_length += 1
                state = next_state

            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)

        eval_stats = {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'min_reward': np.min(eval_rewards),
            'max_reward': np.max(eval_rewards),
            'mean_length': np.mean(eval_lengths),
            'rewards': eval_rewards
        }

        return eval_stats

    def save(self, filepath):
        """
        Save agent (dynamics model + training stats)

        Args:
            filepath: Path to save agent
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Save dynamics model
        model_path = filepath.parent / f"{filepath.stem}_dynamics.pt"
        self.dynamics_model.save(model_path)

        # Save training stats
        stats = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'total_steps': self.total_steps
        }
        np.savez(filepath, **stats)

    def load(self, filepath):
        """
        Load agent

        Args:
            filepath: Path to load agent from
        """
        filepath = Path(filepath)

        # Load dynamics model
        model_path = filepath.parent / f"{filepath.stem}_dynamics.pt"
        self.dynamics_model.load(model_path)

        # Load stats
        data = np.load(filepath)
        self.episode_rewards = data['episode_rewards'].tolist()
        self.episode_lengths = data['episode_lengths'].tolist()
        self.total_steps = int(data['total_steps'])

    def get_statistics(self):
        """
        Get training statistics

        Returns:
            stats: Dictionary with statistics
        """
        if not self.episode_rewards:
            return None

        # Last 100 episodes stats
        recent_rewards = self.episode_rewards[-100:]

        stats = {
            'total_episodes': len(self.episode_rewards),
            'total_steps': self.total_steps,
            'mean_reward_recent': np.mean(recent_rewards),
            'std_reward_recent': np.std(recent_rewards),
            'mean_reward_all': np.mean(self.episode_rewards),
            'best_reward': np.max(self.episode_rewards),
            'worst_reward': np.min(self.episode_rewards),
            'mean_episode_length': np.mean(self.episode_lengths)
        }

        return stats


class RandomAgent:
    """
    Random agent baseline - just samples random actions
    Useful for sanity checking and data collection
    """

    def __init__(self, env):
        """
        Args:
            env: Gymnasium environment
        """
        self.env = env
        self.episode_rewards = []

    def select_action(self, state, deterministic=False):
        """Sample random action"""
        return self.env.action_space.sample()

    def evaluate(self, num_episodes=10, max_steps=200):
        """Evaluate random agent"""
        eval_rewards = []

        for _ in range(num_episodes):
            state, _ = self.env.reset()
            episode_reward = 0
            done = False
            steps = 0

            while not done and steps < max_steps:
                action = self.select_action(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                episode_reward += reward
                steps += 1
                state = next_state

            eval_rewards.append(episode_reward)

        return {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'rewards': eval_rewards
        }
