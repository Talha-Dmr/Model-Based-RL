"""
Cross-Entropy Method (CEM) Planner
Samples action sequences, evaluates them using the dynamics model,
and iteratively refines the distribution to find optimal actions
"""
import numpy as np
import torch


class CEMPlanner:
    """
    CEM-based planning using learned dynamics model

    Algorithm:
    1. Sample N action sequences from Gaussian distribution
    2. Rollout each sequence using dynamics model
    3. Evaluate cumulative reward for each sequence
    4. Select top K elite sequences
    5. Update distribution (mean, std) based on elites
    6. Repeat for I iterations
    7. Return first action from best sequence
    """

    def __init__(
        self,
        dynamics_model,
        action_dim,
        action_low,
        action_high,
        horizon=10,
        num_iterations=5,
        num_samples=500,
        num_elite=50,
        initial_std=1.0,
        min_std=0.1,
        alpha=0.25,
        gamma=0.99,
        add_exploration_noise=False,
        exploration_noise_std=0.1
    ):
        """
        Args:
            dynamics_model: Trained DynamicsModel instance
            action_dim: Dimension of action space
            action_low: Lower bound of actions
            action_high: Upper bound of actions
            horizon: Planning horizon (number of steps to plan ahead)
            num_iterations: Number of CEM iterations
            num_samples: Number of action sequences to sample per iteration
            num_elite: Number of elite samples to use for updating distribution
            initial_std: Initial standard deviation for sampling
            min_std: Minimum standard deviation (prevents collapse)
            alpha: Smoothing factor for updating mean/std (0=no smoothing, 1=full smoothing)
            gamma: Discount factor for rewards
            add_exploration_noise: Whether to add exploration noise
            exploration_noise_std: Std of exploration noise
        """
        self.dynamics_model = dynamics_model
        self.action_dim = action_dim
        self.action_low = action_low
        self.action_high = action_high
        self.horizon = horizon
        self.num_iterations = num_iterations
        self.num_samples = num_samples
        self.num_elite = num_elite
        self.initial_std = initial_std
        self.min_std = min_std
        self.alpha = alpha
        self.gamma = gamma
        self.add_exploration_noise = add_exploration_noise
        self.exploration_noise_std = exploration_noise_std

        # Initialize distribution
        self.mean = None
        self.std = None

    def reset_distribution(self):
        """Reset action distribution to uniform"""
        self.mean = np.zeros((self.horizon, self.action_dim))
        self.std = np.ones((self.horizon, self.action_dim)) * self.initial_std

    def plan(self, initial_state, reward_fn=None, verbose=False):
        """
        Plan optimal action sequence using CEM

        Args:
            initial_state: Current state to plan from
            reward_fn: Reward function r(s, a). If None, uses Pendulum reward.
            verbose: Whether to print planning progress

        Returns:
            best_action: First action from best sequence
            planning_info: Dictionary with planning statistics
        """
        # Reset distribution
        self.reset_distribution()

        # Convert initial state to numpy if needed
        if isinstance(initial_state, torch.Tensor):
            initial_state = initial_state.cpu().numpy()

        best_reward = -np.inf
        best_sequence = None

        for iteration in range(self.num_iterations):
            # Sample action sequences from current distribution
            action_sequences = self._sample_sequences()

            # Evaluate each sequence
            rewards = self._evaluate_sequences(initial_state, action_sequences, reward_fn)

            # Get elite samples
            elite_indices = np.argsort(rewards)[-self.num_elite:]
            elite_sequences = action_sequences[elite_indices]
            elite_rewards = rewards[elite_indices]

            # Update best sequence
            if elite_rewards[-1] > best_reward:
                best_reward = elite_rewards[-1]
                best_sequence = elite_sequences[-1]

            # Update distribution based on elites
            new_mean = np.mean(elite_sequences, axis=0)
            new_std = np.std(elite_sequences, axis=0)

            # Smooth update (optional)
            self.mean = self.alpha * self.mean + (1 - self.alpha) * new_mean
            self.std = self.alpha * self.std + (1 - self.alpha) * new_std

            # Prevent std collapse
            self.std = np.maximum(self.std, self.min_std)

            if verbose:
                print(f"CEM Iter {iteration+1}/{self.num_iterations}: "
                      f"Avg Elite Reward: {np.mean(elite_rewards):.2f}, "
                      f"Best Reward: {best_reward:.2f}")

        # Get first action from best sequence
        best_action = best_sequence[0]

        # Add exploration noise if enabled
        if self.add_exploration_noise:
            noise = np.random.normal(0, self.exploration_noise_std, size=best_action.shape)
            best_action = best_action + noise

        # Clip to action bounds
        best_action = np.clip(best_action, self.action_low, self.action_high)

        planning_info = {
            'best_reward': best_reward,
            'best_sequence': best_sequence,
            'final_mean': self.mean.copy(),
            'final_std': self.std.copy()
        }

        return best_action, planning_info

    def _sample_sequences(self):
        """
        Sample action sequences from current distribution

        Returns:
            action_sequences: (num_samples, horizon, action_dim)
        """
        sequences = []
        for _ in range(self.num_samples):
            sequence = []
            for t in range(self.horizon):
                action = np.random.normal(self.mean[t], self.std[t])
                # Clip to action bounds
                action = np.clip(action, self.action_low, self.action_high)
                sequence.append(action)
            sequences.append(sequence)

        return np.array(sequences)

    def _evaluate_sequences(self, initial_state, action_sequences, reward_fn):
        """
        Evaluate action sequences using dynamics model

        Args:
            initial_state: Starting state
            action_sequences: (num_samples, horizon, action_dim)
            reward_fn: Reward function

        Returns:
            rewards: (num_samples,) cumulative discounted rewards
        """
        num_sequences = len(action_sequences)
        cumulative_rewards = np.zeros(num_sequences)

        # Use default Pendulum reward if not provided
        if reward_fn is None:
            reward_fn = self._pendulum_reward

        # Evaluate each sequence
        for i, action_sequence in enumerate(action_sequences):
            state = initial_state.copy()
            total_reward = 0.0

            for t, action in enumerate(action_sequence):
                # Get reward for current state-action
                reward = reward_fn(state, action)
                total_reward += (self.gamma ** t) * reward

                # Predict next state using dynamics model
                state = self.dynamics_model.predict(state, action, numpy_output=True)

            cumulative_rewards[i] = total_reward

        return cumulative_rewards

    def _pendulum_reward(self, state, action):
        """
        Pendulum-v1 reward function
        Penalizes angle from vertical and angular velocity

        State: [cos(theta), sin(theta), theta_dot]
        Action: [torque]

        Reward: -(theta^2 + 0.1*theta_dot^2 + 0.001*action^2)
        """
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]

        # Reconstruct angle from cos and sin
        theta = np.arctan2(sin_theta, cos_theta)

        # Pendulum reward formula
        reward = -(theta**2 + 0.1 * theta_dot**2 + 0.001 * action[0]**2)

        return reward

    def set_horizon(self, horizon):
        """Update planning horizon"""
        self.horizon = horizon
        self.reset_distribution()

    def get_config(self):
        """Get planner configuration"""
        return {
            'horizon': self.horizon,
            'num_iterations': self.num_iterations,
            'num_samples': self.num_samples,
            'num_elite': self.num_elite,
            'initial_std': self.initial_std,
            'min_std': self.min_std,
            'alpha': self.alpha,
            'gamma': self.gamma
        }


class RandomShootingPlanner:
    """
    Simpler alternative to CEM: Random Shooting
    Just samples random sequences and picks the best one (single iteration CEM)
    """

    def __init__(
        self,
        dynamics_model,
        action_dim,
        action_low,
        action_high,
        horizon=10,
        num_samples=1000,
        gamma=0.99
    ):
        """
        Args:
            dynamics_model: Trained DynamicsModel
            action_dim: Action dimension
            action_low: Action lower bound
            action_high: Action upper bound
            horizon: Planning horizon
            num_samples: Number of random sequences to try
            gamma: Discount factor
        """
        self.dynamics_model = dynamics_model
        self.action_dim = action_dim
        self.action_low = action_low
        self.action_high = action_high
        self.horizon = horizon
        self.num_samples = num_samples
        self.gamma = gamma

    def plan(self, initial_state, reward_fn=None):
        """
        Plan using random shooting

        Args:
            initial_state: Current state
            reward_fn: Reward function (uses Pendulum reward if None)

        Returns:
            best_action: First action from best sequence
        """
        if reward_fn is None:
            reward_fn = self._pendulum_reward

        best_reward = -np.inf
        best_sequence = None

        # Sample random sequences
        for _ in range(self.num_samples):
            sequence = []
            for _ in range(self.horizon):
                action = np.random.uniform(self.action_low, self.action_high, size=self.action_dim)
                sequence.append(action)

            # Evaluate sequence
            state = initial_state.copy()
            total_reward = 0.0

            for t, action in enumerate(sequence):
                reward = reward_fn(state, action)
                total_reward += (self.gamma ** t) * reward
                state = self.dynamics_model.predict(state, action, numpy_output=True)

            if total_reward > best_reward:
                best_reward = total_reward
                best_sequence = sequence

        return best_sequence[0], {'best_reward': best_reward}

    def _pendulum_reward(self, state, action):
        """Pendulum reward function"""
        cos_theta = state[0]
        sin_theta = state[1]
        theta_dot = state[2]
        theta = np.arctan2(sin_theta, cos_theta)
        reward = -(theta**2 + 0.1 * theta_dot**2 + 0.001 * action[0]**2)
        return reward
