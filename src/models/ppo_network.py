"""
PPO Actor-Critic Network
Continuous action space (Pendulum)
"""
import torch
import torch.nn as nn
import numpy as np
from torch.distributions import Normal


class PPONetwork(nn.Module):
    """
    Actor-Critic network for PPO
    - Actor: outputs mean and log_std for Gaussian policy
    - Critic: outputs state value V(s)
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        actor_hidden_sizes=[256, 256],
        critic_hidden_sizes=[256, 256],
        activation='tanh',
        log_std_init=0.0,
        log_std_min=-20,
        log_std_max=2
    ):
        """
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            actor_hidden_sizes: Hidden layer sizes for actor
            critic_hidden_sizes: Hidden layer sizes for critic
            activation: Activation function
            log_std_init: Initial log std for action distribution
            log_std_min: Minimum log std (for numerical stability)
            log_std_max: Maximum log std
        """
        super(PPONetwork, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # Activation function
        if activation == 'tanh':
            act_fn = nn.Tanh
        elif activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'elu':
            act_fn = nn.ELU
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Actor network (policy)
        actor_layers = []
        input_dim = state_dim
        for hidden_size in actor_hidden_sizes:
            actor_layers.append(nn.Linear(input_dim, hidden_size))
            actor_layers.append(act_fn())
            input_dim = hidden_size

        self.actor_base = nn.Sequential(*actor_layers)

        # Actor output: mean of action distribution
        self.actor_mean = nn.Linear(input_dim, action_dim)

        # Learnable log std (independent of state)
        self.actor_log_std = nn.Parameter(
            torch.ones(action_dim) * log_std_init
        )

        # Critic network (value function)
        critic_layers = []
        input_dim = state_dim
        for hidden_size in critic_hidden_sizes:
            critic_layers.append(nn.Linear(input_dim, hidden_size))
            critic_layers.append(act_fn())
            input_dim = hidden_size

        critic_layers.append(nn.Linear(input_dim, 1))
        self.critic = nn.Sequential(*critic_layers)

    def forward(self, state):
        """
        Forward pass (not used directly, use get_action or get_value)

        Args:
            state: State tensor

        Returns:
            action_mean, log_std, value
        """
        # Actor
        actor_features = self.actor_base(state)
        action_mean = self.actor_mean(actor_features)
        log_std = torch.clamp(self.actor_log_std, self.log_std_min, self.log_std_max)

        # Critic
        value = self.critic(state)

        return action_mean, log_std, value

    def get_action(self, state, deterministic=False):
        """
        Sample action from policy

        Args:
            state: State (numpy array or tensor)
            deterministic: If True, return mean; else sample

        Returns:
            action, log_prob, value
        """
        # Convert to tensor if needed
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state)

        if state.dim() == 1:
            state = state.unsqueeze(0)

        action_mean, log_std, value = self.forward(state)

        if deterministic:
            action = action_mean
            log_prob = None
        else:
            # Sample from Gaussian
            std = torch.exp(log_std)
            dist = Normal(action_mean, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)

        return action, log_prob, value

    def get_value(self, state):
        """
        Get state value V(s)

        Args:
            state: State tensor

        Returns:
            value: State value
        """
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state)

        if state.dim() == 1:
            state = state.unsqueeze(0)

        value = self.critic(state)
        return value

    def evaluate_actions(self, states, actions):
        """
        Evaluate actions (for PPO update)

        Args:
            states: Batch of states
            actions: Batch of actions

        Returns:
            log_probs, values, entropy
        """
        action_mean, log_std, values = self.forward(states)

        std = torch.exp(log_std)
        dist = Normal(action_mean, std)

        log_probs = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)

        return log_probs, values, entropy

    def get_num_parameters(self):
        """Return total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95):
    """
    Compute Generalized Advantage Estimation (GAE)

    Args:
        rewards: Array of rewards (T,)
        values: Array of value estimates (T,)
        dones: Array of done flags (T,)
        gamma: Discount factor
        gae_lambda: GAE lambda parameter

    Returns:
        advantages: GAE advantages (T,)
        returns: Discounted returns (T,)
    """
    advantages = np.zeros_like(rewards)
    last_advantage = 0

    # Compute advantages backwards
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0
        else:
            next_value = values[t + 1]

        # TD error
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]

        # GAE
        advantages[t] = delta + gamma * gae_lambda * (1 - dones[t]) * last_advantage
        last_advantage = advantages[t]

    # Returns = advantages + values
    returns = advantages + values

    return advantages, returns


def normalize_advantages(advantages):
    """
    Normalize advantages to have mean 0 and std 1

    Args:
        advantages: Advantage estimates

    Returns:
        normalized_advantages
    """
    return (advantages - advantages.mean()) / (advantages.std() + 1e-8)
