"""
Proximal Policy Optimization (PPO) Agent
Model-free baseline for comparison
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

from ..models.ppo_network import PPONetwork, compute_gae, normalize_advantages


class PPOAgent:
    """
    PPO agent for continuous action spaces
    """

    def __init__(
        self,
        env,
        state_dim,
        action_dim,
        actor_hidden_sizes=[256, 256],
        critic_hidden_sizes=[256, 256],
        activation='tanh',
        actor_lr=0.0003,
        critic_lr=0.001,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_loss_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        normalize_advantage=True,
        device='cpu'
    ):
        """
        Args:
            env: Gymnasium environment
            state_dim: State dimension
            action_dim: Action dimension
            actor_hidden_sizes: Actor network hidden sizes
            critic_hidden_sizes: Critic network hidden sizes
            activation: Activation function
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            gamma: Discount factor
            gae_lambda: GAE lambda
            clip_epsilon: PPO clipping parameter
            value_loss_coef: Value loss coefficient
            entropy_coef: Entropy bonus coefficient
            max_grad_norm: Max gradient norm for clipping
            normalize_advantage: Whether to normalize advantages
            device: 'cpu' or 'cuda'
        """
        self.env = env
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.normalize_advantage = normalize_advantage
        self.device = device

        # Create network
        self.network = PPONetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            actor_hidden_sizes=actor_hidden_sizes,
            critic_hidden_sizes=critic_hidden_sizes,
            activation=activation
        ).to(device)

        # Optimizers (separate for actor and critic)
        self.actor_optimizer = optim.Adam(
            list(self.network.actor_base.parameters()) +
            list(self.network.actor_mean.parameters()) +
            [self.network.actor_log_std],
            lr=actor_lr
        )

        self.critic_optimizer = optim.Adam(
            self.network.critic.parameters(),
            lr=critic_lr
        )

        # Training stats
        self.episode_rewards = []
        self.episode_lengths = []
        self.total_steps = 0

        # Trajectory buffer
        self.reset_trajectory_buffer()

    def reset_trajectory_buffer(self):
        """Reset trajectory buffer"""
        self.buffer = {
            'states': [],
            'actions': [],
            'rewards': [],
            'dones': [],
            'values': [],
            'log_probs': []
        }

    def select_action(self, state, deterministic=False):
        """
        Select action using current policy

        Args:
            state: Current state
            deterministic: Use deterministic policy

        Returns:
            action: Selected action
        """
        self.network.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(self.device)
            action, log_prob, value = self.network.get_action(state_tensor, deterministic)

            action = action.cpu().numpy()[0]
            if log_prob is not None:
                log_prob = log_prob.cpu().numpy()[0]
            value = value.cpu().numpy()[0]

        return action, log_prob, value

    def collect_trajectory(self, max_steps=200):
        """
        Collect one trajectory

        Args:
            max_steps: Maximum steps per episode

        Returns:
            episode_reward, episode_length
        """
        state, _ = self.env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        while not done and episode_length < max_steps:
            # Select action
            action, log_prob, value = self.select_action(state, deterministic=False)

            # Take step
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated

            # Store transition
            self.buffer['states'].append(state)
            self.buffer['actions'].append(action)
            self.buffer['rewards'].append(reward)
            self.buffer['dones'].append(done)
            self.buffer['values'].append(value[0])
            self.buffer['log_probs'].append(log_prob[0])

            state = next_state
            episode_reward += reward
            episode_length += 1
            self.total_steps += 1

        return episode_reward, episode_length

    def compute_returns_and_advantages(self):
        """
        Compute returns and advantages using GAE

        Returns:
            advantages, returns
        """
        rewards = np.array(self.buffer['rewards'])
        values = np.array(self.buffer['values'])
        dones = np.array(self.buffer['dones'])

        advantages, returns = compute_gae(
            rewards, values, dones,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda
        )

        # Normalize advantages
        if self.normalize_advantage:
            advantages = normalize_advantages(advantages)

        return advantages, returns

    def update(self, batch_size=64, num_epochs=10):
        """
        Update policy using PPO

        Args:
            batch_size: Batch size for updates
            num_epochs: Number of epochs per update

        Returns:
            update_stats: Dictionary with update statistics
        """
        # Convert buffer to numpy arrays
        states = np.array(self.buffer['states'])
        actions = np.array(self.buffer['actions'])
        old_log_probs = np.array(self.buffer['log_probs'])

        # Compute returns and advantages
        advantages, returns = self.compute_returns_and_advantages()

        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)

        # Training stats
        policy_losses = []
        value_losses = []
        entropy_losses = []
        total_losses = []

        # PPO update
        self.network.train()

        num_samples = len(states)
        indices = np.arange(num_samples)

        for epoch in range(num_epochs):
            # Shuffle data
            np.random.shuffle(indices)

            for start in range(0, num_samples, batch_size):
                end = min(start + batch_size, num_samples)
                batch_indices = indices[start:end]

                # Get batch
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # Evaluate actions
                log_probs, values, entropy = self.network.evaluate_actions(
                    batch_states, batch_actions
                )

                # Ratio for PPO
                ratio = torch.exp(log_probs - batch_old_log_probs)

                # Surrogate loss
                surr1 = ratio * batch_advantages.unsqueeze(1)
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages.unsqueeze(1)
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.MSELoss()(values, batch_returns.unsqueeze(1))

                # Entropy loss (for exploration)
                entropy_loss = -entropy.mean()

                # Total loss
                total_loss = (
                    policy_loss +
                    self.value_loss_coef * value_loss +
                    self.entropy_coef * entropy_loss
                )

                # Update actor
                self.actor_optimizer.zero_grad()
                policy_loss.backward(retain_graph=True)
                nn.utils.clip_grad_norm_(
                    list(self.network.actor_base.parameters()) +
                    list(self.network.actor_mean.parameters()) +
                    [self.network.actor_log_std],
                    self.max_grad_norm
                )
                self.actor_optimizer.step()

                # Update critic
                self.critic_optimizer.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.network.critic.parameters(),
                    self.max_grad_norm
                )
                self.critic_optimizer.step()

                # Record losses
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy_loss.item())
                total_losses.append(total_loss.item())

        # Reset buffer
        self.reset_trajectory_buffer()

        update_stats = {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy_loss': np.mean(entropy_losses),
            'total_loss': np.mean(total_losses)
        }

        return update_stats

    def train(self, num_episodes, max_steps=200, update_frequency=2048,
              batch_size=64, num_epochs=10, eval_frequency=10, eval_episodes=10):
        """
        Train PPO agent

        Args:
            num_episodes: Number of training episodes
            max_steps: Max steps per episode
            update_frequency: Update after this many steps
            batch_size: Batch size for PPO update
            num_epochs: Number of epochs per update
            eval_frequency: Evaluate every N episodes
            eval_episodes: Number of evaluation episodes

        Returns:
            training_stats: Training statistics
        """
        steps_since_update = 0
        eval_rewards = []
        eval_steps = []

        for episode in range(num_episodes):
            # Collect trajectory
            episode_reward, episode_length = self.collect_trajectory(max_steps)

            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            steps_since_update += episode_length

            # Update policy
            if steps_since_update >= update_frequency:
                update_stats = self.update(batch_size, num_epochs)
                steps_since_update = 0

            # Evaluation
            if (episode + 1) % eval_frequency == 0:
                eval_stats = self.evaluate(num_episodes=eval_episodes, max_steps=max_steps)
                eval_rewards.append(eval_stats['mean_reward'])
                eval_steps.append(episode + 1)

        training_stats = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'eval_rewards': eval_rewards,
            'eval_steps': eval_steps
        }

        return training_stats

    def evaluate(self, num_episodes=10, max_steps=200, deterministic=True, render=False):
        """Evaluate agent"""
        eval_rewards = []
        eval_lengths = []

        for _ in range(num_episodes):
            state, _ = self.env.reset()
            episode_reward = 0
            episode_length = 0
            done = False

            while not done and episode_length < max_steps:
                if render:
                    self.env.render()

                action, _, _ = self.select_action(state, deterministic=deterministic)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                episode_reward += reward
                episode_length += 1
                state = next_state

            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)

        return {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'min_reward': np.min(eval_rewards),
            'max_reward': np.max(eval_rewards),
            'mean_length': np.mean(eval_lengths),
            'rewards': eval_rewards
        }

    def save(self, filepath):
        """Save agent"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'total_steps': self.total_steps
        }, filepath)

    def load(self, filepath):
        """Load agent"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        self.episode_rewards = checkpoint.get('episode_rewards', [])
        self.episode_lengths = checkpoint.get('episode_lengths', [])
        self.total_steps = checkpoint.get('total_steps', 0)
