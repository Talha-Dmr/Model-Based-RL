"""
Data Collection for Dynamics Model Training
Collects (s, a, s', r, done) transitions using random or policy-based exploration
"""
import numpy as np
from tqdm import tqdm


class DataCollector:
    """
    Collect transition data from the environment
    """

    def __init__(self, env, buffer):
        """
        Args:
            env: Gymnasium environment
            buffer: ReplayBuffer instance to store transitions
        """
        self.env = env
        self.buffer = buffer

    def collect_random_episodes(self, num_episodes, verbose=True):
        """
        Collect data using random actions

        Args:
            num_episodes: Number of episodes to collect
            verbose: Whether to show progress bar

        Returns:
            Dictionary with collection statistics
        """
        total_steps = 0
        total_reward = 0
        episode_rewards = []

        iterator = range(num_episodes)
        if verbose:
            iterator = tqdm(iterator, desc="Collecting random data")

        for episode in iterator:
            state, _ = self.env.reset()
            episode_reward = 0
            done = False
            steps = 0

            while not done:
                # Sample random action from action space
                action = self.env.action_space.sample()

                # Take step
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                # Store transition
                self.buffer.add(state, action, next_state, reward, done)

                state = next_state
                episode_reward += reward
                steps += 1

            total_steps += steps
            total_reward += episode_reward
            episode_rewards.append(episode_reward)

            if verbose and episode % 10 == 0:
                avg_reward = np.mean(episode_rewards[-10:])
                iterator.set_postfix({'avg_reward': f'{avg_reward:.2f}', 'buffer_size': len(self.buffer)})

        stats = {
            'num_episodes': num_episodes,
            'total_steps': total_steps,
            'avg_steps_per_episode': total_steps / num_episodes,
            'total_reward': total_reward,
            'avg_reward_per_episode': total_reward / num_episodes,
            'episode_rewards': episode_rewards,
            'buffer_size': len(self.buffer)
        }

        return stats

    def collect_random_steps(self, num_steps, verbose=True):
        """
        Collect a fixed number of steps using random actions

        Args:
            num_steps: Number of steps to collect
            verbose: Whether to show progress bar

        Returns:
            Dictionary with collection statistics
        """
        steps = 0
        episode_count = 0
        episode_rewards = []
        episode_reward = 0

        state, _ = self.env.reset()

        if verbose:
            pbar = tqdm(total=num_steps, desc="Collecting random steps")

        while steps < num_steps:
            # Sample random action
            action = self.env.action_space.sample()

            # Take step
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated

            # Store transition
            self.buffer.add(state, action, next_state, reward, done)

            episode_reward += reward
            steps += 1

            if verbose:
                pbar.update(1)

            if done:
                episode_rewards.append(episode_reward)
                episode_count += 1
                episode_reward = 0
                state, _ = self.env.reset()
            else:
                state = next_state

        if verbose:
            pbar.close()

        stats = {
            'num_steps': num_steps,
            'num_episodes': episode_count,
            'avg_steps_per_episode': num_steps / max(episode_count, 1),
            'avg_reward_per_episode': np.mean(episode_rewards) if episode_rewards else 0,
            'episode_rewards': episode_rewards,
            'buffer_size': len(self.buffer)
        }

        return stats

    def collect_with_policy(self, policy, num_episodes, deterministic=False, verbose=True):
        """
        Collect data using a given policy

        Args:
            policy: Policy function that takes state and returns action
                    Should have signature: policy(state) -> action
            num_episodes: Number of episodes to collect
            deterministic: Whether to use deterministic policy
            verbose: Whether to show progress bar

        Returns:
            Dictionary with collection statistics
        """
        total_steps = 0
        total_reward = 0
        episode_rewards = []

        iterator = range(num_episodes)
        if verbose:
            iterator = tqdm(iterator, desc="Collecting policy data")

        for episode in iterator:
            state, _ = self.env.reset()
            episode_reward = 0
            done = False
            steps = 0

            while not done:
                # Get action from policy
                action = policy(state, deterministic=deterministic)

                # Ensure action is properly shaped
                if isinstance(action, (int, float)):
                    action = np.array([action])

                # Take step
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                # Store transition
                self.buffer.add(state, action, next_state, reward, done)

                state = next_state
                episode_reward += reward
                steps += 1

            total_steps += steps
            total_reward += episode_reward
            episode_rewards.append(episode_reward)

            if verbose and episode % 10 == 0:
                avg_reward = np.mean(episode_rewards[-10:])
                iterator.set_postfix({'avg_reward': f'{avg_reward:.2f}', 'buffer_size': len(self.buffer)})

        stats = {
            'num_episodes': num_episodes,
            'total_steps': total_steps,
            'avg_steps_per_episode': total_steps / num_episodes,
            'total_reward': total_reward,
            'avg_reward_per_episode': total_reward / num_episodes,
            'episode_rewards': episode_rewards,
            'buffer_size': len(self.buffer)
        }

        return stats

    def collect_single_episode(self, policy=None, render=False):
        """
        Collect a single episode for visualization

        Args:
            policy: Optional policy function (if None, uses random actions)
            render: Whether to render the environment

        Returns:
            Dictionary with episode data
        """
        state, _ = self.env.reset()
        states = [state]
        actions = []
        rewards = []
        done = False

        while not done:
            if render:
                self.env.render()

            # Get action
            if policy is None:
                action = self.env.action_space.sample()
            else:
                action = policy(state, deterministic=True)
                if isinstance(action, (int, float)):
                    action = np.array([action])

            # Take step
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated

            # Store
            actions.append(action)
            rewards.append(reward)
            states.append(next_state)

            state = next_state

        episode = {
            'states': np.array(states[:-1]),  # Exclude final state
            'actions': np.array(actions),
            'next_states': np.array(states[1:]),
            'rewards': np.array(rewards),
            'total_reward': sum(rewards),
            'length': len(rewards)
        }

        return episode
