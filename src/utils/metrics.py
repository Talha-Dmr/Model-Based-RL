"""
Metrics computation for evaluating agents and models
"""
import numpy as np
from scipy import stats


def compute_metrics(episode_rewards, window_size=100):
    """
    Compute performance metrics from episode rewards

    Args:
        episode_rewards: List or array of episode rewards
        window_size: Window size for recent performance

    Returns:
        metrics: Dictionary with computed metrics
    """
    episode_rewards = np.array(episode_rewards)

    # Recent performance (last window_size episodes)
    recent_rewards = episode_rewards[-window_size:]

    metrics = {
        # Overall
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'median_reward': np.median(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),

        # Recent performance
        'mean_reward_recent': np.mean(recent_rewards),
        'std_reward_recent': np.std(recent_rewards),
        'median_reward_recent': np.median(recent_rewards),

        # Learning progress
        'total_episodes': len(episode_rewards),
        'best_reward': np.max(episode_rewards),
        'best_episode': int(np.argmax(episode_rewards)),

        # Stability
        'iqr': stats.iqr(episode_rewards),  # Interquartile range
        'cv': np.std(episode_rewards) / (np.abs(np.mean(episode_rewards)) + 1e-8),  # Coefficient of variation
    }

    return metrics


def evaluate_agent(agent, env, num_episodes=100, max_steps=200, deterministic=True, verbose=False):
    """
    Evaluate an agent on the environment

    Args:
        agent: Agent with select_action method
        env: Gymnasium environment
        num_episodes: Number of evaluation episodes
        max_steps: Maximum steps per episode
        deterministic: Use deterministic policy
        verbose: Print progress

    Returns:
        eval_metrics: Dictionary with evaluation metrics
    """
    eval_rewards = []
    eval_lengths = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        while not done and episode_length < max_steps:
            # Select action
            if hasattr(agent, 'select_action'):
                if hasattr(agent, 'network'):  # PPO-style agent
                    action, _, _ = agent.select_action(state, deterministic=deterministic)
                else:  # Model-based agent
                    action = agent.select_action(state, deterministic=deterministic)
            else:
                raise ValueError("Agent must have select_action method")

            # Take step
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            episode_length += 1
            state = next_state

        eval_rewards.append(episode_reward)
        eval_lengths.append(episode_length)

        if verbose and (episode + 1) % 10 == 0:
            print(f"Eval Episode {episode+1}/{num_episodes}: Reward = {episode_reward:.2f}")

    eval_metrics = {
        'mean_reward': np.mean(eval_rewards),
        'std_reward': np.std(eval_rewards),
        'median_reward': np.median(eval_rewards),
        'min_reward': np.min(eval_rewards),
        'max_reward': np.max(eval_rewards),
        'mean_length': np.mean(eval_lengths),
        'std_length': np.std(eval_lengths),
        'rewards': eval_rewards,
        'lengths': eval_lengths
    }

    return eval_metrics


def compute_sample_efficiency(episode_rewards, threshold=-200, window_size=10):
    """
    Compute sample efficiency: episodes needed to reach performance threshold

    Args:
        episode_rewards: Array of episode rewards
        threshold: Performance threshold
        window_size: Window for moving average

    Returns:
        episodes_to_threshold: Episodes needed (or None if not reached)
        success: Whether threshold was reached
    """
    if len(episode_rewards) < window_size:
        return None, False

    # Compute moving average
    moving_avg = np.convolve(episode_rewards, np.ones(window_size)/window_size, mode='valid')

    # Find first episode where moving average exceeds threshold
    indices = np.where(moving_avg >= threshold)[0]

    if len(indices) > 0:
        episodes_to_threshold = indices[0] + window_size
        success = True
    else:
        episodes_to_threshold = None
        success = False

    return episodes_to_threshold, success


def compute_dynamics_model_error(dynamics_model, states, actions, next_states):
    """
    Compute prediction error for dynamics model

    Args:
        dynamics_model: DynamicsModel instance
        states: Array of states (N, state_dim)
        actions: Array of actions (N, action_dim)
        next_states: Array of true next states (N, state_dim)

    Returns:
        error_metrics: Dictionary with error metrics
    """
    # Predict next states
    predicted_next_states = dynamics_model.predict(states, actions, numpy_output=True)

    # Compute errors
    errors = np.abs(next_states - predicted_next_states)

    error_metrics = {
        'mae': np.mean(errors),  # Mean absolute error
        'mse': np.mean(errors ** 2),  # Mean squared error
        'rmse': np.sqrt(np.mean(errors ** 2)),  # Root mean squared error
        'max_error': np.max(errors),
        'per_dimension_mae': np.mean(errors, axis=0),  # MAE per state dimension
        'per_dimension_std': np.std(errors, axis=0)  # Std per state dimension
    }

    return error_metrics


def compute_multistep_prediction_error(
    dynamics_model,
    initial_states,
    action_sequences,
    true_trajectories,
    max_horizon=20
):
    """
    Compute prediction error over multiple time steps

    Args:
        dynamics_model: DynamicsModel instance
        initial_states: Starting states (N, state_dim)
        action_sequences: Action sequences (N, T, action_dim)
        true_trajectories: True state trajectories (N, T+1, state_dim)
        max_horizon: Maximum prediction horizon

    Returns:
        horizon_errors: Array of errors per horizon (max_horizon,)
    """
    num_samples = len(initial_states)
    horizon = min(max_horizon, action_sequences.shape[1])

    horizon_errors = []

    for h in range(1, horizon + 1):
        errors = []

        for i in range(num_samples):
            # Predict h steps
            predicted_states = dynamics_model.predict_n_steps(
                initial_states[i],
                action_sequences[i, :h],
                numpy_output=True
            )

            # Compare with true trajectory
            true_state = true_trajectories[i, h]
            predicted_state = predicted_states[-1]

            error = np.mean(np.abs(true_state - predicted_state))
            errors.append(error)

        horizon_errors.append(np.mean(errors))

    return np.array(horizon_errors)


def compare_agents(results_dict, metric='mean_reward'):
    """
    Compare multiple agents based on a metric

    Args:
        results_dict: Dict of {agent_name: metrics_dict}
        metric: Metric to compare

    Returns:
        comparison: Sorted list of (agent_name, metric_value)
    """
    comparison = []

    for name, metrics in results_dict.items():
        if metric in metrics:
            comparison.append((name, metrics[metric]))

    # Sort by metric (descending)
    comparison.sort(key=lambda x: x[1], reverse=True)

    return comparison


def statistical_significance_test(rewards1, rewards2, alpha=0.05):
    """
    Perform statistical significance test between two sets of rewards

    Args:
        rewards1: Rewards from agent 1
        rewards2: Rewards from agent 2
        alpha: Significance level

    Returns:
        result: Dictionary with test results
    """
    # Welch's t-test (doesn't assume equal variance)
    t_stat, p_value = stats.ttest_ind(rewards1, rewards2, equal_var=False)

    result = {
        't_statistic': t_stat,
        'p_value': p_value,
        'significant': p_value < alpha,
        'alpha': alpha,
        'mean_diff': np.mean(rewards1) - np.mean(rewards2),
        'effect_size': (np.mean(rewards1) - np.mean(rewards2)) / np.sqrt(
            (np.std(rewards1)**2 + np.std(rewards2)**2) / 2
        )  # Cohen's d
    }

    return result


def compute_learning_curve_auc(episode_rewards, normalize=True):
    """
    Compute area under learning curve (AUC)
    Higher AUC = better cumulative performance

    Args:
        episode_rewards: Array of episode rewards
        normalize: Whether to normalize by number of episodes

    Returns:
        auc: Area under curve
    """
    auc = np.sum(episode_rewards)

    if normalize:
        auc = auc / len(episode_rewards)

    return auc


def compute_convergence_rate(episode_rewards, window_size=50, threshold=0.01):
    """
    Estimate convergence rate - when performance stabilizes

    Args:
        episode_rewards: Array of episode rewards
        window_size: Window for computing variance
        threshold: Variance threshold for convergence

    Returns:
        convergence_episode: Episode where agent converged (or None)
        converged: Whether agent converged
    """
    if len(episode_rewards) < window_size * 2:
        return None, False

    for i in range(window_size, len(episode_rewards) - window_size):
        window = episode_rewards[i:i+window_size]
        variance = np.var(window)

        if variance < threshold:
            return i, True

    return None, False


def print_metrics_summary(metrics, agent_name="Agent"):
    """
    Pretty print metrics summary

    Args:
        metrics: Metrics dictionary
        agent_name: Name of agent
    """
    print(f"\n{'='*60}")
    print(f"{agent_name} Performance Summary")
    print(f"{'='*60}")

    print(f"\nOverall Performance:")
    print(f"  Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"  Median Reward: {metrics['median_reward']:.2f}")
    print(f"  Min/Max: {metrics['min_reward']:.2f} / {metrics['max_reward']:.2f}")

    if 'mean_reward_recent' in metrics:
        print(f"\nRecent Performance (last 100 episodes):")
        print(f"  Mean Reward: {metrics['mean_reward_recent']:.2f} ± {metrics['std_reward_recent']:.2f}")

    if 'total_episodes' in metrics:
        print(f"\nTraining Progress:")
        print(f"  Total Episodes: {metrics['total_episodes']}")
        print(f"  Best Reward: {metrics['best_reward']:.2f} (Episode {metrics['best_episode']})")

    print(f"\nStability:")
    print(f"  IQR: {metrics['iqr']:.2f}")
    print(f"  Coefficient of Variation: {metrics['cv']:.4f}")

    print(f"{'='*60}\n")
