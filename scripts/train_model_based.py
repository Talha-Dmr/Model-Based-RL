"""
Training script for Model-Based RL Agent
Uses trained dynamics model + CEM planner
"""
import sys
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environments import NormalizedPendulumEnv
from src.models import DynamicsModel
from src.planners import CEMPlanner
from src.agents import ModelBasedAgent
from src.data import ReplayBuffer


def train_model_based_agent(
    config_path='config/pendulum_config.yaml',
    dynamics_model_path='results/models/dynamics_model_best.pt'
):
    """
    Main training function for model-based agent

    Args:
        config_path: Path to configuration file
        dynamics_model_path: Path to trained dynamics model
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("MODEL-BASED RL AGENT TRAINING")
    print("=" * 60)

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create environment
    env = NormalizedPendulumEnv(
        normalize_states=config['environment']['normalize_states'],
        normalize_actions=config['environment']['normalize_actions']
    )
    print(f"Environment: {config['environment']['name']}")

    # Load trained dynamics model
    print("\n" + "-" * 60)
    print("Loading Dynamics Model")
    print("-" * 60)

    if not Path(dynamics_model_path).exists():
        print(f"ERROR: Dynamics model not found at {dynamics_model_path}")
        print("Please run train_dynamics.py first!")
        return

    dynamics_model = DynamicsModel(
        state_dim=config['environment']['state_dim'],
        action_dim=config['environment']['action_dim'],
        hidden_sizes=config['dynamics_model']['hidden_sizes'],
        activation=config['dynamics_model']['activation'],
        predict_delta=config['dynamics_model']['predict_delta'],
        learning_rate=config['dynamics_model']['learning_rate'],
        weight_decay=config['dynamics_model']['weight_decay'],
        device=device
    )

    dynamics_model.load(dynamics_model_path)
    print(f"Loaded dynamics model from: {dynamics_model_path}")
    print(f"Model parameters: {dynamics_model.get_num_parameters():,}")

    # Create CEM planner
    print("\n" + "-" * 60)
    print("Creating CEM Planner")
    print("-" * 60)

    action_low, action_high = env.get_action_bounds()

    planner = CEMPlanner(
        dynamics_model=dynamics_model,
        action_dim=config['environment']['action_dim'],
        action_low=action_low,
        action_high=action_high,
        horizon=config['cem_planner']['planning_horizon'],
        num_iterations=config['cem_planner']['num_iterations'],
        num_samples=config['cem_planner']['num_samples'],
        num_elite=config['cem_planner']['num_elite'],
        initial_std=config['cem_planner']['initial_std'],
        min_std=config['cem_planner']['min_std'],
        alpha=config['cem_planner']['alpha'],
        add_exploration_noise=config['cem_planner']['add_exploration_noise'],
        exploration_noise_std=config['cem_planner']['exploration_noise_std']
    )

    print(f"CEM Configuration:")
    print(f"  Planning horizon: {config['cem_planner']['planning_horizon']}")
    print(f"  Num iterations: {config['cem_planner']['num_iterations']}")
    print(f"  Num samples: {config['cem_planner']['num_samples']}")
    print(f"  Num elite: {config['cem_planner']['num_elite']}")

    # Create replay buffer for online learning (optional)
    buffer = None
    if config['model_based_agent']['online_training']:
        buffer = ReplayBuffer(capacity=config['model_based_agent']['buffer_size'])
        print(f"\nOnline training enabled (buffer size: {config['model_based_agent']['buffer_size']})")

    # Create model-based agent
    agent = ModelBasedAgent(
        dynamics_model=dynamics_model,
        planner=planner,
        env=env,
        buffer=buffer,
        online_training=config['model_based_agent']['online_training'],
        retrain_frequency=config['model_based_agent']['retrain_frequency']
    )

    print("\n" + "-" * 60)
    print("Random Exploration Phase")
    print("-" * 60)

    # Random exploration episodes (if online training)
    if config['model_based_agent']['online_training'] and config['model_based_agent']['random_exploration_episodes'] > 0:
        num_random = config['model_based_agent']['random_exploration_episodes']
        print(f"Collecting {num_random} random episodes for initial buffer...")

        from src.data import DataCollector
        collector = DataCollector(env, buffer)
        stats = collector.collect_random_episodes(num_random, verbose=True)

        print(f"Initial buffer size: {len(buffer)}")

    # Training loop
    print("\n" + "-" * 60)
    print("Model-Based Training")
    print("-" * 60)

    max_episodes = config['model_based_agent']['max_episodes']
    eval_frequency = config['model_based_agent']['eval_frequency']
    eval_episodes = config['model_based_agent']['eval_episodes']

    print(f"Training for {max_episodes} episodes...")
    print(f"Evaluation every {eval_frequency} episodes\n")

    eval_rewards = []
    eval_steps = []

    for episode in tqdm(range(max_episodes), desc="Training"):
        # Train episode
        episode_stats = agent.train_episode(
            max_steps=config['environment']['max_episode_steps'],
            verbose=False
        )

        # Logging
        if (episode + 1) % 10 == 0:
            recent_rewards = agent.episode_rewards[-10:]
            tqdm.write(f"Episode {episode+1:3d} | "
                      f"Reward: {episode_stats['reward']:.2f} | "
                      f"Avg (last 10): {np.mean(recent_rewards):.2f} | "
                      f"Steps: {episode_stats['total_steps']}")

        # Evaluation
        if (episode + 1) % eval_frequency == 0:
            print(f"\n{'='*60}")
            print(f"Evaluation at Episode {episode+1}")
            print(f"{'='*60}")

            eval_stats = agent.evaluate(
                num_episodes=eval_episodes,
                max_steps=config['environment']['max_episode_steps'],
                deterministic=True
            )

            eval_rewards.append(eval_stats['mean_reward'])
            eval_steps.append(episode + 1)

            print(f"Mean Reward: {eval_stats['mean_reward']:.2f} ± {eval_stats['std_reward']:.2f}")
            print(f"Min/Max: {eval_stats['min_reward']:.2f} / {eval_stats['max_reward']:.2f}")
            print(f"Mean Length: {eval_stats['mean_length']:.1f}")
            print(f"{'='*60}\n")

    # Save agent
    print("\n" + "-" * 60)
    print("Saving Agent")
    print("-" * 60)

    agent.save('results/models/model_based_agent.npz')
    print("Agent saved to: results/models/model_based_agent.npz")

    # Final evaluation
    print("\n" + "-" * 60)
    print("Final Evaluation")
    print("-" * 60)

    final_eval = agent.evaluate(num_episodes=100, deterministic=True)

    print(f"Final Performance (100 episodes):")
    print(f"  Mean Reward: {final_eval['mean_reward']:.2f} ± {final_eval['std_reward']:.2f}")
    print(f"  Min/Max: {final_eval['min_reward']:.2f} / {final_eval['max_reward']:.2f}")

    # Plot results
    print("\n" + "-" * 60)
    print("Generating Plots")
    print("-" * 60)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Training rewards
    axes[0].plot(agent.episode_rewards, alpha=0.3, color='blue', label='Episode Reward')
    # Moving average
    window = 50
    if len(agent.episode_rewards) >= window:
        moving_avg = np.convolve(agent.episode_rewards, np.ones(window)/window, mode='valid')
        axes[0].plot(range(window-1, len(agent.episode_rewards)), moving_avg,
                    color='red', linewidth=2, label=f'{window}-Episode Moving Avg')

    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('Model-Based Training Progress')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Evaluation rewards
    if eval_rewards:
        axes[1].plot(eval_steps, eval_rewards, marker='o', linewidth=2, markersize=6)
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Mean Evaluation Reward')
        axes[1].set_title('Evaluation Performance')
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/plots/model_based_training.png', dpi=150)
    print("Training plot saved to: results/plots/model_based_training.png")

    # Save results
    results = {
        'episode_rewards': agent.episode_rewards,
        'eval_rewards': eval_rewards,
        'eval_steps': eval_steps,
        'final_eval_mean': final_eval['mean_reward'],
        'final_eval_std': final_eval['std_reward']
    }
    np.savez('results/model_based_results.npz', **results)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)

    env.close()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        dynamics_path = sys.argv[1]
        train_model_based_agent(dynamics_model_path=dynamics_path)
    else:
        train_model_based_agent()
