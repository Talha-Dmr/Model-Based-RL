"""
Training script for PPO Agent (Model-Free Baseline)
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
from src.agents import PPOAgent


def train_ppo_agent(config_path='config/ppo_config.yaml'):
    """
    Main training function for PPO agent

    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("PPO AGENT TRAINING (Model-Free Baseline)")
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

    # Get environment dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    print(f"State dim: {state_dim}")
    print(f"Action dim: {action_dim}")

    # Create PPO agent
    print("\n" + "-" * 60)
    print("Creating PPO Agent")
    print("-" * 60)

    agent = PPOAgent(
        env=env,
        state_dim=state_dim,
        action_dim=action_dim,
        actor_hidden_sizes=config['network']['actor_hidden_sizes'],
        critic_hidden_sizes=config['network']['critic_hidden_sizes'],
        activation=config['network']['activation'],
        actor_lr=config['ppo']['actor_lr'],
        critic_lr=config['ppo']['critic_lr'],
        gamma=config['ppo']['gamma'],
        gae_lambda=config['ppo']['gae_lambda'],
        clip_epsilon=config['ppo']['clip_epsilon'],
        value_loss_coef=config['ppo']['value_loss_coef'],
        entropy_coef=config['ppo']['entropy_coef'],
        max_grad_norm=config['ppo']['max_grad_norm'],
        normalize_advantage=config['ppo']['normalize_advantage'],
        device=device
    )

    print(f"Network parameters: {agent.network.get_num_parameters():,}")
    print(f"Actor hidden layers: {config['network']['actor_hidden_sizes']}")
    print(f"Critic hidden layers: {config['network']['critic_hidden_sizes']}")

    # Training parameters
    num_episodes = config['ppo']['num_episodes']
    max_steps = config['environment']['max_episode_steps']
    update_frequency = config['experience']['update_frequency']
    batch_size = config['ppo']['batch_size']
    num_epochs = config['ppo']['num_epochs']
    eval_frequency = config['evaluation']['eval_frequency']
    eval_episodes = config['evaluation']['eval_episodes']

    print("\n" + "-" * 60)
    print("Training Configuration")
    print("-" * 60)
    print(f"Total episodes: {num_episodes}")
    print(f"Max steps per episode: {max_steps}")
    print(f"Update frequency: {update_frequency} steps")
    print(f"Batch size: {batch_size}")
    print(f"PPO epochs: {num_epochs}")
    print(f"Evaluation frequency: every {eval_frequency} episodes")

    # Training loop
    print("\n" + "-" * 60)
    print("Training")
    print("-" * 60)

    steps_since_update = 0
    eval_rewards = []
    eval_steps = []

    for episode in tqdm(range(num_episodes), desc="Training PPO"):
        # Collect trajectory
        episode_reward, episode_length = agent.collect_trajectory(max_steps)
        steps_since_update += episode_length

        # Update policy
        if steps_since_update >= update_frequency:
            update_stats = agent.update(batch_size, num_epochs)
            steps_since_update = 0

            # Log update stats occasionally
            if (episode + 1) % eval_frequency == 0:
                tqdm.write(f"  Policy Loss: {update_stats['policy_loss']:.4f}, "
                          f"Value Loss: {update_stats['value_loss']:.4f}, "
                          f"Entropy: {update_stats['entropy_loss']:.4f}")

        # Logging
        if (episode + 1) % 10 == 0:
            recent_rewards = agent.episode_rewards[-10:]
            tqdm.write(f"Episode {episode+1:3d} | "
                      f"Reward: {episode_reward:.2f} | "
                      f"Avg (last 10): {np.mean(recent_rewards):.2f} | "
                      f"Total Steps: {agent.total_steps}")

        # Evaluation
        if (episode + 1) % eval_frequency == 0:
            print(f"\n{'='*60}")
            print(f"Evaluation at Episode {episode+1}")
            print(f"{'='*60}")

            eval_stats = agent.evaluate(
                num_episodes=eval_episodes,
                max_steps=max_steps,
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

    agent.save('results/models/ppo_agent.pt')
    print("Agent saved to: results/models/ppo_agent.pt")

    # Final evaluation
    print("\n" + "-" * 60)
    print("Final Evaluation")
    print("-" * 60)

    final_eval = agent.evaluate(num_episodes=100, max_steps=max_steps, deterministic=True)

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
    axes[0].set_title('PPO Training Progress')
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
    plt.savefig('results/plots/ppo_training.png', dpi=150)
    print("Training plot saved to: results/plots/ppo_training.png")

    # Save results
    results = {
        'episode_rewards': agent.episode_rewards,
        'episode_lengths': agent.episode_lengths,
        'eval_rewards': eval_rewards,
        'eval_steps': eval_steps,
        'final_eval_mean': final_eval['mean_reward'],
        'final_eval_std': final_eval['std_reward']
    }
    np.savez('results/ppo_results.npz', **results)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)

    env.close()


if __name__ == "__main__":
    train_ppo_agent()
