"""
Evaluate and Compare Model-Based vs PPO Agents
"""
import sys
import numpy as np
import torch
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environments import NormalizedPendulumEnv
from src.models import DynamicsModel
from src.planners import CEMPlanner
from src.agents import ModelBasedAgent, PPOAgent, RandomAgent
from src.utils.visualization import (
    plot_learning_curves,
    plot_comparison_bar,
    plot_sample_efficiency
)
from src.utils.metrics import (
    compute_metrics,
    compute_sample_efficiency,
    statistical_significance_test,
    print_metrics_summary
)


def load_training_results():
    """Load training results from saved files"""
    results = {}

    # Model-Based results
    mb_path = Path('results/model_based_results.npz')
    if mb_path.exists():
        mb_data = np.load(mb_path)
        results['Model-Based'] = {
            'episode_rewards': mb_data['episode_rewards'],
            'eval_rewards': mb_data['eval_rewards'],
            'eval_steps': mb_data['eval_steps']
        }
        print("Loaded Model-Based results")
    else:
        print("WARNING: Model-Based results not found")

    # PPO results
    ppo_path = Path('results/ppo_results.npz')
    if ppo_path.exists():
        ppo_data = np.load(ppo_path)
        results['PPO'] = {
            'episode_rewards': ppo_data['episode_rewards'],
            'eval_rewards': ppo_data['eval_rewards'],
            'eval_steps': ppo_data['eval_steps']
        }
        print("Loaded PPO results")
    else:
        print("WARNING: PPO results not found")

    return results


def evaluate_saved_agents(env, num_episodes=100):
    """
    Evaluate saved agents

    Args:
        env: Environment instance
        num_episodes: Number of evaluation episodes

    Returns:
        eval_results: Dictionary of evaluation results
    """
    eval_results = {}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Evaluate Model-Based agent
    mb_model_path = Path('results/models/dynamics_model_best.pt')
    if mb_model_path.exists():
        print("\nEvaluating Model-Based agent...")

        # Load dynamics model
        model = DynamicsModel(
            state_dim=3, action_dim=1,
            hidden_sizes=[256, 256],
            predict_delta=True,
            device=device
        )
        model.load(mb_model_path)

        # Create planner
        action_low, action_high = env.get_action_bounds()
        planner = CEMPlanner(
            dynamics_model=model,
            action_dim=1,
            action_low=action_low,
            action_high=action_high,
            horizon=10,
            num_iterations=5,
            num_samples=500,
            num_elite=50
        )

        # Create agent
        mb_agent = ModelBasedAgent(
            dynamics_model=model,
            planner=planner,
            env=env
        )

        # Evaluate
        mb_eval = mb_agent.evaluate(num_episodes=num_episodes, deterministic=True)
        eval_results['Model-Based'] = mb_eval
        print(f"  Mean Reward: {mb_eval['mean_reward']:.2f} ± {mb_eval['std_reward']:.2f}")

    # Evaluate PPO agent
    ppo_path = Path('results/models/ppo_agent.pt')
    if ppo_path.exists():
        print("\nEvaluating PPO agent...")

        ppo_agent = PPOAgent(
            env=env,
            state_dim=3,
            action_dim=1,
            device=device
        )
        ppo_agent.load(ppo_path)

        # Evaluate
        ppo_eval = ppo_agent.evaluate(num_episodes=num_episodes, deterministic=True)
        eval_results['PPO'] = ppo_eval
        print(f"  Mean Reward: {ppo_eval['mean_reward']:.2f} ± {ppo_eval['std_reward']:.2f}")

    # Random baseline
    print("\nEvaluating Random agent...")
    random_agent = RandomAgent(env)
    random_eval = random_agent.evaluate(num_episodes=num_episodes)
    eval_results['Random'] = random_eval
    print(f"  Mean Reward: {random_eval['mean_reward']:.2f} ± {random_eval['std_reward']:.2f}")

    return eval_results


def main():
    """Main evaluation function"""
    print("=" * 60)
    print("MODEL-BASED vs PPO COMPARISON")
    print("=" * 60)

    # Create environment
    env = NormalizedPendulumEnv(normalize_states=True, normalize_actions=True)

    # Load training results
    print("\n" + "-" * 60)
    print("Loading Training Results")
    print("-" * 60)

    training_results = load_training_results()

    if len(training_results) < 2:
        print("\nERROR: Need both Model-Based and PPO results for comparison")
        print("Please run train_model_based.py and train_ppo.py first")
        return

    # Compute training metrics
    print("\n" + "-" * 60)
    print("Training Performance Analysis")
    print("-" * 60)

    training_metrics = {}
    for name, results in training_results.items():
        metrics = compute_metrics(results['episode_rewards'])
        training_metrics[name] = metrics
        print_metrics_summary(metrics, agent_name=name)

    # Sample efficiency comparison
    print("\n" + "-" * 60)
    print("Sample Efficiency Analysis")
    print("-" * 60)

    threshold = -200  # Pendulum reward threshold
    for name, results in training_results.items():
        episodes, success = compute_sample_efficiency(
            results['episode_rewards'],
            threshold=threshold,
            window_size=10
        )

        if success:
            print(f"{name}: Reached {threshold} reward in {episodes} episodes")
        else:
            print(f"{name}: Did not reach {threshold} reward threshold")

    # Statistical significance test
    print("\n" + "-" * 60)
    print("Statistical Significance Test")
    print("-" * 60)

    if 'Model-Based' in training_results and 'PPO' in training_results:
        # Compare last 100 episodes
        mb_rewards = training_results['Model-Based']['episode_rewards'][-100:]
        ppo_rewards = training_results['PPO']['episode_rewards'][-100:]

        sig_test = statistical_significance_test(mb_rewards, ppo_rewards)

        print(f"Welch's t-test (last 100 episodes):")
        print(f"  t-statistic: {sig_test['t_statistic']:.4f}")
        print(f"  p-value: {sig_test['p_value']:.4f}")
        print(f"  Significant (α=0.05): {sig_test['significant']}")
        print(f"  Mean difference: {sig_test['mean_diff']:.2f}")
        print(f"  Effect size (Cohen's d): {sig_test['effect_size']:.4f}")

    # Evaluate saved agents
    print("\n" + "-" * 60)
    print("Final Agent Evaluation")
    print("-" * 60)

    eval_results = evaluate_saved_agents(env, num_episodes=100)

    # Generate comparison plots
    print("\n" + "-" * 60)
    print("Generating Comparison Plots")
    print("-" * 60)

    # 1. Learning curves
    learning_curves_data = {
        name: results['episode_rewards']
        for name, results in training_results.items()
    }

    plot_learning_curves(
        learning_curves_data,
        title="Model-Based vs PPO: Learning Curves",
        smoothing_window=50,
        save_path='results/plots/comparison_learning_curves.png',
        show=False
    )
    print("  1. Learning curves saved")

    # 2. Sample efficiency
    plot_sample_efficiency(
        learning_curves_data,
        threshold=threshold,
        title="Sample Efficiency Comparison",
        save_path='results/plots/comparison_sample_efficiency.png',
        show=False
    )
    print("  2. Sample efficiency plot saved")

    # 3. Final performance bar chart
    if eval_results:
        final_performance = {
            name: (stats['mean_reward'], stats['std_reward'])
            for name, stats in eval_results.items()
        }

        plot_comparison_bar(
            final_performance,
            ylabel="Mean Reward",
            title="Final Performance Comparison (100 Episodes)",
            save_path='results/plots/comparison_final_performance.png',
            show=False
        )
        print("  3. Final performance bar chart saved")

    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)

    print("\nKey Findings:")
    print("-" * 60)

    if 'Model-Based' in eval_results and 'PPO' in eval_results:
        mb_mean = eval_results['Model-Based']['mean_reward']
        ppo_mean = eval_results['PPO']['mean_reward']

        if mb_mean > ppo_mean:
            winner = "Model-Based"
            diff = mb_mean - ppo_mean
        else:
            winner = "PPO"
            diff = ppo_mean - mb_mean

        print(f"1. Best Agent: {winner} (by {diff:.2f} mean reward)")

        # Sample efficiency
        mb_episodes, mb_success = compute_sample_efficiency(
            training_results['Model-Based']['episode_rewards'],
            threshold=threshold
        )
        ppo_episodes, ppo_success = compute_sample_efficiency(
            training_results['PPO']['episode_rewards'],
            threshold=threshold
        )

        if mb_success and ppo_success:
            if mb_episodes < ppo_episodes:
                faster = "Model-Based"
                ep_diff = ppo_episodes - mb_episodes
            else:
                faster = "PPO"
                ep_diff = mb_episodes - ppo_episodes

            print(f"2. Sample Efficiency: {faster} is faster by {ep_diff} episodes")

    print("\nGenerated plots:")
    print("  - results/plots/comparison_learning_curves.png")
    print("  - results/plots/comparison_sample_efficiency.png")
    print("  - results/plots/comparison_final_performance.png")

    env.close()


if __name__ == "__main__":
    main()
