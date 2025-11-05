"""
Visualize Dynamics Model Predictions
Analyzes model accuracy and creates visualizations
"""
import sys
import yaml
import torch
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environments import NormalizedPendulumEnv
from src.models import DynamicsModel
from src.data import ReplayBuffer, DataCollector
from src.utils.visualization import plot_model_predictions, plot_prediction_errors
from src.utils.metrics import compute_dynamics_model_error, compute_multistep_prediction_error


def visualize_dynamics_model(
    config_path='config/pendulum_config.yaml',
    model_path='results/models/dynamics_model_best.pt',
    num_test_episodes=10
):
    """
    Visualize and analyze dynamics model predictions

    Args:
        config_path: Path to configuration file
        model_path: Path to trained dynamics model
        num_test_episodes: Number of test episodes
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("DYNAMICS MODEL VISUALIZATION")
    print("=" * 60)

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create environment
    env = NormalizedPendulumEnv(
        normalize_states=config['environment']['normalize_states'],
        normalize_actions=config['environment']['normalize_actions']
    )

    # Load dynamics model
    print("\n" + "-" * 60)
    print("Loading Dynamics Model")
    print("-" * 60)

    if not Path(model_path).exists():
        print(f"ERROR: Model not found at {model_path}")
        return

    model = DynamicsModel(
        state_dim=config['environment']['state_dim'],
        action_dim=config['environment']['action_dim'],
        hidden_sizes=config['dynamics_model']['hidden_sizes'],
        activation=config['dynamics_model']['activation'],
        predict_delta=config['dynamics_model']['predict_delta'],
        device=device
    )

    model.load(model_path)
    print(f"Loaded model from: {model_path}")

    # Collect test data
    print("\n" + "-" * 60)
    print("Collecting Test Data")
    print("-" * 60)

    buffer = ReplayBuffer(capacity=10000)
    collector = DataCollector(env, buffer)

    print(f"Collecting {num_test_episodes} random episodes...")
    stats = collector.collect_random_episodes(num_test_episodes, verbose=True)

    print(f"\nCollected {len(buffer)} transitions")

    # Get test data
    all_data = buffer.get_all()
    states = all_data['states']
    actions = all_data['actions']
    next_states = all_data['next_states']

    # Compute 1-step prediction errors
    print("\n" + "-" * 60)
    print("1-Step Prediction Analysis")
    print("-" * 60)

    error_metrics = compute_dynamics_model_error(model, states, actions, next_states)

    print(f"Prediction Errors:")
    print(f"  MAE: {error_metrics['mae']:.6f}")
    print(f"  RMSE: {error_metrics['rmse']:.6f}")
    print(f"  Max Error: {error_metrics['max_error']:.6f}")

    print(f"\nPer-Dimension MAE:")
    state_names = ['cos(theta)', 'sin(theta)', 'theta_dot']
    for i, (name, mae) in enumerate(zip(state_names, error_metrics['per_dimension_mae'])):
        print(f"  {name}: {mae:.6f}")

    # Visualize single trajectory predictions
    print("\n" + "-" * 60)
    print("Trajectory Visualization")
    print("-" * 60)

    # Collect a single episode
    episode = collector.collect_single_episode(policy=None, render=False)

    # Predict trajectory
    predicted_states = [episode['states'][0]]
    for i in range(len(episode['actions'])):
        next_state_pred = model.predict(predicted_states[-1], episode['actions'][i])
        predicted_states.append(next_state_pred)

    predicted_states = np.array(predicted_states[:-1])  # Remove last
    true_states = episode['states']

    # Plot
    plot_model_predictions(
        true_states=true_states,
        predicted_states=predicted_states,
        state_names=state_names,
        title="Dynamics Model: True vs Predicted States",
        save_path='results/plots/model_trajectory_prediction.png',
        show=False
    )

    # Multi-step prediction error analysis
    print("\n" + "-" * 60)
    print("Multi-Step Prediction Analysis")
    print("-" * 60)

    # Collect multiple episodes for multi-step analysis
    test_episodes = []
    for _ in range(10):
        ep = collector.collect_single_episode(policy=None, render=False)
        test_episodes.append(ep)

    # Compute multi-step errors
    max_horizon = 20
    horizon_errors_list = []

    for ep in test_episodes:
        initial_state = ep['states'][0]
        actions = ep['actions'][:max_horizon]
        true_trajectory = np.vstack([ep['states'][:max_horizon+1]])

        # Predict trajectory
        predicted_trajectory = model.predict_n_steps(initial_state, actions, numpy_output=True)

        # Compute errors
        horizon_errors = []
        for h in range(1, min(len(actions) + 1, max_horizon + 1)):
            error = np.mean(np.abs(true_trajectory[h] - predicted_trajectory[h]))
            horizon_errors.append(error)

        horizon_errors_list.append(horizon_errors)

    # Average errors across episodes
    max_len = max(len(he) for he in horizon_errors_list)
    horizon_errors_array = np.zeros((len(horizon_errors_list), max_len))

    for i, he in enumerate(horizon_errors_list):
        horizon_errors_array[i, :len(he)] = he

    # Plot
    plot_prediction_errors(
        errors=horizon_errors_array,
        horizon_steps=np.arange(1, max_len + 1),
        title="Prediction Error vs Horizon",
        save_path='results/plots/model_horizon_errors.png',
        show=False
    )

    print(f"\nMean errors by horizon:")
    mean_errors = np.mean(horizon_errors_array, axis=0)
    for h in [1, 5, 10, 15, 20]:
        if h <= max_len:
            print(f"  {h:2d} steps: {mean_errors[h-1]:.6f}")

    # Prediction accuracy distribution
    print("\n" + "-" * 60)
    print("Prediction Accuracy Distribution")
    print("-" * 60)

    # Predict all test states
    predicted_next_states = model.predict(states, actions, numpy_output=True)
    errors = np.abs(next_states - predicted_next_states)

    # Per-dimension statistics
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for i, (ax, name) in enumerate(zip(axes, state_names)):
        ax.hist(errors[:, i], bins=50, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Absolute Error', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'{name} Error Distribution', fontsize=12)
        ax.axvline(np.mean(errors[:, i]), color='red', linestyle='--',
                   label=f'Mean: {np.mean(errors[:, i]):.4f}', linewidth=2)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/plots/model_error_distribution.png', dpi=150)
    print("Error distribution plot saved to: results/plots/model_error_distribution.png")

    # Summary
    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETE")
    print("=" * 60)
    print("\nGenerated plots:")
    print("  1. results/plots/model_trajectory_prediction.png")
    print("  2. results/plots/model_horizon_errors.png")
    print("  3. results/plots/model_error_distribution.png")

    env.close()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        model_path = sys.argv[1]
        visualize_dynamics_model(model_path=model_path)
    else:
        visualize_dynamics_model()
