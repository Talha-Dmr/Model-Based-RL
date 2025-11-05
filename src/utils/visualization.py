"""
Visualization utilities for plotting results
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def plot_learning_curves(
    results_dict,
    labels=None,
    title="Learning Curves",
    xlabel="Episode",
    ylabel="Episode Reward",
    smoothing_window=50,
    save_path=None,
    show=True
):
    """
    Plot learning curves for multiple agents

    Args:
        results_dict: Dictionary of {name: episode_rewards_array}
        labels: Optional custom labels
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        smoothing_window: Window size for moving average
        save_path: Path to save plot
        show: Whether to display plot
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = sns.color_palette("husl", len(results_dict))

    for idx, (name, rewards) in enumerate(results_dict.items()):
        label = labels[idx] if labels else name

        # Plot raw rewards with transparency
        ax.plot(rewards, alpha=0.2, color=colors[idx])

        # Plot smoothed rewards
        if len(rewards) >= smoothing_window:
            smoothed = np.convolve(rewards, np.ones(smoothing_window)/smoothing_window, mode='valid')
            ax.plot(range(smoothing_window-1, len(rewards)), smoothed,
                   label=label, color=colors[idx], linewidth=2)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_model_predictions(
    true_states,
    predicted_states,
    state_names=None,
    title="Dynamics Model Predictions",
    save_path=None,
    show=True
):
    """
    Plot true vs predicted states over a trajectory

    Args:
        true_states: Array of true states (T, state_dim)
        predicted_states: Array of predicted states (T, state_dim)
        state_names: Names of state dimensions
        title: Plot title
        save_path: Path to save plot
        show: Whether to display plot
    """
    T, state_dim = true_states.shape

    if state_names is None:
        state_names = [f"State {i}" for i in range(state_dim)]

    fig, axes = plt.subplots(state_dim, 1, figsize=(12, 3*state_dim))

    if state_dim == 1:
        axes = [axes]

    for i in range(state_dim):
        axes[i].plot(true_states[:, i], label='True', linewidth=2, alpha=0.8)
        axes[i].plot(predicted_states[:, i], label='Predicted', linewidth=2, linestyle='--', alpha=0.8)
        axes[i].set_ylabel(state_names[i], fontsize=11)
        axes[i].legend(fontsize=10)
        axes[i].grid(True, alpha=0.3)

        # Calculate and display MAE
        mae = np.mean(np.abs(true_states[:, i] - predicted_states[:, i]))
        axes[i].set_title(f"{state_names[i]} - MAE: {mae:.4f}", fontsize=10)

    axes[-1].set_xlabel("Time Step", fontsize=12)
    fig.suptitle(title, fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_trajectories(
    trajectories_dict,
    labels=None,
    title="State Trajectories",
    state_names=None,
    save_path=None,
    show=True
):
    """
    Plot multiple trajectories for comparison

    Args:
        trajectories_dict: Dict of {name: states_array (T, state_dim)}
        labels: Optional custom labels
        title: Plot title
        state_names: Names of state dimensions
        save_path: Path to save plot
        show: Whether to display plot
    """
    # Get state dimension from first trajectory
    first_traj = list(trajectories_dict.values())[0]
    T, state_dim = first_traj.shape

    if state_names is None:
        state_names = [f"State {i}" for i in range(state_dim)]

    fig, axes = plt.subplots(state_dim, 1, figsize=(12, 3*state_dim))

    if state_dim == 1:
        axes = [axes]

    colors = sns.color_palette("husl", len(trajectories_dict))

    for idx, (name, trajectory) in enumerate(trajectories_dict.items()):
        label = labels[idx] if labels else name

        for i in range(state_dim):
            axes[i].plot(trajectory[:, i], label=label, color=colors[idx],
                        linewidth=2, alpha=0.7)

    for i in range(state_dim):
        axes[i].set_ylabel(state_names[i], fontsize=11)
        axes[i].legend(fontsize=10)
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time Step", fontsize=12)
    fig.suptitle(title, fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_prediction_errors(
    errors,
    horizon_steps=None,
    title="Prediction Error vs Horizon",
    save_path=None,
    show=True
):
    """
    Plot prediction error as a function of prediction horizon

    Args:
        errors: Array of errors (num_samples, horizon)
        horizon_steps: Horizon steps to plot
        title: Plot title
        save_path: Path to save plot
        show: Whether to display plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    mean_errors = np.mean(errors, axis=0)
    std_errors = np.std(errors, axis=0)

    if horizon_steps is None:
        horizon_steps = np.arange(len(mean_errors))

    ax.plot(horizon_steps, mean_errors, linewidth=2, marker='o')
    ax.fill_between(horizon_steps,
                     mean_errors - std_errors,
                     mean_errors + std_errors,
                     alpha=0.3)

    ax.set_xlabel("Prediction Horizon (steps)", fontsize=12)
    ax.set_ylabel("Mean Absolute Error", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_comparison_bar(
    results_dict,
    metric_name="Final Performance",
    ylabel="Mean Reward",
    title="Agent Comparison",
    save_path=None,
    show=True
):
    """
    Create bar plot comparing agents

    Args:
        results_dict: Dict of {name: (mean, std)}
        metric_name: Name of metric being compared
        ylabel: Y-axis label
        title: Plot title
        save_path: Path to save plot
        show: Whether to display plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    names = list(results_dict.keys())
    means = [v[0] for v in results_dict.values()]
    stds = [v[1] for v in results_dict.values()]

    x = np.arange(len(names))
    bars = ax.bar(x, means, yerr=stds, capsize=10, alpha=0.7,
                   color=sns.color_palette("husl", len(names)))

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for i, (bar, mean) in enumerate(zip(bars, means)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.2f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_training_dynamics_loss(
    train_losses,
    val_losses,
    title="Dynamics Model Training",
    save_path=None,
    show=True
):
    """
    Plot training and validation loss for dynamics model

    Args:
        train_losses: Training losses over epochs
        val_losses: Validation losses over epochs
        title: Plot title
        save_path: Path to save plot
        show: Whether to display plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)

    ax.plot(epochs, train_losses, label='Train Loss', linewidth=2, marker='o', markersize=4)
    ax.plot(epochs, val_losses, label='Val Loss', linewidth=2, marker='s', markersize=4)

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Loss", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Highlight best validation loss
    best_epoch = np.argmin(val_losses)
    best_val_loss = val_losses[best_epoch]
    ax.axvline(x=best_epoch+1, color='red', linestyle='--', alpha=0.5, label='Best Val Loss')
    ax.scatter([best_epoch+1], [best_val_loss], color='red', s=100, zorder=5)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_sample_efficiency(
    results_dict,
    threshold=-200,
    title="Sample Efficiency Comparison",
    save_path=None,
    show=True
):
    """
    Plot sample efficiency - steps to reach performance threshold

    Args:
        results_dict: Dict of {name: episode_rewards}
        threshold: Performance threshold
        title: Plot title
        save_path: Path to save plot
        show: Whether to display plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    steps_to_threshold = {}

    for name, rewards in results_dict.items():
        # Find first episode where moving average exceeds threshold
        window = 10
        if len(rewards) >= window:
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            indices = np.where(moving_avg >= threshold)[0]
            if len(indices) > 0:
                steps_to_threshold[name] = indices[0] + window
            else:
                steps_to_threshold[name] = len(rewards)  # Never reached

    names = list(steps_to_threshold.keys())
    steps = list(steps_to_threshold.values())

    colors = sns.color_palette("husl", len(names))
    bars = ax.barh(names, steps, color=colors, alpha=0.7)

    ax.set_xlabel("Episodes to Reach Threshold", fontsize=12)
    ax.set_title(f"{title} (Threshold: {threshold})", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    # Add value labels
    for bar, step in zip(bars, steps):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2.,
                f' {step}', ha='left', va='center', fontsize=10)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()
