"""
Training script for Dynamics Model
Collects random data and trains the dynamics model f_θ(s, a) -> s'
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
from src.data import ReplayBuffer, DataCollector


def train_dynamics_model(config_path='config/pendulum_config.yaml'):
    """
    Main training function for dynamics model

    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("DYNAMICS MODEL TRAINING")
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
    print(f"State dim: {config['environment']['state_dim']}")
    print(f"Action dim: {config['environment']['action_dim']}")

    # Create replay buffer
    buffer = ReplayBuffer(capacity=50000)

    # Create data collector
    collector = DataCollector(env, buffer)

    # Collect initial random data
    print("\n" + "-" * 60)
    print("PHASE 1: Data Collection")
    print("-" * 60)

    num_samples = config['dynamics_model']['initial_random_samples']
    print(f"Collecting {num_samples} random samples...")

    stats = collector.collect_random_steps(num_samples, verbose=True)

    print(f"\nCollection complete!")
    print(f"  Episodes: {stats['num_episodes']}")
    print(f"  Total steps: {stats['num_steps']}")
    print(f"  Avg reward: {stats['avg_reward_per_episode']:.2f}")
    print(f"  Buffer size: {stats['buffer_size']}")

    # Get buffer statistics
    buffer_stats = buffer.get_statistics()
    print("\nBuffer Statistics:")
    print(f"  State mean: {buffer_stats['state_mean']}")
    print(f"  State std: {buffer_stats['state_std']}")
    print(f"  Action mean: {buffer_stats['action_mean']}")
    print(f"  Action std: {buffer_stats['action_std']}")

    # Split data into train/val
    print("\n" + "-" * 60)
    print("PHASE 2: Data Preparation")
    print("-" * 60)

    all_data = buffer.get_all()
    train_split = config['dynamics_model']['train_val_split']
    num_train = int(len(buffer) * train_split)

    # Shuffle indices
    indices = np.random.permutation(len(buffer))
    train_indices = indices[:num_train]
    val_indices = indices[num_train:]

    train_data = {
        'states': all_data['states'][train_indices],
        'actions': all_data['actions'][train_indices],
        'next_states': all_data['next_states'][train_indices]
    }

    val_data = {
        'states': all_data['states'][val_indices],
        'actions': all_data['actions'][val_indices],
        'next_states': all_data['next_states'][val_indices]
    }

    print(f"Train samples: {len(train_indices)}")
    print(f"Val samples: {len(val_indices)}")

    # Create dynamics model
    print("\n" + "-" * 60)
    print("PHASE 3: Model Training")
    print("-" * 60)

    model = DynamicsModel(
        state_dim=config['environment']['state_dim'],
        action_dim=config['environment']['action_dim'],
        hidden_sizes=config['dynamics_model']['hidden_sizes'],
        activation=config['dynamics_model']['activation'],
        predict_delta=config['dynamics_model']['predict_delta'],
        learning_rate=config['dynamics_model']['learning_rate'],
        weight_decay=config['dynamics_model']['weight_decay'],
        device=device
    )

    print(f"Model parameters: {model.get_num_parameters():,}")
    print(f"Hidden layers: {config['dynamics_model']['hidden_sizes']}")
    print(f"Predict delta: {config['dynamics_model']['predict_delta']}")

    # Training loop
    num_epochs = config['dynamics_model']['num_epochs']
    batch_size = config['dynamics_model']['batch_size']
    patience = config['dynamics_model']['early_stopping_patience']

    best_val_loss = float('inf')
    patience_counter = 0

    print(f"\nStarting training for {num_epochs} epochs...")

    for epoch in range(num_epochs):
        # Train
        train_losses = []
        num_batches = len(train_indices) // batch_size

        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = start_idx + batch_size

            batch_states = train_data['states'][start_idx:end_idx]
            batch_actions = train_data['actions'][start_idx:end_idx]
            batch_next_states = train_data['next_states'][start_idx:end_idx]

            loss = model.train_step(batch_states, batch_actions, batch_next_states)
            train_losses.append(loss)

        # Validate
        val_loss = model.evaluate(
            val_data['states'],
            val_data['actions'],
            val_data['next_states']
        )

        # Record losses
        avg_train_loss = np.mean(train_losses)
        model.train_losses.append(avg_train_loss)
        model.val_losses.append(val_loss)

        # Print progress
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                  f"Train Loss: {avg_train_loss:.6f} | "
                  f"Val Loss: {val_loss:.6f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            model.save('results/models/dynamics_model_best.pt')
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            print(f"Best validation loss: {best_val_loss:.6f}")
            break

    # Save final model
    model.save('results/models/dynamics_model_final.pt')

    print("\n" + "-" * 60)
    print("PHASE 4: Evaluation")
    print("-" * 60)

    # Load best model
    model.load('results/models/dynamics_model_best.pt')

    # Evaluate on validation set
    final_val_loss = model.evaluate(
        val_data['states'],
        val_data['actions'],
        val_data['next_states']
    )

    print(f"Final validation MSE: {final_val_loss:.6f}")
    print(f"Final validation RMSE: {np.sqrt(final_val_loss):.6f}")

    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.plot(model.train_losses, label='Train Loss', alpha=0.7)
    plt.plot(model.val_losses, label='Val Loss', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Dynamics Model Training')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/plots/dynamics_training.png', dpi=150)
    print("\nTraining curve saved to results/plots/dynamics_training.png")

    # Test predictions on a few samples
    print("\n" + "-" * 60)
    print("Sample Predictions (first 5 validation samples)")
    print("-" * 60)

    for i in range(min(5, len(val_indices))):
        state = val_data['states'][i]
        action = val_data['actions'][i]
        true_next = val_data['next_states'][i]
        pred_next = model.predict(state, action)

        error = np.abs(true_next - pred_next)
        print(f"\nSample {i+1}:")
        print(f"  True next state:     {true_next}")
        print(f"  Predicted next state: {pred_next}")
        print(f"  Absolute error:      {error}")
        print(f"  Mean absolute error: {np.mean(error):.6f}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Best model saved to: results/models/dynamics_model_best.pt")
    print(f"Final model saved to: results/models/dynamics_model_final.pt")

    env.close()


if __name__ == "__main__":
    train_dynamics_model()
