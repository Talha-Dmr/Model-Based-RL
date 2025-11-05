"""
Logger for tracking training progress
Supports console logging, file logging, and TensorBoard
"""
import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime


class Logger:
    """
    Training logger with multiple outputs
    """

    def __init__(
        self,
        log_dir='results/logs',
        experiment_name=None,
        use_tensorboard=True,
        use_file=True,
        use_console=True
    ):
        """
        Args:
            log_dir: Directory for logs
            experiment_name: Name of experiment (auto-generated if None)
            use_tensorboard: Whether to use TensorBoard
            use_file: Whether to log to file
            use_console: Whether to log to console
        """
        self.log_dir = Path(log_dir)
        self.use_tensorboard = use_tensorboard
        self.use_file = use_file
        self.use_console = use_console

        # Generate experiment name if not provided
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"exp_{timestamp}"

        self.experiment_name = experiment_name
        self.experiment_dir = self.log_dir / experiment_name

        # Create directories
        if use_file or use_tensorboard:
            self.experiment_dir.mkdir(parents=True, exist_ok=True)

        # File logging
        if use_file:
            self.log_file = self.experiment_dir / "training.log"
            self.metrics_file = self.experiment_dir / "metrics.json"
            self.metrics_data = {}

        # TensorBoard
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=str(self.experiment_dir / "tensorboard"))
                self.has_tensorboard = True
            except ImportError:
                print("Warning: TensorBoard not available. Install with: pip install tensorboard")
                self.has_tensorboard = False
        else:
            self.has_tensorboard = False

        # Step counter
        self.step = 0

        self.log("Logger initialized", level="INFO")
        self.log(f"Experiment: {experiment_name}", level="INFO")
        self.log(f"Log directory: {self.experiment_dir}", level="INFO")

    def log(self, message, level="INFO"):
        """
        Log a message

        Args:
            message: Message to log
            level: Log level (INFO, WARNING, ERROR)
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted_message = f"[{timestamp}] [{level}] {message}"

        # Console
        if self.use_console:
            print(formatted_message)

        # File
        if self.use_file:
            with open(self.log_file, 'a') as f:
                f.write(formatted_message + '\n')

    def log_scalar(self, tag, value, step=None):
        """
        Log a scalar value

        Args:
            tag: Name of scalar
            value: Value to log
            step: Step number (uses internal counter if None)
        """
        if step is None:
            step = self.step

        # TensorBoard
        if self.has_tensorboard:
            self.tb_writer.add_scalar(tag, value, step)

        # Metrics file
        if self.use_file:
            if tag not in self.metrics_data:
                self.metrics_data[tag] = []
            self.metrics_data[tag].append({'step': step, 'value': float(value)})

    def log_scalars(self, tag_value_dict, step=None):
        """
        Log multiple scalars

        Args:
            tag_value_dict: Dictionary of {tag: value}
            step: Step number
        """
        for tag, value in tag_value_dict.items():
            self.log_scalar(tag, value, step)

    def log_histogram(self, tag, values, step=None):
        """
        Log a histogram (only for TensorBoard)

        Args:
            tag: Name of histogram
            values: Array of values
            step: Step number
        """
        if step is None:
            step = self.step

        if self.has_tensorboard:
            self.tb_writer.add_histogram(tag, values, step)

    def log_hyperparameters(self, hparams_dict):
        """
        Log hyperparameters

        Args:
            hparams_dict: Dictionary of hyperparameters
        """
        self.log("Hyperparameters:", level="INFO")
        for key, value in hparams_dict.items():
            self.log(f"  {key}: {value}", level="INFO")

        # Save to file
        if self.use_file:
            hparams_file = self.experiment_dir / "hyperparameters.json"
            with open(hparams_file, 'w') as f:
                json.dump(hparams_dict, f, indent=2)

        # TensorBoard
        if self.has_tensorboard:
            # Convert all values to appropriate types
            hparams_clean = {}
            for k, v in hparams_dict.items():
                if isinstance(v, (int, float, str, bool)):
                    hparams_clean[k] = v
                else:
                    hparams_clean[k] = str(v)

            self.tb_writer.add_hparams(hparams_clean, {})

    def log_episode(self, episode, reward, length, **kwargs):
        """
        Log episode results

        Args:
            episode: Episode number
            reward: Episode reward
            length: Episode length
            **kwargs: Additional metrics to log
        """
        self.log_scalar('episode/reward', reward, episode)
        self.log_scalar('episode/length', length, episode)

        for key, value in kwargs.items():
            self.log_scalar(f'episode/{key}', value, episode)

        # Console log
        metrics_str = ', '.join([f'{k}={v:.2f}' for k, v in kwargs.items()])
        if metrics_str:
            self.log(f"Episode {episode}: Reward={reward:.2f}, Length={length}, {metrics_str}")
        else:
            self.log(f"Episode {episode}: Reward={reward:.2f}, Length={length}")

    def log_training_step(self, step, loss, **kwargs):
        """
        Log training step

        Args:
            step: Training step
            loss: Loss value
            **kwargs: Additional metrics
        """
        self.step = step
        self.log_scalar('train/loss', loss, step)

        for key, value in kwargs.items():
            self.log_scalar(f'train/{key}', value, step)

    def log_evaluation(self, step, mean_reward, std_reward, **kwargs):
        """
        Log evaluation results

        Args:
            step: Evaluation step
            mean_reward: Mean evaluation reward
            std_reward: Std of evaluation reward
            **kwargs: Additional metrics
        """
        self.log_scalar('eval/mean_reward', mean_reward, step)
        self.log_scalar('eval/std_reward', std_reward, step)

        for key, value in kwargs.items():
            self.log_scalar(f'eval/{key}', value, step)

        self.log(f"Evaluation at step {step}: Mean Reward = {mean_reward:.2f} ± {std_reward:.2f}")

    def save_metrics(self):
        """Save metrics to JSON file"""
        if self.use_file:
            with open(self.metrics_file, 'w') as f:
                json.dump(self.metrics_data, f, indent=2)
            self.log(f"Metrics saved to {self.metrics_file}")

    def close(self):
        """Close logger and save data"""
        if self.use_file:
            self.save_metrics()

        if self.has_tensorboard:
            self.tb_writer.close()

        self.log("Logger closed", level="INFO")

    def __enter__(self):
        """Context manager enter"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()


class ConsoleLogger:
    """
    Simple console-only logger
    """

    def __init__(self, name="Training"):
        """
        Args:
            name: Logger name
        """
        self.name = name

    def log(self, message):
        """Log message to console"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] [{self.name}] {message}")

    def log_episode(self, episode, reward, **kwargs):
        """Log episode"""
        metrics = ', '.join([f'{k}={v:.2f}' for k, v in kwargs.items()])
        if metrics:
            self.log(f"Episode {episode}: Reward={reward:.2f}, {metrics}")
        else:
            self.log(f"Episode {episode}: Reward={reward:.2f}")


def create_logger(log_dir='results/logs', experiment_name=None, tensorboard=True):
    """
    Convenience function to create a logger

    Args:
        log_dir: Directory for logs
        experiment_name: Experiment name
        tensorboard: Use TensorBoard

    Returns:
        logger: Logger instance
    """
    return Logger(
        log_dir=log_dir,
        experiment_name=experiment_name,
        use_tensorboard=tensorboard,
        use_file=True,
        use_console=True
    )
