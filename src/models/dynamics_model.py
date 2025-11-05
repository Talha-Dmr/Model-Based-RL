"""
Dynamics Model: f_θ(s, a) -> s'
Neural network that learns environment dynamics
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path


class DynamicsModel(nn.Module):
    """
    MLP-based dynamics model that predicts next state given current state and action

    Can predict either:
    1. Next state directly: f(s, a) -> s'
    2. State delta: f(s, a) -> Δs, where s' = s + Δs
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_sizes=[256, 256],
        activation='relu',
        predict_delta=True,
        learning_rate=0.001,
        weight_decay=0.0001,
        device='cpu'
    ):
        """
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_sizes: List of hidden layer sizes
            activation: Activation function ('relu', 'tanh', 'elu')
            predict_delta: If True, predict state difference; else predict next state
            learning_rate: Learning rate for optimizer
            weight_decay: L2 regularization weight
            device: 'cpu' or 'cuda'
        """
        super(DynamicsModel, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.predict_delta = predict_delta
        self.device = device

        # Choose activation function
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'tanh':
            act_fn = nn.Tanh
        elif activation == 'elu':
            act_fn = nn.ELU
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Build network: [state, action] -> hidden -> ... -> next_state or delta_state
        layers = []
        input_dim = state_dim + action_dim

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_size))
            layers.append(act_fn())
            input_dim = hidden_size

        # Output layer
        layers.append(nn.Linear(input_dim, state_dim))

        self.network = nn.Sequential(*layers)

        # Move to device
        self.to(device)

        # Optimizer
        self.optimizer = optim.Adam(
            self.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Loss function
        self.criterion = nn.MSELoss()

        # Training stats
        self.train_losses = []
        self.val_losses = []

    def forward(self, state, action):
        """
        Forward pass

        Args:
            state: (batch_size, state_dim) or (state_dim,)
            action: (batch_size, action_dim) or (action_dim,)

        Returns:
            next_state: (batch_size, state_dim) or (state_dim,)
        """
        # Handle single samples
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)

        # Concatenate state and action
        x = torch.cat([state, action], dim=-1)

        # Predict delta or next state
        output = self.network(x)

        # If predicting delta, add to current state
        if self.predict_delta:
            next_state = state + output
        else:
            next_state = output

        return next_state

    def predict(self, state, action, numpy_output=True):
        """
        Predict next state (inference mode)

        Args:
            state: State (numpy array or tensor)
            action: Action (numpy array or tensor)
            numpy_output: Whether to return numpy array

        Returns:
            next_state: Predicted next state
        """
        self.eval()
        with torch.no_grad():
            # Convert to tensors if needed
            if isinstance(state, np.ndarray):
                state = torch.FloatTensor(state).to(self.device)
            if isinstance(action, np.ndarray):
                action = torch.FloatTensor(action).to(self.device)

            next_state = self.forward(state, action)

            if numpy_output:
                next_state = next_state.cpu().numpy()
                if next_state.shape[0] == 1:
                    next_state = next_state[0]

        return next_state

    def predict_n_steps(self, initial_state, actions, numpy_output=True):
        """
        Predict trajectory for multiple steps

        Args:
            initial_state: Initial state (numpy array or tensor)
            actions: Sequence of actions (N, action_dim)
            numpy_output: Whether to return numpy array

        Returns:
            states: Predicted states (N+1, state_dim) including initial state
        """
        self.eval()
        with torch.no_grad():
            # Convert to tensors
            if isinstance(initial_state, np.ndarray):
                state = torch.FloatTensor(initial_state).to(self.device)
            else:
                state = initial_state

            if isinstance(actions, np.ndarray):
                actions = torch.FloatTensor(actions).to(self.device)

            # Rollout
            states = [state]
            for action in actions:
                next_state = self.forward(state, action)
                states.append(next_state)
                state = next_state

            states = torch.stack(states)

            if numpy_output:
                states = states.cpu().numpy()

        return states

    def train_step(self, states, actions, next_states):
        """
        Single training step

        Args:
            states: (batch_size, state_dim)
            actions: (batch_size, action_dim)
            next_states: (batch_size, state_dim)

        Returns:
            loss: MSE loss value
        """
        self.train()

        # Convert to tensors
        if isinstance(states, np.ndarray):
            states = torch.FloatTensor(states).to(self.device)
        if isinstance(actions, np.ndarray):
            actions = torch.FloatTensor(actions).to(self.device)
        if isinstance(next_states, np.ndarray):
            next_states = torch.FloatTensor(next_states).to(self.device)

        # Forward pass
        predicted_next_states = self.forward(states, actions)

        # Compute loss
        loss = self.criterion(predicted_next_states, next_states)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def evaluate(self, states, actions, next_states):
        """
        Evaluate model on validation data

        Args:
            states: (batch_size, state_dim)
            actions: (batch_size, action_dim)
            next_states: (batch_size, state_dim)

        Returns:
            loss: Validation loss
        """
        self.eval()
        with torch.no_grad():
            # Convert to tensors
            if isinstance(states, np.ndarray):
                states = torch.FloatTensor(states).to(self.device)
            if isinstance(actions, np.ndarray):
                actions = torch.FloatTensor(actions).to(self.device)
            if isinstance(next_states, np.ndarray):
                next_states = torch.FloatTensor(next_states).to(self.device)

            # Forward pass
            predicted_next_states = self.forward(states, actions)

            # Compute loss
            loss = self.criterion(predicted_next_states, next_states)

        return loss.item()

    def save(self, filepath):
        """
        Save model checkpoint

        Args:
            filepath: Path to save model
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'predict_delta': self.predict_delta,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }, filepath)

    def load(self, filepath):
        """
        Load model checkpoint

        Args:
            filepath: Path to load model from
        """
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])

    def get_num_parameters(self):
        """Return total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
