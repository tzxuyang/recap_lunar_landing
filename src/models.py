import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel
import logging
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PolicyNet(nn.Module):
    def __init__(self, num_obs, num_layers, num_act):
        super().__init__()
        self.n_act = num_act
        layers = []
        input_size = num_obs
        hidden_layers = 32
        for _ in range(num_layers):
            layers.append(nn.Linear(input_size, hidden_layers))
            layers.append(nn.ReLU())
            input_size = hidden_layers
        layers.append(nn.Linear(hidden_layers, num_act))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def sample_action(self, state):
        batch_input = torch.tensor(state, dtype=torch.float32)
        batch_input = batch_input.to(device)
        # compute the policy network output
        with torch.no_grad():
            output = self.forward(batch_input)
            action_probs = torch.softmax(output, dim=-1)
        chosen_action = np.random.choice(self.n_act, p = action_probs.cpu().detach().numpy())
        
        return chosen_action

    def save_model(self, file_path):
        torch.save(self.state_dict(), file_path)
        logging.info(f"Model saved to {file_path}")

class ValueNetOnline(nn.Module):
    def __init__(self, num_obs, num_layers, num_act):
        super().__init__()
        self.n_act = num_act
        layers = []
        input_size = num_obs
        hidden_layers = 32
        for _ in range(num_layers):
            layers.append(nn.Linear(input_size, hidden_layers))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=0.1))
            input_size = hidden_layers 
            hidden_layers = input_size // 2
        layers.append(nn.Linear(input_size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def get_value(self, state):
        batch_input = torch.tensor(state, dtype=torch.float32)
        # compute the policy network output
        with torch.no_grad():
            output = self.forward(batch_input)
            value = output.detach().numpy().tolist()

        return value[0]

    def save_model(self, file_path):
        torch.save(self.state_dict(), file_path)
        logging.info(f"Model saved to {file_path}")

class ValueNet(nn.Module):
    def __init__(self, num_obs, num_layers, num_act):
        super().__init__()
        self.n_act = num_act
        layers = []
        input_size = num_obs
        hidden_layers = 64
        for _ in range(num_layers):
            layers.append(nn.Linear(input_size, hidden_layers))
            layers.append(nn.BatchNorm1d(hidden_layers))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=0.1))
            input_size = hidden_layers 
            hidden_layers = input_size // 2
        layers.append(nn.Linear(input_size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def get_value(self, state):
        batch_input = torch.tensor(state, dtype=torch.float32)
        # compute the policy network output
        with torch.no_grad():
            output = self.forward(batch_input)
            value = output.detach().numpy().tolist()

        return value[0]

    def save_model(self, file_path):
        torch.save(self.state_dict(), file_path)
        logging.info(f"Model saved to {file_path}")