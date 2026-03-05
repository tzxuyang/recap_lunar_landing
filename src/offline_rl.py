import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel
from models import PolicyNet, ValueNet, ValueNetOnline
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

import gymnasium as gym
from gymnasium import logger as gymlogger
# from gym.wrappers import Monitor
# gymlogger.set_level(40) #error only
import numpy as np
import logging
import pandas as pd
import random

from pyvirtualdisplay import Display
from gym.envs.box2d.lunar_lander import heuristic
from utils import render, run_policy_episode, weighted_shuffle, partial_shuffle

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VALUE_BATCH_SIZE = 256
POLICY_BATCH_SIZE = 512
NUM_EPOCHS_VALUE = 4
NUM_EPOCHS_POLICY = 2

def plot_value_trend(value_model, df_sorted, episode):
    value_model.value_net.eval()
    observations = df_sorted[df_sorted['episode_new'] == episode]['observations'].tolist()
    rewards = df_sorted[df_sorted['episode_new'] == episode]['rewards'].tolist()
    values = []
    for observation in observations:
        value = value_model.value_net.net(torch.tensor(observation, dtype=torch.float32).to(device).unsqueeze(0))
        values.append(value.item())
    # print(values_list)
    plt.figure()
    if rewards[-1] == 100:
        plt.title('value function of successful episode')
    else:
        plt.title('value function of failed episode')
    plt.plot(values)


def train_value_function_batch(
    env,
    df_episodes,
    num_epoch=NUM_EPOCHS_VALUE,
    value_learning_rate = 0.001,
    num_layers = 3
):
    # Initiate the learning agent
    value_model = ValueTrain(n_obs = env.observation_space.shape[0],
               action_space = env.action_space,
               value_learning_rate = value_learning_rate,
               discount = 0.995,
               num_layers = num_layers
               )

    num_episodes = max(df_sorted['episode_new']) + 1

    observations_set = torch.empty(0, 8, dtype=torch.float32)
    returns_set = torch.empty(0, dtype=torch.float32)

    # Create the TensorDataset
    for episode in range(num_episodes-1, 0, -1):
        # select action
        observations = df_episodes[df_episodes['episode_new'] == episode]['observations'].tolist()
        actions = df_episodes[df_episodes['episode_new'] == episode]['actions'].tolist()
        rewards = df_episodes[df_episodes['episode_new'] == episode]['rewards'].tolist()

        # print(rewards[-1])

        # Store transition in memory
        value_model.observe(observations, actions, rewards)
        returns = value_model.get_returns()

        observations_set = torch.cat((observations_set, torch.tensor(observations, dtype = torch.float32)), dim=0)
        returns_set = torch.cat((returns_set, torch.tensor(returns, dtype = torch.float32)), dim=0)

    dataset = TensorDataset(observations_set, returns_set)
    dataloader = DataLoader(dataset, batch_size=VALUE_BATCH_SIZE, shuffle=True)

    # Train value net with batches
    iter = 0
    for _ in range(num_epoch):
        for batch_observations, batch_returns in dataloader:
            batch_observations = batch_observations.to(device)
            batch_returns = batch_returns.to(device)

            value_model.value_optimizer.zero_grad()
            outputs = value_model.value_net.net(batch_observations).squeeze()
            loss_value = value_model.value_loss(outputs, batch_returns).mean()
            loss_value.backward()
            value_model.value_optimizer.step()

            if iter % 100 == 0:
                print(f"current iteration is: [{iter}/{len(dataloader)*num_epoch}] and loss is {loss_value.item()}")

            iter += 1

    return value_model

def train_policy_batch(
    env,
    policy_net,
    value_net,
    df_episodes,
    model_path,
    num_epoch=NUM_EPOCHS_POLICY,
    policy_learning_rate = 0.002,
    num_layers = 3,
    rl = True,
):
    # Initiate the learning agent
    policy_model = PolicyTrain(policy_net, value_net, n_obs = env.observation_space.shape[0],
               action_space = env.action_space,
               policy_learning_rate = policy_learning_rate,
               discount = 0.995,
               num_layers = num_layers
               )
    
    rewards_sum = []
    num_episodes = max(df_sorted['episode_new']) + 1

    observations_set = torch.empty(0, 8, dtype=torch.float32)
    actions_set = torch.empty(0, dtype=torch.float32)
    values_set = torch.empty(0, dtype=torch.float32)
    values_next_set = torch.empty(0, dtype=torch.float32)
    observations_set.to(device)
    actions_set.to(device)
    values_set.to(device)
    values_next_set.to(device)

    # Create policy dataset, only use successful episodes for training
    for episode in range(num_episodes):
        # select action
        observations = df_episodes[df_episodes['episode_new'] == episode]['observations'].tolist()
        actions = df_episodes[df_episodes['episode_new'] == episode]['actions'].tolist()
        rewards = df_episodes[df_episodes['episode_new'] == episode]['rewards'].tolist()

        if rewards[-1] != 100:  # check if landing is successful
            continue

        values = policy_model.value_net.net(torch.tensor(observations, dtype = torch.float32).to(device)).squeeze()
        values_next = torch.cat((values[1:], torch.tensor([0.0]).to(device)))

        # Store transition in memory
        policy_model.observe(observations, actions, rewards)
        observations_set = torch.cat((observations_set, torch.tensor(observations, dtype = torch.float32)), dim=0)
        actions_set = torch.cat((actions_set, torch.tensor(actions, dtype = torch.long)), dim=0)
        values_set = torch.cat((values_set.to(device), values.to(device)), dim=0)
        values_next_set = torch.cat((values_next_set.to(device), values_next.to(device)), dim=0)
        # train

    dataset = TensorDataset(observations_set, actions_set, values_set, values_next_set)
    dataloader = DataLoader(dataset, batch_size=POLICY_BATCH_SIZE, shuffle=True)

    iter = 0
    # Train value net with batches
    for _ in range(num_epoch):
        for batch_observations, batch_actions, batch_values, batch_values_next in dataloader:
            batch_observations = batch_observations.to(device)
            batch_actions = batch_actions.to(device)

            with torch.no_grad():
                # Calculate temporal advantage, not that reward is normalized by (1-gamma) to keep it in a similar scale as value function output, and advantage is clipped to be between 0 and 0.2 to prevent large updates
                reward = -1 * (1 - policy_model.gamma)
                advantage = torch.tensor((reward - batch_values + policy_model.gamma * batch_values_next), dtype=torch.float32)
                advantage = advantage.to(device)
                advantage = (advantage - advantage.mean()) / advantage.std()
                advantage = torch.clamp(advantage, min=0)
            
            policy_model.policy_optimizer.zero_grad()
            outputs = policy_model.policy_net.net(batch_observations)
            policy_loss = policy_model.policy_loss(outputs, batch_actions.long())

            if rl:
                weighted_loss = (policy_loss * advantage).mean()
            else:
                weighted_loss = policy_loss.mean()
            
            weighted_loss.backward()       
            policy_model.policy_optimizer.step()
            policy_model.ema_model.update_parameters(policy_model.policy_net)

            if iter % 10 == 0:
                _, rewards, _ = run_policy_episode(env, policy_model.policy_net, None, False)
                rewards_sum.append(sum(rewards))

            if iter % 100 == 0:
                # test
                print(f"current iteration is: [{iter}/{len(dataloader)*num_epoch}] and last reward is {rewards[-1]} and reward sum is {sum(rewards)} and loss is {weighted_loss.item()}")
            iter += 1

    policy_model.save_model(model_path)

    return policy_model, rewards_sum

class ValueTrain(object):
    def __init__(self, n_obs, action_space, value_learning_rate,
                discount, num_layers = 3):

        self.n_obs = n_obs # size of the state, 8 DOFs, each is a continous observation
        self.n_act = action_space.n  # number of actions

        self.vlr = value_learning_rate
        self.gamma = discount # discount factor
        self.num_layers = num_layers
        self.prev_mean_num = 0
        self.prev_mean_den = 0
        self.epoch = 0
        self.features = torch.empty(1, 8)
        self.values = torch.empty(1)

        # build network
        self._build_network()

        # self.value_loss = nn.MSELoss()
        self.value_loss = F.smooth_l1_loss
        self.value_optimizer = optim.Adam(self.value_net.net.parameters(), lr=value_learning_rate)

        self.episode_observations, self.episode_actions = [], []

    def observe(self, states, actions, rewards):
        self.episode_observations = states
        self.episode_actions = actions
        self.episode_rewards = rewards
    
    def get_returns(self):
        """Process episode rewards and return the discounted episode returns at each step in the episode."""
        if self.episode_rewards[-1] == 100:
            returns = [0]
        else:
            returns = [-(1/(1-self.gamma))]
    
        for r in reversed(self.episode_observations[:-1]):
            g = -1 + returns[-1] * self.gamma
            returns.append(g)

        return np.array(returns[::-1])*(1-self.gamma)
    
    def _build_network(self):
        """Takes observations as inputs and has a policy distribution as output"""
        # Value network
        self.value_net = ValueNet(self.n_obs, self.num_layers, self.n_act)
        self.value_net.to(device)

    def save_model(self, value_path):
        torch.save(self.value_net.state_dict(), value_path)

class PolicyTrain(object):
    def __init__(self, policy_net, value_net, n_obs, action_space, policy_learning_rate,
                discount, baseline = None, num_layers = 3):

        self.n_obs = n_obs # size of the state, 8 DOFs, each is a continous observation
        self.n_act = action_space.n  # number of actions

        self.plr = policy_learning_rate
        self.gamma = discount # discount factor
        self.num_layers = num_layers
        self.prev_mean_num = 0
        self.prev_mean_den = 0
        self.epoch = 0
        self.features = torch.empty(1, 8)
        self.values = torch.empty(1)
        self.mode = baseline  # None, simple, adaptive

        # build network
        self.policy_net = policy_net
        self.policy_net.to(device)
        ema_avg_fn = lambda avg_model_param, model_param, num_averaged: (0.999 * avg_model_param + (1 - 0.999) * model_param)
        self.ema_model = AveragedModel(self.policy_net, avg_fn=ema_avg_fn)
        self.value_net = value_net
        self.value_net.to(device)
        self.value_net.eval()
        
        self.policy_loss = nn.CrossEntropyLoss(reduction='none')
        self.policy_optimizer = optim.Adam(self.policy_net.net.parameters(), lr=policy_learning_rate)

        self.episode_observations, self.episode_actions = [], []

    def observe(self, states, actions, rewards):
        self.episode_observations=states
        self.episode_actions=actions
        self.episode_rewards = rewards
    
    def get_returns(self):
        """Process episode rewards and return the discounted episode returns at each step in the episode."""
        if self.episode_rewards[-1] == 100:
            returns = [0]
        else:
            returns = [-(1/(1-self.gamma))]

        for r in reversed(self.episode_observations[:-1]):
            g = -1 + returns[-1] * self.gamma
            returns.append(g)

        return np.array(returns[::-1])*(1-self.gamma)
    
    def _build_network(self):
        """Takes observations as inputs and has a policy distribution as output"""
        # Policy network
        ema_avg_fn = lambda avg_model_param, model_param, num_averaged: (0.999 * avg_model_param + (1 - 0.999) * model_param)
        self.ema_model = AveragedModel(self.policy_net, avg_fn=ema_avg_fn)

    def save_model(self, policy_path):
        torch.save(self.policy_net.state_dict(), policy_path)

if __name__ == "__main__":
    # Load parquet file
    df_episodes = pd.read_parquet('data/episodes_collection.parquet')
    # sort the episodes by length and step, and assign new episode numbers based on the sorted order
    df_sorted = df_episodes.sort_values(by=['length', 'episode', 'step'])
    df_sorted['episode_new'] = df_sorted.groupby(['length', 'episode']).ngroup()

    # Train the value net
    discrete_env = gym.make("LunarLander-v3", render_mode='rgb_array')
    discrete_env._max_episode_steps = 500
    print("-------------------------------------------Train Value Net--------------------------------------------------------")
    value_model = train_value_function_batch(discrete_env, df_sorted, num_epoch=3, value_learning_rate = 0.0008, num_layers = 3)
    # value_model = train_value_function(discrete_env, df_sorted, value_learning_rate = 0.001, num_layers = 3)
    value_model.save_model('models/value_net.pth')

    # Check the value net result
    plot_value_trend(value_model, df_sorted, episode=150)
    plot_value_trend(value_model, df_sorted, episode=2000)
    

    # Train the policy net
    policy_net = PolicyNet(num_obs=8, num_layers=3, num_act=4)
    policy_net.load_state_dict(torch.load('models/policy_net.pth'))
    policy_net.to(device)
    print("---------------------------------------------------SFT-----------------------------------------------------------")
    policy_model, reward_sum = train_policy_batch(discrete_env, policy_net, value_model.value_net, df_sorted, model_path='models/policy_net_sft.pth', num_epoch = 4, policy_learning_rate = 0.0002, num_layers = 3, rl = False)
    policy_net = PolicyNet(num_obs=8, num_layers=3, num_act=4)
    policy_net.load_state_dict(torch.load('models/policy_net_sft.pth'))
    policy_net.to(device)
    print("----------------------------------------------------RL-----------------------------------------------------------")
    policy_model, reward_sum = train_policy_batch(discrete_env, policy_net, value_model.value_net, df_sorted, model_path='models/policy_net_rl.pth', num_epoch = 10, policy_learning_rate = 0.00002, num_layers = 3, rl = True)
    x1 = [i for i in range(len(reward_sum))]
    plt.figure()
    window_size = 10
    filter_window = np.ones((window_size, ))/window_size
    reward_filter = np.convolve(reward_sum, filter_window,  mode='same')
    plt.plot(x1, reward_sum, 'r-.')
    
    # Test the trained policy
    policy_model.policy_net.eval()
    test_env = gym.make("LunarLander-v3", render_mode='human')
    test_env._max_episode_steps = 700
    episode, rewards, values = run_policy_episode(test_env, policy_model.policy_net, value_model.value_net)
    print(f"reward size is: {len(rewards)} and last reward is {rewards[-1]}")
    plt.figure()
    plt.plot(values)
    plt.show()