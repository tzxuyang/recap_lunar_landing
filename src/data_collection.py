import torch
import torch.nn as nn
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

from pyvirtualdisplay import Display
from gym.envs.box2d.lunar_lander import heuristic

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_experiment(
    env,
    num_episodes,
    policy_learning_rate = 0.001,
    value_learning_rate = 0.001,
    baseline = None,
    num_layers = 3,
    mean_decay = 0.1
):
    # Initiate the learning agent
    agent = RLAgentOnline(n_obs = env.observation_space.shape[0],
               action_space = env.action_space,
               policy_learning_rate = policy_learning_rate,
               value_learning_rate = value_learning_rate,
               discount = 0.995,
               baseline = baseline,
               num_layers = num_layers,
               mean_decay = mean_decay)

    rewards_sum = []
    episode_observations_collection, episode_actions_collection, episode_rewards_collection = [], [], []

    plt.figure()
    for episode in range(1, num_episodes+1):
        observation = env.reset()
        observation = observation[0]
        episode_reward = 0
        done = False
        reward_debug_list = []

        if episode % 100 == 0:
            print(f"------------------------episode {episode} ----------------------------------------")

        while not done:
            # select action
            action = agent.decide(observation)

            # Take action in the environment
            next_observation, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store transition in memory
            agent.observe(observation, action, reward, next_observation, done)

            # Update states
            observation = next_observation
            episode_reward += reward
            reward_debug_list.append(reward)

            # train
            if done:
                if terminated:
                    if episode < 3000:
                        agent.save_model(f'models/policy_net.pth')
                    episode_observations_collection.append(agent.episode_observations)
                    episode_actions_collection.append(agent.episode_actions)
                    episode_rewards_collection.append(agent.episode_rewards)
                agent.train()
            
        rewards_sum.append(episode_reward)
        # print(f"episode steps: {len(reward_debug_list)}")
        if episode % 100 == 0:
            print(f"current episode is: [{episode}/{num_episodes}] and reward is {episode_reward}")

    plt.plot(rewards_sum)
            
    return agent, rewards_sum, episode_observations_collection, episode_actions_collection, episode_rewards_collection

class RLAgentOnline(object):

    def __init__(self, n_obs, action_space, policy_learning_rate, value_learning_rate,
                discount, baseline = None, num_layers = 3, mean_decay = 0.1):

        self.n_obs = n_obs # size of the state, 8 DOFs, each is a continous observation
        self.n_act = action_space.n  # number of actions

        self.plr = policy_learning_rate
        self.vlr = value_learning_rate
        self.gamma = discount # discount factor
        self.num_layers = num_layers
        self.mean_decay = mean_decay
        self.prev_mean_num = 0
        self.prev_mean_den = 0
        self.epoch = 0
        self.features = torch.empty(1, 8)
        self.values = torch.empty(1)
        self.mode = baseline  # None, simple, adaptive

        # build network
        self._build_network()
        
        self.policy_loss = nn.CrossEntropyLoss(reduction='none')
        self.policy_optimizer = optim.Adam(self.policy_net.net.parameters(), lr=policy_learning_rate)

        self.value_loss = nn.MSELoss()
        self.value_optimizer = optim.Adam(self.value_net.net.parameters(), lr=value_learning_rate)

        self.episode_observations, self.episode_actions, self.episode_rewards, self.episode_next_observations, self.done = [], [], [], [], []

    def observe(self, state, action, reward, next_state, done):
        self.episode_observations.append(state)
        self.episode_actions.append(action)
        self.episode_rewards.append(reward)
        self.episode_next_observations.append(next_state)
        self.done.append(done)

    def decide(self, state):
        # create the input
        batch_input = torch.tensor(state, dtype=torch.float32)
        batch_input = batch_input.to(device)
        self.policy_net.eval()
        # compute the policy network output
        with torch.no_grad():
            output = self.policy_net.net(batch_input)
            action_probs = torch.softmax(output, dim=-1).squeeze(0)
        # sample action from the output distribution of the policy network
        chosen_action = np.random.choice(self.n_act, p = action_probs.cpu().detach().numpy())

        if (state[6] == 1 or state[7] == 1) and abs(state[5])<0.1:
            chosen_action = 0
        
        return chosen_action

    def train(self):
        """The accumulated episode observations, actions and discounted reward should be fed into the network and used for training
        Use the _get_returns function to first turn the episode rewards into discounted returns"""

        ## train policy net
        inputs = torch.tensor(self.episode_observations, dtype=torch.float32)
        done = torch.tensor(self.done, dtype=torch.int)
        returns = torch.tensor(self._get_returns(), dtype=torch.float32)
        returns = returns.to(device)
        inputs = inputs.to(device)
        done = done.to(device)
        
        if self.mode == None:
            baseline = 0
            diff = torch.tensor((returns - baseline), dtype=torch.float32)
        # train base policy and value net 2 (not use value net 2)
        else:
            baseline = self.value_net.net(inputs)
            with torch.no_grad():
                diff = torch.tensor((returns - baseline), dtype=torch.float32)
                diff = diff.to(device)

        targets = torch.tensor(self.episode_actions, dtype=torch.long)
        targets = targets.to(device)
        
        # Train the policy network
        self.policy_optimizer.zero_grad()
        outputs = self.policy_net.net(inputs)
        outputs.to(device)
        loss = self.policy_loss(outputs, targets)

        weighted_loss = (loss * diff).mean()
        
        weighted_loss.backward()       
        self.policy_optimizer.step()
        self.ema_model.update_parameters(self.policy_net)

        ## train value net
        # compute output for current states
        self.value_optimizer.zero_grad()
        outputs = self.value_net.net(inputs)
        loss_value = self.value_loss(outputs.squeeze(), returns)
        loss_value.backward()
        self.value_optimizer.step()

        self.episode_observations, self.episode_actions, self.episode_rewards, self.episode_next_observations, self.done = [], [], [], [], []
        self.epoch += 1
        
    def _get_returns(self):
        """Process episode rewards and return the discounted episode returns at each step in the episode."""
        # print(f"episode reward list: {self.episode_rewards}")
        # print(f"episode reward sum calculated is {sum(self.episode_rewards)}")
        returns = [self.episode_rewards[-1]]

        # Recursively compute the discoutned rewards
        for r in reversed(self.episode_rewards[:-1]):
            g = r + returns[-1] * self.gamma
            returns.append(g)

        # Invert the array of returns
        return np.array(returns[::-1])
    
    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def _build_network(self):
        """Takes observations as inputs and has a policy distribution as output"""
        
        # Policy network
        self.policy_net = PolicyNet(self.n_obs, self.num_layers, self.n_act)
        self.policy_net.to(device)
        ema_avg_fn = lambda avg_model_param, model_param, num_averaged: (0.999 * avg_model_param + (1 - 0.999) * model_param)
        self.ema_model = AveragedModel(self.policy_net, avg_fn=ema_avg_fn)
        
        # Value network
        self.value_net = ValueNetOnline(self.n_obs, self.num_layers, self.n_act)
        self.value_net.to(device)


    def save_model(self, policy_path):
        torch.save(self.policy_net.state_dict(), policy_path)


if __name__=="__main__":
    discrete_env = gym.make("LunarLander-v3", render_mode='rgb_array')
    discrete_env._max_episode_steps = 500
    num_episodes = 5000
    df_episodes = pd.DataFrame(columns=['episode', 'step', 'observations', 'actions', 'rewards', 'length'])

    # # agent, reward = run_experiment(discrete_env, num_episodes, 0.002)
    agent, reward, episode_observations, episode_actions, episode_rewards = run_experiment(discrete_env, num_episodes, policy_learning_rate=0.002, value_learning_rate=0.002, baseline='adaptive')

    print(f"len of episode_observations is {len(episode_observations)} action is {len(episode_actions)} rewards is {len(episode_rewards)}")
    # print(episode_observations[0])

    for i in range(len(episode_observations)):
        dataframe = pd.DataFrame({
            'episode': [i]*len(episode_observations[i]),
            'step': [j for j in range(len(episode_observations[i]))],
            'observations': episode_observations[i],
            'actions': episode_actions[i],
            'rewards': episode_rewards[i],
            'length': [len(episode_observations[i])]*len(episode_observations[i])
        })
        df_episodes = pd.concat([df_episodes, dataframe])
    
    print(f"shape of df_episodes is {df_episodes.shape}")
    print(df_episodes.head())
    print(max(df_episodes['episode']))
    df_episodes.to_parquet('data/episodes_collection.parquet')

    x1 = [i for i in range(len(reward))]
    plt.figure()
    window_size = 10
    filter_window = np.ones((window_size, ))/window_size
    reward1_filter = np.convolve(reward, filter_window,  mode='same')
    plt.plot(x1, reward, 'r-.')
    plt.plot(x1, reward1_filter, 'b')
    plt.show()
