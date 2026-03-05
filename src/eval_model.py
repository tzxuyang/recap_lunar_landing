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
from utils import render, run_policy_episode

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEST_EPISODES = 1000

if __name__=="__main__":
    test_env = gym.make("LunarLander-v3", render_mode='rgb_array')
    test_env._max_episode_steps = 700

    value_model = ValueNet(num_obs=8, num_layers=3, num_act=4)
    value_model.load_state_dict(torch.load('models/value_net.pth'))
    value_model.to(device)
    value_model.eval()

    policy_model = PolicyNet(num_obs=8, num_layers=3, num_act=4)
    policy_model.load_state_dict(torch.load('models/policy_net.pth'))
    policy_model.to(device)
    policy_model.eval()
    steps_list = []
    rewards_list = []
    success_count = 0
    test_episodes = TEST_EPISODES
    for i in range(test_episodes):
        _, rewards, _ = run_policy_episode(test_env, policy_model, None, False)
        # print(f"episode {i} reward size is: {len(rewards)} and last reward is {rewards[-1]} and reward sum is {sum(rewards)}")
        if rewards[-1] == 100:
            success_count += 1
        steps_list.append(len(rewards))
        rewards_list.append(sum(rewards))
    print(f"Base model success rate is: {success_count/test_episodes}")
    print(f"Base average steps is: {sum(steps_list)/len(steps_list)}")


    policy_model = PolicyNet(num_obs=8, num_layers=3, num_act=4)
    policy_model.load_state_dict(torch.load('models/policy_net_sft.pth'))
    policy_model.to(device)
    policy_model.eval()
    steps_list = []
    rewards_list = []
    success_count = 0
    test_episodes = TEST_EPISODES
    for i in range(test_episodes):
        _, rewards, _ = run_policy_episode(test_env, policy_model, None, False)
        # print(f"episode {i} reward size is: {len(rewards)} and last reward is {rewards[-1]} and reward sum is {sum(rewards)}")
        if rewards[-1] == 100:
            success_count += 1
        steps_list.append(len(rewards))
        rewards_list.append(sum(rewards))
    print(f"SFT model success rate is: {success_count/test_episodes}")
    print(f"SFT average steps is: {sum(steps_list)/len(steps_list)}")
    

    policy_model = PolicyNet(num_obs=8, num_layers=3, num_act=4)
    policy_model.load_state_dict(torch.load('models/policy_net_rl.pth'))
    policy_model.to(device)
    policy_model.eval()
    steps_list = []
    rewards_list = []
    success_count = 0
    test_episodes = TEST_EPISODES
    for i in range(test_episodes):
        _, rewards, _ = run_policy_episode(test_env, policy_model, None, False)
        # print(f"episode {i} reward size is: {len(rewards)} and last reward is {rewards[-1]} and reward sum is {sum(rewards)}")
        if rewards[-1] == 100:
            success_count += 1
        steps_list.append(len(rewards))
        rewards_list.append(sum(rewards))
    print(f"RL model success rate is: {success_count/test_episodes}")
    print(f"RL average steps is: {sum(steps_list)/len(steps_list)}")
    # print(values)

    test_env = gym.make("LunarLander-v3", render_mode='human')
    frames, rewards, values = run_policy_episode(test_env, policy_model, value_model, True)
    # render(frames, test_env)
    plt.figure()
    plt.plot(values)
    plt.show()
