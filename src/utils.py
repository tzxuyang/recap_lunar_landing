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
import random

from pyvirtualdisplay import Display
from gym.envs.box2d.lunar_lander import heuristic
from matplotlib.animation import FuncAnimation
from pyvirtualdisplay import Display
from IPython.display import HTML, clear_output

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_policy_episode(env, policy_net, value_net=None, render = True):
    frames = []
    rewards = []
    values = []
    observation = env.reset()
    observation = observation[0]
    done = False
    step = 0
    while not done:
        # frames.append(env.render(mode='rgb_array'))
        if render:
            frames.append(env.render())
        action = policy_net.sample_action(observation)
        # action = env.action_space.sample() # random policy
        if value_net is not None:
            value = value_net.net(torch.tensor(observation, dtype=torch.float32).to(device).unsqueeze(0))
        else:
            value = torch.tensor(0)
        if (observation[6] == 1 or observation[7] == 1) and abs(observation[5])<0.1:
            action = 0
        # observation, reward, done, info = env.step(action)
        observation, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        values.append(value.item())
        done = terminated or truncated
        step += 1
    return frames, rewards, values

def render(episode, env): 
    fig = plt.figure()
    img = plt.imshow(env.render())
    plt.axis('off')

    def animate(i):
        img.set_data(episode[i])
        return img,

    anim = FuncAnimation(fig, animate, frames=len(episode), interval=24, blit=True)
    
    plt.close(fig)
    # !rm None0000000.png
    
    return anim

def weighted_shuffle(data_list, orderliness=0.75):
    """
    Shuffle a list with a tendency to retain its original ordering.
    Higher 'orderliness' value means less shuffling.
    """
    # Create tuples of (weighted_random_key, original_value)
    # The key combines original index with randomness
    pairs = []
    for index, value in enumerate(data_list):
        # The key is a combination of original index (weighted) and a random value
        random_key = orderliness * index + random.gauss(0, 1)
        pairs.append((random_key, value))
    
    # Sort the list of pairs based on the generated keys
    pairs.sort()
    
    # Extract the values in their new order
    shuffled_list = [p[1] for p in pairs]
    return shuffled_list

def partial_shuffle(list, factor=5):
    """Performs a partial shuffle by swapping 'factor' number of times."""
    for _ in range(factor):
        a = random.randint(0, len(list) - 1)
        b = random.randint(0, len(list) - 1)
        list[b], list[a] = list[a], list[b]
    return list