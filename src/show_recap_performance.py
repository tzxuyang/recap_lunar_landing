import torch
from models import PolicyNet, ValueNet, ValueNetOnline
import matplotlib.pyplot as plt

import gymnasium as gym
# from gym.wrappers import Monitor
# gymlogger.set_level(40) #error only
from utils import run_policy_episode

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEST_EPISODES = 9

if __name__=="__main__":
    test_env = gym.make("LunarLander-v3", render_mode='human')
    test_env._max_episode_steps = 700

    value_model = ValueNet(num_obs=8, num_layers=3, num_act=4)
    value_model.load_state_dict(torch.load('models/value_net.pth'))
    value_model.to(device)
    value_model.eval()    

    policy_model = PolicyNet(num_obs=8, num_layers=3, num_act=4)
    policy_model.load_state_dict(torch.load('models/policy_net_rl.pth'))
    policy_model.to(device)
    policy_model.eval()
    steps_list = []
    rewards_list = []
    success_count = 0
    test_episodes = TEST_EPISODES

    ncols = 3
    nrows = (TEST_EPISODES + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(10, 10))
    for i in range(test_episodes):
        frames, rewards, values = run_policy_episode(test_env, policy_model, value_model, True)
        # print(f"episode {i} reward size is: {len(rewards)} and last reward is {rewards[-1]} and reward sum is {sum(rewards)}")
        if rewards[-1] == 100:
            success_count += 1
        steps_list.append(len(rewards))
        rewards_list.append(sum(rewards))
        
        ax = axs[i // ncols, i % ncols]
        ax.plot(values)
        ax.set_title(f"Episode {i} values trend, Final reward: {rewards[-1]}")
        ax.set_xlabel("Steps")
        ax.set_ylabel("Value")
        ax.set_ylim(-1, 0)
        ax.grid()

    print(f"RL model success rate is: {success_count/test_episodes}")
    print(f"RL average steps is: {sum(steps_list)/len(steps_list)}")
    plt.show()