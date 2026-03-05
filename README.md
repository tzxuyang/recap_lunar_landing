# Setup environment
```
conda create -n recap python=3.11.14
conda activate recap
pip install -r requirements.txt
pip install --upgrade gymnasium
pip install gymnasium[box2d]
```

# Collect lunar landing data
* Use simple DDPG RL method to run lunar landing experiment. Collect both successful and failed trials
``` 
python src/data_collection.py
```
* All the episodes are saved in "data/episodes_collection.parquet", with following columns
'episode': episode index,
'step': step index in each episode,
'observations': agent states,
'actions': agent action,
'rewards': agent reward of each state. Note this reward is not really used, only to tell whether the episode succeed (100) or failed (-100),
'length': number of steps in each episode

# Train value function and policy
```
python src/offline_rl.py
```
## Train value net
* Use both successful and failed trails to train, this is very critical!!!
* value target when success:
    value_lst = 0
    value_t = -1 + value_t+1 * gamma
* value target when failed:
    value_lst = -1/(1-self.gamma)
    value_t = -1 + value_t+1 * gamma
* Loss function
    Smooth_l1_loss

## Train policy net with SFT
* Only use successful data
* Loss function
    CrossEntropyLoss

## Train policy net with RECAP RL
* Only use successful data
* Advantage:
```
reward = -1 * (1 - policy_model.gamma)
advantage = torch.tensor((reward - batch_values + policy_model.gamma * batch_values_next), dtype=torch.float32)
advantage = advantage.to(device)
advantage = (advantage - advantage.mean()) / advantage.std()
advantage = torch.clamp(advantage, min=0)
```
* Loss function
    weighted_loss = (CrossEntropyLoss * advantage).mean()

# Evaluate SFT model, RL model
```
python src/eval_model.py
```
* SFT model
  * success rate: 0.798
  * steps: 299.688

* RL model
  * success rate: 0.958
  * steps: 274.803

# Visual RECAP result
```
python src/show_recap_performance.py
```