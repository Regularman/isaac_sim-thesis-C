# Melvin's Thesis - Getting Started

## Getting started

1. Create virtual python environment https://isaac-sim.github.io/IsaacLab/main/source/setup/quickstart.html
2. run `./isaaclab.sh -p pip install skrl` to install the skrl package in the virtual python package
3. replace the skrl code with the package sent in the thesis group-chat. The reason being that I have editted this skrl package to add an lstm_eval funciton to runner. 
4. install other dependencies such as gymnasium and pytorch

## IsaacSim Environment

I will try to outline the codeflow of my IsaacSim handoff code as best as I could in this file. Each file that is relevant to the code will be stepped through in this handoff process.

## ./thesis_work/train.py

This is where the main handoff happens. You can train the model with 

`./isaaclab.sh -p -m thesis_work.train --task Isaac-Betaflight-Direct-v0 --headless`

The result of the training will be placed into a `./Handoffs/Y-M-D-H` folder, with the final ppo_model and the wind estimator after each epoch.

The reward and loss results will be in `./Videos/play`

## ./thesis_work/betaflight_env.py

_get_observation_() is where the wind estimation happens. It uses a mask created through self.dist to determine which environments are using ground truth and which are using estimated wind. self.dist is changed after every epoch in the handoff training.

## ./thesis_work/play.py

Before testing, you have to move the latest wind_estimator lstm model and ppo_model file into `./Handoffs`, named as `wind_model.pth` and `ppo_model.pt` respectively. To clarify, the relative path from root should be `./Handoffs/wind_model.pth` and `./Handoffs/ppo_model.pt`.

You can then test through the following code.

`./isaaclab.sh -p -m thesis_work.play --task Isaac-Betaflight-Direct-v0 --num_envs 1 --checkpoint ./Handoffs/ppo_model.pt`

The results will be in `./Videos/play`

## ./thesis_work/wind_model/wind_estimator.py

This is where the data from runner.run(mode='lstm_eval') is processed. In generate_training_batch() and train_optimised()

# Changes made to skrl file

I changed code in the following places
- `/skrl/utils/runner/torch/runner.py` to add the `lstm_eval` option in the run() function
- `/skrl/trainers/sequential.py` to add the `lstm_eval` function. This is just the normal run, but each environment does not reset. This code will lead to self.single_agent_eval, which steps through the actions and observations of the drone in the envrionment to produce the resulting training data






