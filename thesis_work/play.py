# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to play a checkpoint of an RL agent from skrl.

Visit the skrl documentation (https://skrl.readthedocs.io) to see the examples structured in
a more user-friendly way.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
import matplotlib.pyplot as plt
import numpy as np
from thesis_work.wind_model.wind_estimator import LSTM_wind_estimator

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from skrl.")
parser.add_argument("--video", action="store_true", default=True, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=500, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent",
    type=str,
    default=None,
    help=(
        "Name of the RL agent configuration entry point. Defaults to None, in which case the argument "
        "--algorithm is used to determine the default agent configuration entry point."
    ),
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="The ML framework used for training the skrl agent.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="The RL algorithm used for training the skrl agent.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import random
import time
import torch

import skrl
from packaging import version

# check for minimum supported skrl version
SKRL_VERSION = "1.4.3"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    exit()

if args_cli.ml_framework.startswith("torch"):
    from skrl.utils.runner.torch import Runner
elif args_cli.ml_framework.startswith("jax"):
    from skrl.utils.runner.jax import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.skrl import SkrlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# PLACEHOLDER: Extension template (do not remove this comment)

# config shortcuts
if args_cli.agent is None:
    algorithm = args_cli.algorithm.lower()
    agent_cfg_entry_point = "skrl_cfg_entry_point" if algorithm in ["ppo"] else f"skrl_{algorithm}_cfg_entry_point"
else:
    agent_cfg_entry_point = args_cli.agent


@hydra_task_config(args_cli.task, agent_cfg_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, experiment_cfg: dict):
    """Play with skrl agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # configure the ML framework into the global skrl variable
    if args_cli.ml_framework.startswith("jax"):
        skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

        # randomly sample a seed if seed = -1

    args_cli.seed = random.randint(0, 10000)

    # set the agent and environment seed from command line
    # note: certain randomization occur in the environment initialization so we set the seed here
    experiment_cfg["seed"] = args_cli.seed if args_cli.seed is not None else experiment_cfg["seed"]
    env_cfg.seed = experiment_cfg["seed"]

    # specify directory for logging experiments (load checkpoint)
    log_root_path = os.path.join("logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    # get checkpoint path
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("skrl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = os.path.abspath(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(
            log_root_path, run_dir=f".*_{algorithm}_{args_cli.ml_framework}", other_dirs=["checkpoints"]
        )
    log_dir = os.path.dirname(os.path.dirname(resume_path))

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    ## Load in wind estimator and use a p_ground_truth of 1
    ## Add in wind estimator into my observation space
    
    wind_lstm = LSTM_wind_estimator().to(device=env_cfg.sim.device)
    wind_lstm.load_state_dict(torch.load("./Handoffs/wind_model.pth", weights_only=True))
    env = gym.make(args_cli.task, p_ground_truth=0, lstm_wind_estimator = wind_lstm, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    # get environment (step) dt for real-time evaluation
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join("/home/rovteam/Desktop/Melvin/isaacsim-workingv2/IsaacLab/", "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for skrl
    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)  # same as: `wrap_env(env, wrapper="auto")`

    # configure and instantiate the skrl runner
    # https://skrl.readthedocs.io/en/latest/api/utils/runner.html
    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0  # don't log to TensorBoard
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0  # don't generate checkpoints
    runner = Runner(env, experiment_cfg)

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner.agent.load(resume_path)
    # set agent to evaluation mode
    runner.agent.set_running_mode("eval")

    # reset environment
    obs, _ = env.reset()
    timestep = 0
    
    history = {
        "distance": [],
        "thrust": [], 
        "along_wind": [], 
        "across_wind": [], 
        "vertical_wind": [],
        "along_estimate": [], 
        "across_estimate": [], 
        "vertical_estimate": [],
        "pos_x": [], 
        "pos_y": [], 
        "pos_z": [],
        "roll": [],
        "pitch": [],
        "yaw": []
    }
    
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()

        # run everything in inference mode
        with torch.inference_mode():
            # print(f"Observation {obs.round(decimals=3)}")
            # agent stepping
            outputs = runner.agent.act(obs, timestep=0, timesteps=0)
            # - multi-agent (deterministic) actions
            if hasattr(env, "possible_agents"):
                actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in env.possible_agents}
            # - single-agent (deterministic) actions
            else:
                actions = outputs[-1].get("mean_actions", outputs[0])
            # env stepping
            
            # print(f"Action: {actions.round(decimals=3)}")
            obs, _, terminated, truncated, info = env.step(actions)
            
            if terminated.any():
                print("TERMINATED")
                break
            if truncated.any():
                print("TRUNCATED")
                break
            
            history["distance"].append(info["distance"])
            history["thrust"].append(info["thrust"])
            history["along_wind"].append(info["wind"][0][0])
            history["across_wind"].append(info["wind"][0][1])
            history["vertical_wind"].append(info["wind"][0][2])
            history["along_estimate"].append(info["estimated_wind"][0][0])
            history["across_estimate"].append(info["estimated_wind"][0][1])
            history["vertical_estimate"].append(info["estimated_wind"][0][2])
            history["pos_x"].append(info["pos"][0][0]-info["target_pos"][0][0])
            history["pos_y"].append(info["pos"][0][1]-info["target_pos"][0][1])
            history["pos_z"].append(info["pos"][0][2]-info["target_pos"][0][2])
            history["roll"].append(info["roll"])
            history["pitch"].append(info["pitch"])
            history["yaw"].append(info["yaw"])
            
        if args_cli.video:
            timestep += 1
            # exit the play loop after recording one video
            if timestep == args_cli.video_length:
                print("Simulation ended due to video length limit")
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()
    
    fig, obs_axes = plt.subplots(4, 2, figsize=(18, 15))
    obs_axes = obs_axes.flatten()

    # Convert history lists to NumPy arrays safely
    if isinstance(history["distance"][0], torch.Tensor):
        distance_np = np.array([d.cpu().item() if isinstance(d, torch.Tensor) else d for d in history["distance"]])
    else:
        distance_np = np.array(history["distance"])

    if isinstance(history["thrust"][0], torch.Tensor):
        thrust_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["thrust"]])
    else:
        thrust_np = np.array(history["thrust"])
        
    if isinstance(history["across_wind"][0], torch.Tensor):
        across_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["across_wind"]])
    else:
        across_np = np.array(history["across_wind"])
        
    if isinstance(history["along_wind"][0], torch.Tensor):
        along_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["along_wind"]])
    else:
        along_np = np.array(history["along_wind"])

    if isinstance(history["vertical_wind"][0], torch.Tensor):
        vertical_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["vertical_wind"]])
    else:
        vertical_np = np.array(history["vertical_wind"])
    
    ## Estimated wind
    
    if isinstance(history["across_estimate"][0], torch.Tensor):
        across_est_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["across_estimate"]])
    else:
        across_est_np = np.array(history["across_estimate"])
        
    if isinstance(history["along_estimate"][0], torch.Tensor):
        along_est_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["along_estimate"]])
    else:
        along_est_np = np.array(history["along_estimate"])

    if isinstance(history["vertical_estimate"][0], torch.Tensor):
        vertical_est_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["vertical_estimate"]])
    else:
        vertical_est_np = np.array(history["vertical_estimate"])

    ## Position 
    if isinstance(history["pos_x"][0], torch.Tensor):
        x_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["pos_x"]])
    else:
        x_np = np.array(history["pos_x"])
        
    if isinstance(history["pos_y"][0], torch.Tensor):
        y_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["pos_y"]])
    else:
        y_np = np.array(history["pos_y"])

    if isinstance(history["pos_z"][0], torch.Tensor):
        z_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["pos_z"]])
    else:
        z_np = np.array(history["pos_z"])
        
    ## angles
    
    roll_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["roll"]])
    pitch_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["pitch"]])
    yaw_np = np.array([t.cpu().item() if isinstance(t, torch.Tensor) else t for t in history["yaw"]])
        
    time_length = np.arange(len(distance_np))
    print(f"The total time steps was {len(distance_np)}")
    
    # 1. Distance error
    obs_axes[0].plot(time_length, roll_np, label="roll")
    obs_axes[0].plot(time_length, pitch_np, label="pitch")
    obs_axes[0].plot(time_length, yaw_np, label="yaw")
    obs_axes[0].legend()
    obs_axes[0].set_title("Quad-copter roll, pitch, and yaw")
    obs_axes[0].set_xlabel("Time (s)")
    obs_axes[0].set_ylabel("roll, pitch, yaw (radians)")
    obs_axes[0].grid(alpha=0.3)

    # 2. Thrust command
    obs_axes[1].plot(time_length, thrust_np)
    obs_axes[1].set_title("Thrust")
    obs_axes[1].set_xlabel("Time (s)")
    obs_axes[1].set_ylabel("Thrust")
    obs_axes[1].grid(alpha=0.3)
    
    # 3. Along_wind actual and estimate
    obs_axes[2].plot(time_length, along_np, label="actual")  
    obs_axes[2].plot(time_length, along_est_np, label="estimated")  
    obs_axes[2].legend()
    obs_axes[2].set_title("Along wind")
    obs_axes[2].set_xlabel("Time (s)")
    obs_axes[2].set_ylabel("wind speed (m/s)")
    obs_axes[2].grid(alpha=0.3)

    # 4. Across wind actual and estimate
    obs_axes[3].plot(time_length, across_np, label="actual")
    obs_axes[3].plot(time_length, across_est_np, label="estimated")  
    obs_axes[3].legend()
    obs_axes[3].set_title("Across wind")
    obs_axes[3].set_xlabel("Time (s)")
    obs_axes[3].set_ylabel("wind speed (m/s)")
    obs_axes[3].grid(alpha=0.3)

    # 5. Vertical wind actual and estimate
    obs_axes[4].plot(time_length, vertical_np, label="actual")
    obs_axes[4].plot(time_length, vertical_est_np, label="estimated")  
    obs_axes[4].legend()
    obs_axes[4].set_title("Vertical Wind")
    obs_axes[4].set_xlabel("Time (s)")
    obs_axes[4].set_ylabel("wind speed (m/s)")
    obs_axes[4].grid(alpha=0.3)
    
    # 6. position x
    obs_axes[5].plot(time_length, x_np, label="x_error")
    obs_axes[5].plot(time_length, y_np, label="y_error")
    obs_axes[5].plot(time_length, z_np, label="z_error")
    obs_axes[5].set_title("Tracking Error")
    obs_axes[5].legend()
    obs_axes[5].set_xlabel("Time (s)")
    obs_axes[5].set_ylabel("pos (m)")
    obs_axes[5].grid(alpha=0.3)
    
    # 6. Roll
    obs_axes[6].plot(time_length, pitch_np, label="pitch")
    obs_axes[6].set_title("Pitch")
    obs_axes[6].legend()
    obs_axes[6].set_xlabel("Time (s)")
    obs_axes[6].set_ylabel("Angle (degrees)")
    obs_axes[6].set_ylim([-0.5, 0.5])
    obs_axes[6].grid(alpha=0.3)

    fig.savefig(os.path.join("/home/rovteam/Desktop/Melvin/isaacsim-workingv2/IsaacLab/", "videos", "play", f"metrics_{time.time}.png"))
    plt.close(fig)  # free memory

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()