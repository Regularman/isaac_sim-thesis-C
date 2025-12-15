# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from collections.abc import Sequence
import gymnasium as gym
import torch
import torch.nn.functional as F
from thesis_work.GPUQueue import GPUQueue
import copy
import random
from thesis_work.wind_model.wind import Wind
from scipy.spatial.transform import Rotation as R
import thesis_work.wind_model.wind_estimator as wind_estimator 
from thesis_work.wind_model.wind_estimator import LSTM_wind_estimator
import os
from torch.distributions import Bernoulli
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab.markers import VisualizationMarkers
from .betaflight_env_cfg import BetaflightEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.markers import CUBOID_MARKER_CFG  # isort: skip


class BetaflightEnv(DirectRLEnv):
    cfg: BetaflightEnvCfg

    def __init__(self, cfg: BetaflightEnvCfg, p_ground_truth, lstm_wind_estimator, render_mode: str | None = None, **kwargs):
        
        print("Inside the environment file")
        super().__init__(cfg, render_mode, **kwargs)
        # Total thrust and moment applied to the base of the quadcopter
        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        # Goal position
        self._desired_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._desired_yaw = torch.zeros(self.num_envs, device=self.device)

        # Angular velocity control system variables
        self._desired_ang_vel = torch.zeros(self.num_envs, 3, device=self.device)  # Desired angular velocities [rad/s]
        self._commanded_ang_vel = torch.zeros(self.num_envs, 3, device=self.device)  # Current commanded angular velocities [rad/s]
        
        # Control system parameters from configuration
        self._max_ang_vel = math.pi * self.cfg.max_ang_vel_deg_s / 180.0  # Convert deg/s to rad/s
        self._ang_vel_tau = self.cfg.ang_vel_tau  # First-order time constant [s]

        self._prev_actions = torch.zeros_like(self._actions)
        self._commanded_thrust = torch.zeros(self.num_envs, device=self.device)
        self.wind_estimation = torch.tensor([0,0,0], dtype=torch.float32, device=self.device)

        # Logging
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "tracking",
                "lin_vel",
                "ang_vel",
                "orientation",
                "thrust_smoothness",
                "roll_smoothness",
                "pitch_smoothness",
                "yaw_smoothness",
                "total_reward",
            ]
        }
        # Get specific body indices
        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()

        # add handle for debug visualization (this is set to a valid handle inside set_debug_vis)
        self.set_debug_vis(self.cfg.debug_vis)
        print("Making wind at the start of the environment file")
        # add wind into the environment (to reduce CPU to GPU transfer, generate 10 winds upfront so it doesn't need to be done again at reset
        # torch will be num_wind_cases x size of wind generation (3x1000)
        
        # For half the cases, put in 0 wind
        self.num_wind_cases = 600
        self.num_turbulent_cases = 550
        num_silent_cases = 10
        self.num_constant_cases = 40
        self.wind_cases = torch.zeros([self.num_wind_cases, 3, int(1000/self.step_dt)], dtype=torch.float32, device=self.device)
        self.wind_low = 1.0
        self.wind_high = 10.0
        for case in range(self.num_turbulent_cases):
            wind_strength = random.uniform(self.wind_low,self.wind_high)
            wind_gen = Wind(wind_strength=wind_strength, device=self.device)
            self.wind_cases[case] = torch.stack([F.interpolate(wind_gen.get_along().unsqueeze(0).unsqueeze(0), size=int(1000/self.step_dt), mode='linear', align_corners=True).squeeze(0).squeeze(0), 
                                                  F.interpolate(wind_gen.get_across().unsqueeze(0).unsqueeze(0), size=int(1000/self.step_dt), mode='linear', align_corners=True).squeeze(0).squeeze(0), 
                                                  F.interpolate(wind_gen.get_vertical().unsqueeze(0).unsqueeze(0), size=int(1000/self.step_dt), mode='linear', align_corners=True).squeeze(0).squeeze(0)], dim=0)
        
        T = int(1000 / self.step_dt)
        for case in range(self.num_turbulent_cases, self.num_turbulent_cases+self.num_constant_cases):
            # Mean wind strength (match turbulent distribution)
            strength = random.uniform(self.wind_low, self.wind_high)

            # Small stochastic temporal noise (5–10% of magnitude)
            noise_std = 0.05 * strength

            wind_x = strength + noise_std * torch.randn(T, device=self.device)
            wind_y = strength + noise_std * torch.randn(T, device=self.device)
            wind_z = strength + noise_std * torch.randn(T, device=self.device)
            self.wind_cases[case] = torch.stack(
                [wind_x, wind_y, wind_z], dim=0
            )

        self.max_sample_length = int(1000/self.step_dt) - self.max_episode_length - 1
        self.sample_point =  torch.randint(0, self.max_sample_length, dtype=torch.int32, size=(1,), device=self.device).item()
        self.wind = torch.empty([self.num_envs, 3, int(self.max_episode_length)], dtype=torch.float32, device=self.device)        
        
        self.history_length = 10
        self.wind_estimate_history = torch.zeros((self.num_envs, self.history_length, 3), dtype=torch.float32, device=self.device)
        self.wind_estimate_history_ptr = torch.zeros((self.num_envs), dtype=torch.long, device=self.device) # Pointer to the next position to write in the history buffer
        
        ## This is the probability of using ground truth during the handoff process
        p = torch.ones(self.num_envs, device=self.device, dtype=torch.float32) * p_ground_truth
        self.dist = Bernoulli(probs=p).sample()
        
        # Quadcopter dimensions using Cinalog35 v2 dimensions
        self.length = 0.20355
        self.width = 0.20355
        self.height = 0.05
        
        # Observation Window (change based on the observation space)
        self.window_size = 180
        self.lstm_wind_estimator = lstm_wind_estimator
        self.observation_history = GPUQueue(num_envs=self.num_envs, max_len=self.window_size, obs_dim=22, device=self.device)
        
        self.steps = torch.zeros((self.num_envs), dtype=torch.int, device=self.device)
        
        self._reset_idx(env_ids=None)
    
    def set_p_ground_truth(self, p_ground_truth):
        ## This is the probability of using ground truth during the handoff process
        p = torch.ones(self.num_envs, device=self.device, dtype=torch.float32) * p_ground_truth
        self.dist = Bernoulli(probs=p).sample()

    def set_lstm(self, wind_estimator):
        wind_estimator.to(self.device)
        self.lstm_wind_estimator = wind_estimator
        
    def reset_wind(self):
        ## clear memory
        self.wind_cases.zero_() 

        for case in range(self.num_turbulent_cases):
            wind_strength = random.uniform(self.wind_low,self.wind_high)
            wind_gen = Wind(wind_strength=wind_strength, device=self.device)
            self.wind_cases[case] = torch.stack([F.interpolate(wind_gen.get_along().unsqueeze(0).unsqueeze(0), size=int(1000/self.step_dt), mode='linear', align_corners=True).squeeze(0).squeeze(0), 
                                                  F.interpolate(wind_gen.get_across().unsqueeze(0).unsqueeze(0), size=int(1000/self.step_dt), mode='linear', align_corners=True).squeeze(0).squeeze(0), 
                                                  F.interpolate(wind_gen.get_vertical().unsqueeze(0).unsqueeze(0), size=int(1000/self.step_dt), mode='linear', align_corners=True).squeeze(0).squeeze(0)], dim=0)
        
        T = int(1000 / self.step_dt)
        for case in range(self.num_turbulent_cases, self.num_turbulent_cases+self.num_constant_cases):
            # Mean wind strength (match turbulent distribution)
            strength = random.uniform(self.wind_low, self.wind_high)

            # Small stochastic temporal noise (5–10% of magnitude)
            noise_std = 0.05 * strength

            wind_x = strength + noise_std * torch.randn(T, device=self.device)
            wind_y = strength + noise_std * torch.randn(T, device=self.device)
            wind_z = strength + noise_std * torch.randn(T, device=self.device)
            self.wind_cases[case] = torch.stack(
                [wind_x, wind_y, wind_z], dim=0
            )
        
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._prev_actions = self._actions.clone()
        self._actions = actions.clone().clamp(-1.0, 1.0)

        # Motor-level thrust calculation

        # Calculate individual motor angular velocities from thrust command
        # Apply throttle exactly like Gazebo: (msg.channel_2 + 1.0)/2 * 4631
        # where msg.channel_2 is equivalent to self._actions[:, 0] (ranges from -1 to 1)

        force = (self._actions[:, 0] + 1.0) / 2.0 
        
        # First order response
        desired_thrust = 38.0 * force

        ## dt = self.cfg.sim.dt * self.cfg.decimation
        dt = 0.01 * 2
        ## alpha = dt / (self._thrust_tau + dt)
        alpha = dt / (0.15 + dt)
        self._commanded_thrust = (1.0 - alpha) * self._commanded_thrust + alpha * desired_thrust

        # Calculate the relative velocity between the wind the environment in the world frame
        drone_vel_world = self._robot.data.root_lin_vel_w
        
        idx = torch.arange(self.num_envs, device=self.device)
        step_idx = self.steps.clamp(max=self.wind.shape[-1] - 1)
        wind_vel_world = self.wind[idx, :, step_idx]
        
        # --- Get body→world quaternions from root_state_w ---
        quad_quat_w = self._robot.data.root_state_w[:, 3:7]

        R_wb = self.quat_wxyz_to_rotmat(quad_quat_w)

        rel_vel = drone_vel_world - wind_vel_world

        # We need the relative velocity in the body frame to calculate drag
        
        rel_vel_body = torch.bmm(R_wb, rel_vel.unsqueeze(-1)).squeeze(-1)
        # Calculate the drag with a simple aerodynamic model F_drag = 0.5 * rho * v^2 * Cd * A
        rho = 1.225  # air density at sea level in kg/m^3
        Cd = 1.5    # drag coefficient, assuming a bluff body
            
        wind_along = torch.sign(rel_vel_body)[:, 0] * 0.5 * rho * rel_vel_body[:, 0]**2 * Cd * self.length * self.height
        wind_across = torch.sign(rel_vel_body)[:, 1] * 0.5 * rho * rel_vel_body[:, 1]**2 * Cd * self.width * self.height
        wind_vertical = torch.sign(rel_vel_body)[:, 2] * 0.5 * rho * rel_vel_body[:, 2]**2 * Cd * self.length * self.width

        # Apply thrust in body Z direction (up) Now including wind
        self._thrust[:, 0, 0] = 0.0 + wind_along  # X thrust (forward/backward)
        self._thrust[:, 0, 1] = 0.0 + wind_across # No Y thrust  
        self._thrust[:, 0, 2] = self._commanded_thrust + wind_vertical # total_thrust /self._robot_mass  # Z thrust (upward)

        # Process angular velocity commands (unchanged)
        # actions[1:4] represent desired angular velocities: [roll_rate, pitch_rate, yaw_rate]
        # Map from [-1, 1] to [-max_ang_vel, max_ang_vel]
        desired_ang_vel = self._actions[:, 1:4] * self._max_ang_vel
        
        # Invert yaw command (yaw is inverted)
        desired_ang_vel[:, 2] *= -1.0
        
        self._desired_ang_vel = desired_ang_vel
        
        # First-order system response: τ * dω/dt + ω = ω_desired
        # Discrete form: ω[k+1] = ω[k] + dt/τ * (ω_desired - ω[k])
        dt = self.cfg.sim.dt * self.cfg.decimation  # Control timestep
        alpha = dt / (self._ang_vel_tau + dt)  # Filter coefficient
        
        self._commanded_ang_vel = (1.0 - alpha) * self._commanded_ang_vel + alpha * self._desired_ang_vel
        
        # Get current angular velocity in body frame
        current_ang_vel = self._robot.data.root_ang_vel_b
        
        # Calculate angular velocity error
        ang_vel_error = self._commanded_ang_vel - current_ang_vel
        
        # Convert angular velocity error to moments using proportional control
        # Use gains from configuration
        kp_roll_pitch = self.cfg.ang_vel_kp_roll_pitch  # Proportional gain for roll and pitch
        kp_yaw = self.cfg.ang_vel_kp_yaw                # Proportional gain for yaw
        
        self._moment[:, 0, 0] = kp_roll_pitch * ang_vel_error[:, 0]   # Roll moment
        self._moment[:, 0, 1] = kp_roll_pitch * ang_vel_error[:, 1]   # Pitch moment  
        self._moment[:, 0, 2] = kp_yaw * ang_vel_error[:, 2]          # Yaw moment

    def _apply_action(self) -> None:
        self._robot.set_external_force_and_torque(self._thrust, self._moment, body_ids=self._body_id)

    def _get_observations(self) -> dict:
        quad_pos_w = self._robot.data.root_state_w[:, :3]
        quad_quat_w = self._robot.data.root_state_w[:, 3:7]

        desired_pos_b, _ = subtract_frame_transforms(
            quad_pos_w,
            quad_quat_w,
            self._desired_pos_w
        )
        
        q = quad_quat_w  # [x, y, z, w]
        w,x, y, z= q.unbind(-1)
        curr_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        yaw_err = torch.atan2(torch.sin(curr_yaw - self._desired_yaw),
                            torch.cos(curr_yaw - self._desired_yaw))
        heading_error = torch.stack([torch.sin(yaw_err), torch.cos(yaw_err)], dim=-1)

        idx = torch.arange(self.num_envs, device=self.wind.device)
        ret_wind = self.wind[idx, :, self.steps].clone()
    
        
        ## Mask for finding all of the falses to replace with 
        ground_truth_mask = torch.nonzero(self.dist == 0, as_tuple=True)[0]
        ## The window size is 180 timesteps, check environments where timestep is over 180
        length_mask = torch.nonzero(self.steps.clone() >= 179, as_tuple=True)[0]
        # average_mask = torch.nonzero(self.steps.clone() >= 179+self.history_length, as_tuple=True)[0]
        mask = torch.isin(length_mask, ground_truth_mask).nonzero(as_tuple=True)[0]
        ### This gets queues where relevant

        if len(mask) != 0:
            observations = self.observation_history.get_envs(env_ids=mask)[:, :, :19]
            input = observations[:,:, :6] 
            w, x, y, z = observations[:, :, 6:10].unbind(-1)
            roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)) * 180 / math.pi
            roll = 0.2 * torch.atan(0.1* roll)
            pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0)) * 180 / math.pi
            pitch = 0.2 * torch.atan(0.1* pitch)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) * 180/ math.pi
            rpy = torch.stack([roll, pitch, yaw], dim=-1) 
            input_2 = observations[:, :, 10:19] 
            
            LSTM_input = torch.cat([input, input_2, rpy], dim=-1) 
            with torch.no_grad():
                outputs = self.lstm_wind_estimator(LSTM_input)
        
            average =20
            wind_along_estimate = torch.mean(torch.concat((outputs[:, 0].unsqueeze(-1), self.observation_history.get_envs(env_ids=mask)[:, -average:, -3]), dim=1), dim=1)
            wind_across_estimate = torch.mean(torch.concat((outputs[:, 1].unsqueeze(-1), self.observation_history.get_envs(env_ids=mask)[:, -average:, -2]), dim=1), dim=1)
            wind_vertical_estimate = torch.mean(torch.concat((outputs[:, 2].unsqueeze(-1), self.observation_history.get_envs(env_ids=mask)[:, -average:, -1]), dim=1), dim=1)
            self.wind_estimation = torch.stack([wind_along_estimate, wind_across_estimate, wind_vertical_estimate], dim=1)
            ret_wind[mask, :] = self.wind_estimation
        else:
            noise = 0.01
            self.wind_estimation = ret_wind[:, [0,1,2]] + noise * torch.randn_like(ret_wind[:, [0,1,2]]) 
            

        obs = torch.cat([
                self._robot.data.root_lin_vel_b,
                self._robot.data.root_ang_vel_b,
                quad_quat_w,
                desired_pos_b,
                heading_error,
                self._prev_actions,
                ret_wind
            ], dim=-1)
        
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        distance_to_goal = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
        distance_reward = 1.0 - torch.tanh(distance_to_goal / self.cfg.distance_normalizer)
        distance_scale = self.cfg.distance_to_goal_reward_scale
        
        lin_vel = torch.sum(torch.square(self._robot.data.root_lin_vel_b), dim=1)
        ang_vel = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)

        q = self._robot.data.root_state_w[:, 3:7]  # [x,y,z,w]
        w, x, y, z= q.unbind(-1)
        curr_yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        yaw_err = torch.atan2(torch.sin(curr_yaw - self._desired_yaw),
                            torch.cos(curr_yaw - self._desired_yaw))

        heading_pen = (1 - torch.cos(yaw_err)) * self.cfg.orientation_penalty_scale * self.step_dt

        action_diff = self._actions - self._prev_actions
        thrust_rate = action_diff[:, 0] ** 2
        roll_rate   = action_diff[:, 1] ** 2
        pitch_rate  = action_diff[:, 2] ** 2
        yaw_rate    = action_diff[:, 3] ** 2

        thrust_smooth_penalty = thrust_rate * self.cfg.thrust_smoothness_penalty_scale * self.step_dt
        roll_smooth_penalty   = roll_rate   * self.cfg.roll_smoothness_penalty_scale   * self.step_dt
        pitch_smooth_penalty  = pitch_rate  * self.cfg.pitch_smoothness_penalty_scale  * self.step_dt
        yaw_smooth_penalty    = yaw_rate    * self.cfg.yaw_smoothness_penalty_scale    * self.step_dt


        rewards = {
            "tracking": distance_reward * distance_scale * self.step_dt,
            "lin_vel": lin_vel * self.cfg.lin_vel_reward_scale * self.step_dt,
            "ang_vel": ang_vel * self.cfg.ang_vel_reward_scale * self.step_dt,
            "orientation": heading_pen,
            "thrust_smoothness": thrust_smooth_penalty,
            "roll_smoothness": roll_smooth_penalty,
            "pitch_smoothness": pitch_smooth_penalty,
            "yaw_smoothness": yaw_smooth_penalty,
        }

        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        # Logging
        for key, value in rewards.items():
            self._episode_sums[key] += value
        self._episode_sums["total_reward"] += reward

        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # print(f"{self.steps}/{self.max_episode_length}")
        time_out = self.steps >= self.max_episode_length - 1
        died = torch.logical_or(self._robot.data.root_pos_w[:, 2] < 0.1, self._robot.data.root_pos_w[:, 2] > 2.0)
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):

        play = False

        if play:
            if env_ids is None or len(env_ids) == self.num_envs:
                env_ids = self._robot._ALL_INDICES

            
            self._robot.reset(env_ids)
            super()._reset_idx(env_ids)
            if len(env_ids) == self.num_envs:
                # Spread out the resets to avoid spikes in training when many environments reset at a similar time
                self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
            #else:
                # log the rewards
                #for key, value in self._episode_sums.items():
                    #print(f"Episode finished! {key}: {value[env_ids].mean().item()}")

            for key in self._episode_sums.keys():
                self._episode_sums[key][env_ids] = 0.0

            self._actions[env_ids] = 0.0
            
            # Reset angular velocity control states
            self._desired_ang_vel[env_ids] = 0.0
            self._commanded_ang_vel[env_ids] = 0.0

            self._commanded_thrust[env_ids] = 0.0

            self._desired_yaw[env_ids] = 0.0
            
            
            # Sample new commands
            self._desired_pos_w[env_ids, :2] = torch.zeros_like(self._desired_pos_w[env_ids, :2]).uniform_(0.0, 0.0)
            self._desired_pos_w[env_ids, :2] += self._terrain.env_origins[env_ids, :2]
            self._desired_pos_w[env_ids, 2] = torch.zeros_like(self._desired_pos_w[env_ids, 2]).uniform_(1.5, 1.5)
            # Reset robot state
            joint_pos = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=self.device)
            joint_vel = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=self.device)
            default_root_state = self._robot.data.default_root_state[env_ids]
            # Quaternion (x, y, z, w)
            default_root_state[:, 3:7] = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=self.device)  # identity rotation
            default_root_state[:, :3] = torch.tensor([[0.0, 0.0, 0.5]], dtype=torch.float32, device=self.device) 
            self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
            self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
            self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
            
            ## Reset the wind
            num_envs_reset = len(env_ids)

            # Sample wind cases for all envs at once (on GPU)
            rand_cases = torch.randint(
                0, self.num_wind_cases,
                (num_envs_reset,),
                device=self.device
            )

            # Slice once
            wind_slice = self.wind_cases[
                rand_cases,
                :,
                self.sample_point:self.sample_point + self.max_episode_length
            ]

            # Assign in one go
            self.wind[env_ids] = wind_slice
            # for env_id in env_ids: 
            #     self.wind[env_id] = self.wind_cases[torch.randint(0, self.num_wind_cases-1, (1,), device=self.device).item()][self.sample_point:self.sample_point+self.max_episode_length]
            self.observation_history.reset(env_ids=env_ids)
            self.steps[env_ids] = 0
            self.wind_estimate_history_ptr[env_ids] = 0
            self.wind_estimate_history[env_ids, :, :] = torch.zeros([env_ids.shape[0], self.history_length, 3], dtype=torch.float32, device=self.device) 
        else:
            if env_ids is None or len(env_ids) == self.num_envs:
                env_ids = self._robot._ALL_INDICES

            
            self._robot.reset(env_ids)
            super()._reset_idx(env_ids)
            if len(env_ids) == self.num_envs:
                # Spread out the resets to avoid spikes in training when many environments reset at a similar time
                self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
            #else:
                # log the rewards
                #for key, value in self._episode_sums.items():
                    #print(f"Episode finished! {key}: {value[env_ids].mean().item()}")

            for key in self._episode_sums.keys():
                self._episode_sums[key][env_ids] = 0.0

            self._actions[env_ids] = 0.0
            
            # Reset angular velocity control states
            self._desired_ang_vel[env_ids] = 0.0
            self._commanded_ang_vel[env_ids] = 0.0
            
            # Also reset the thrust control state
            self._commanded_thrust[env_ids] = 0.0   

            self._desired_yaw[env_ids] = 0.0
            
            # Sample new commands
            ## Changed
            self._desired_pos_w[env_ids, :2] = torch.zeros_like(self._desired_pos_w[env_ids, :2]).uniform_(-2.0, 2.0) ## originally (-2.0,2.0)
            self._desired_pos_w[env_ids, :2] += self._terrain.env_origins[env_ids, :2]
            self._desired_pos_w[env_ids, 2] = torch.zeros_like(self._desired_pos_w[env_ids, 2]).uniform_(0.5, 2.0) ## originally (0.5,2.0)
            # Reset robot state
            joint_pos = self._robot.data.default_joint_pos[env_ids]
            joint_vel = self._robot.data.default_joint_vel[env_ids]
            default_root_state = self._robot.data.default_root_state[env_ids]
            default_root_state[:, :3] += self._terrain.env_origins[env_ids]
            self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
            self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
            self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
            
            num_envs_reset = len(env_ids)
            # Reset the wind
            rand_cases = torch.randint(
                0, self.num_wind_cases,
                (num_envs_reset,),
                device=self.device
            )

            # Slice once
            wind_slice = self.wind_cases[
                rand_cases,
                :,
                self.sample_point:self.sample_point + self.max_episode_length
            ]

            # Assign in one go
            self.wind[env_ids] = wind_slice
            # self.sample_point =  torch.randint(0, self.max_sample_length, dtype=torch.int32, size=(1,), device=self.device).item()
            # # self.wind[env_ids] = self.wind_cases[torch.randint(0, self.num_wind_cases-1, (1,), device=self.device).item()].unsqueeze(0).repeat(len(env_ids), 1, 1)[:, :, self.sample_point:self.sample_point+self.max_episode_length]
            # for env_id in env_ids: 
            #     # print(self.wind_cases[torch.randint(0, self.num_wind_cases-1, (1,), device=self.device).item()][:, self.sample_point:self.sample_point+self.max_episode_length].shape)
            #     self.wind[env_id] = self.wind_cases[torch.randint(0, self.num_wind_cases-1, (1,), device=self.device).item()][:, self.sample_point:self.sample_point+self.max_episode_length]
                
            self.observation_history.reset(env_ids=env_ids)
            self.steps[env_ids] = 0
            self.wind_estimate_history_ptr[env_ids] = 0
            self.wind_estimate_history[env_ids, :, :] = torch.zeros([env_ids.shape[0], self.history_length, 3], dtype=torch.float32, device=self.device) 
            
    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first time
        if debug_vis:
            if not hasattr(self, "goal_pos_visualizer"):
                marker_cfg = copy.deepcopy(CUBOID_MARKER_CFG)
                marker_cfg.markers["cuboid"].size = (0.02, 0.02, 0.02)
                # -- goal pose
                marker_cfg.prim_path = "/Visuals/Command/goal_position"
                self.goal_pos_visualizer = VisualizationMarkers(marker_cfg)
            # set their visibility to true
            self.goal_pos_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pos_visualizer"):
                self.goal_pos_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # update the markers
        self.goal_pos_visualizer.visualize(self._desired_pos_w)
        
    def step(self, actions: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor, dict]:
        obs, reward, terminated, truncated, info = super().step(actions)
        ## Everytime you step, append to the observation history
        self.steps += 1
        self.observation_history.push(obs=obs["policy"])
        if self.cfg.debug_vis:
            self._debug_vis_callback(None)
        info["distance"] =  torch.norm(self._robot.data.root_state_w[:, :3] - self._desired_pos_w)
        info["thrust"] = self._thrust[:, 0, 2] * self._robot_mass
        info["wind"] = self.wind[torch.arange(self.num_envs), :, self.steps]
        info["estimated_wind"] = self.wind_estimation
        info["pos"] = self._robot.data.root_state_w[:, :3]
        info["reward"] = reward.mean().item()
        info["target_pos"] = self._desired_pos_w
        q = self._robot.data.root_state_w[:, 3:7]
        w,x,y,z= q.unbind(-1)
        info["roll"] = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)) * 180/ math.pi
        info["pitch"] = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0))* 180/ math.pi
        info["yaw"] = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))* 180/ math.pi
        
        return obs, reward, terminated, truncated, info

    @staticmethod
    def quat_wxyz_to_rotmat(q):
        # q: (N,4) or (4,)
        if not torch.is_tensor(q):
            q = torch.as_tensor(q, dtype=torch.float32)
        q = q.to(dtype=torch.float32)
        if q.ndim == 1:
            q = q.unsqueeze(0)
        # normalize
        q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
        w,x, y, z= q.unbind(-1)

        # Build R_bw (body->world)
        r00 = 1.0 - 2.0 * (y * y + z * z)
        r01 = 2.0 * (x * y - w * z)
        r02 = 2.0 * (x * z + w * y)

        r10 = 2.0 * (x * y + w * z)
        r11 = 1.0 - 2.0 * (x * x + z * z)
        r12 = 2.0 * (y * z - w * x)

        r20 = 2.0 * (x * z - w * y)
        r21 = 2.0 * (y * z + w * x)
        r22 = 1.0 - 2.0 * (x * x + y * y)

        R_bw = torch.stack(
            [
                torch.stack([r00, r01, r02], dim=-1),
                torch.stack([r10, r11, r12], dim=-1),
                torch.stack([r20, r21, r22], dim=-1),
            ],
            dim=-2,
        )
        # Return R_wb so v_b = R_wb @ v_w
        return R_bw.transpose(-1, -2)