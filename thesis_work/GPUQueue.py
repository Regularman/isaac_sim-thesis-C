import torch

class GPUQueue:
    def __init__(self, num_envs, max_len, obs_dim, device='cuda'):
        self.num_envs = num_envs
        self.max_len = max_len
        self.obs_dim = obs_dim
        self.device = device

        # Buffer to store all histories
        self.buffer = torch.zeros((num_envs, max_len, obs_dim), device=device)
        self.ptr = torch.zeros(num_envs, dtype=torch.long, device=device)  # next write index
        self.size = torch.zeros(num_envs, dtype=torch.long, device=device) # current queue size

    def push(self, obs):
        """
        Push new observations into the queue.
        obs: (num_envs, obs_dim)
        Automatically discards oldest if size exceeds max_len.
        """
        num_envs_batch = obs.shape[0]
        # assert obs.shape[1] == self.obs_dim, f"Expected obs_dim={self.obs_dim}"

        idx = self.ptr[:num_envs_batch]  # write pointer for each environment

        # Write to buffer
        self.buffer[torch.arange(num_envs_batch), idx, :] = obs

        # Move pointers forward (wrap-around)
        self.ptr[:num_envs_batch] = (idx + 1) % self.max_len

        # Update size (cap at max_len)
        self.size[:num_envs_batch] = torch.clamp(self.size[:num_envs_batch] + 1, max=self.max_len)

    def get_envs(self, env_ids):
      """
      Return the current queue contents for the specified env_ids
      in order from oldest to newest.
      
      env_ids: tensor or list of environment indices
      Returns: tensor of shape (len(env_ids), current_size_per_env, obs_dim)
              Each environment may have different size, padded to the max size among env_ids
      """
      out = torch.zeros(((len(env_ids), self.max_len, self.obs_dim)), dtype=torch.float32, device=self.device)
      for i, env_id in enumerate(env_ids):
        ptr = self.ptr[env_id].item()
        # Instead of slicing, use torch.roll to rotate the buffer so oldest is first
        out[i] = torch.roll(self.buffer[env_id], shifts=-ptr, dims=0)
      return out


    def reset(self, env_ids=None):
        """Reset selected queues to empty"""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self.ptr[env_ids] = 0
        self.size[env_ids] = 0
        self.buffer[env_ids] = torch.zeros((self.max_len, self.obs_dim), device=self.device)