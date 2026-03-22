
import time
import os
import glob
import datetime

import numpy as np
import psutil
import torch
from torch.utils.tensorboard import SummaryWriter


class Logger:
    def __init__(self, agent, **config):
        self.config = config
        self.agent = agent

        self.env_root = self.config["env_name"][:-3]

        self.log_dir = os.path.join(
            self.env_root,
            datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S"),
        )

        self.start_time = 0
        self.duration = 0
        self.running_logq_zs = 0
        self.max_episode_reward = -np.inf
        self._turn_on = False
        self.to_gb = lambda in_bytes: in_bytes / 1024 / 1024 / 1024

        if self.config["do_train"] and self.config["train_from_scratch"]:
            self._create_weights_folder(self.log_dir)
            self._log_params()

    @staticmethod
    def _create_weights_folder(dir_path):
        os.makedirs("Checkpoints", exist_ok=True)
        os.makedirs("Logs", exist_ok=True)
        os.makedirs(os.path.join("Checkpoints", dir_path), exist_ok=True)
        os.makedirs(os.path.join("Logs", dir_path), exist_ok=True)

    def _log_params(self):
        with SummaryWriter(os.path.join("Logs", self.log_dir)) as writer:
            for k, v in self.config.items():
                writer.add_text(k, str(v))

    def on(self):
        self.start_time = time.time()
        self._turn_on = True

    def _off(self):
        self.duration = time.time() - self.start_time

    def log(self, *args):
        if not self._turn_on:
            print("First call logger.on() before logging.")
            return

        self._off()

        episode, episode_reward, skill, logq_zs, step, *rng_states = args

        self.max_episode_reward = max(self.max_episode_reward, episode_reward)

        if self.running_logq_zs == 0:
            self.running_logq_zs = logq_zs
        else:
            self.running_logq_zs = 0.99 * self.running_logq_zs + 0.01 * logq_zs

        ram = psutil.virtual_memory()
        assert self.to_gb(ram.used) < 0.98 * self.to_gb(ram.total), "RAM usage exceeded permitted limit!"

        interval_third = max(1, self.config["interval"] // 3)
        if episode % interval_third == 0:
            self._save_weights(episode, *rng_states)

        if episode % self.config["interval"] == 0:
            mean_step_time = self.duration / max(step, 1)
            print(
                "E: {}| "
                "Skill: {}| "
                "E_Reward: {:.1f}| "
                "EP_Duration: {:.2f}| "
                "Memory_Length: {}| "
                "Mean_steps_time: {:.3f}| "
                "{:.1f}/{:.1f} GB RAM| "
                "Time: {}".format(
                    episode,
                    skill,
                    episode_reward,
                    self.duration,
                    len(self.agent.memory),
                    mean_step_time,
                    self.to_gb(ram.used),
                    self.to_gb(ram.total),
                    datetime.datetime.now().strftime("%H:%M:%S"),
                )
            )

        with SummaryWriter(os.path.join("Logs", self.log_dir)) as writer:
            writer.add_scalar("Max episode reward", self.max_episode_reward, episode)
            writer.add_scalar("Running logq(z|s)", self.running_logq_zs, episode)
            writer.add_histogram(str(skill), np.array([episode_reward]), episode)
            writer.add_histogram("Total Rewards", np.array([episode_reward]), episode)

        self.on()

    def _save_weights(self, episode, *rng_states):
        checkpoint_path = os.path.join("Checkpoints", self.log_dir, "params.pth")

        ckpt = {
            "policy_network_state_dict": self.agent.policy_network.state_dict(),
            "q_value_network1_state_dict": self.agent.q_value_network1.state_dict(),
            "q_value_network2_state_dict": self.agent.q_value_network2.state_dict(),
            "value_network_state_dict": self.agent.value_network.state_dict(),
            "discriminator_state_dict": self.agent.discriminator.state_dict(),
            "q_value1_opt_state_dict": self.agent.q_value1_opt.state_dict(),
            "q_value2_opt_state_dict": self.agent.q_value2_opt.state_dict(),
            "policy_opt_state_dict": self.agent.policy_opt.state_dict(),
            "value_opt_state_dict": self.agent.value_opt.state_dict(),
            "episode": episode,
            "rng_states": rng_states,
            "max_episode_reward": self.max_episode_reward,
            "running_logq_zs": self.running_logq_zs,
        }

        if hasattr(self.agent, "child_discriminator"):
            ckpt["child_discriminator_state_dict"] = self.agent.child_discriminator.state_dict()
            ckpt["child_discriminator_opt_state_dict"] = self.agent.child_discriminator_opt.state_dict()
        else:
            ckpt["discriminator_opt_state_dict"] = self.agent.discriminator_opt.state_dict()

        torch.save(ckpt, checkpoint_path)

    def load_weights(self):
        base_dir = os.path.join("Checkpoints", self.env_root)
        direct_ckpt = os.path.join(base_dir, "params.pth")
        nested_ckpts = glob.glob(os.path.join(base_dir, "*", "params.pth"))

        if os.path.isfile(direct_ckpt):
            checkpoint_path = direct_ckpt
            self.log_dir = self.env_root
        elif nested_ckpts:
            nested_ckpts.sort(key=os.path.getmtime)
            checkpoint_path = nested_ckpts[-1]
            self.log_dir = os.path.relpath(os.path.dirname(checkpoint_path), "Checkpoints")
        else:
            raise FileNotFoundError(
                f"No checkpoint found for env '{self.config['env_name']}'. "
                f"Expected either '{direct_ckpt}' or a timestamped folder under '{base_dir}'."
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=torch.device("cpu"),
            weights_only=False,
        )

        self.agent.policy_network.load_state_dict(checkpoint["policy_network_state_dict"])
        self.agent.q_value_network1.load_state_dict(checkpoint["q_value_network1_state_dict"])
        self.agent.q_value_network2.load_state_dict(checkpoint["q_value_network2_state_dict"])
        self.agent.value_network.load_state_dict(checkpoint["value_network_state_dict"])
        self.agent.discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
        self.agent.q_value1_opt.load_state_dict(checkpoint["q_value1_opt_state_dict"])
        self.agent.q_value2_opt.load_state_dict(checkpoint["q_value2_opt_state_dict"])
        self.agent.policy_opt.load_state_dict(checkpoint["policy_opt_state_dict"])
        self.agent.value_opt.load_state_dict(checkpoint["value_opt_state_dict"])

        if hasattr(self.agent, "child_discriminator") and "child_discriminator_state_dict" in checkpoint:
            self.agent.child_discriminator.load_state_dict(checkpoint["child_discriminator_state_dict"])
            self.agent.child_discriminator_opt.load_state_dict(checkpoint["child_discriminator_opt_state_dict"])
        elif "discriminator_opt_state_dict" in checkpoint:
            self.agent.discriminator_opt.load_state_dict(checkpoint["discriminator_opt_state_dict"])

        self.max_episode_reward = checkpoint.get("max_episode_reward", -np.inf)
        self.running_logq_zs = checkpoint.get("running_logq_zs", 0)

        return checkpoint["episode"], self.running_logq_zs, *checkpoint["rng_states"]
