import os
import cv2
import numpy as np


class Play:
    def __init__(self, env, agent, n_skills, n_children=None, parent_skill=0):
        self.env = env
        self.agent = agent
        self.n_skills = n_skills                      # original skill count — for one-hot size
        self.n_children = n_children or n_skills      # how many child videos to make
        self.parent_skill = parent_skill              # which one-hot to condition policy on

        self.agent.set_policy_net_to_cpu_mode()
        self.agent.set_policy_net_to_eval_mode()

        self.fourcc = cv2.VideoWriter_fourcc(*"XVID")

        if not os.path.exists("Vid"):
            os.mkdir("Vid")

    @staticmethod
    def concat_state_latent(s, z_, n):
        z_one_hot = np.zeros(n, dtype=np.float32)
        z_one_hot[z_] = 1.0
        return np.concatenate([s, z_one_hot])

    @staticmethod
    def _unwrap_reset(reset_result):
        if isinstance(reset_result, tuple):
            return reset_result[0]
        return reset_result

    @staticmethod
    def _unwrap_step(step_result):
        if len(step_result) == 5:
            s_, r, terminated, truncated, info = step_result
            done = terminated or truncated
            return s_, r, done, info
        else:
            s_, r, done, info = step_result
            return s_, r, done, info

    def evaluate(self):
        for z in range(self.n_children):
            video_path = os.path.join("Vid", f"child_skill{z}.avi")
            video_writer = cv2.VideoWriter(video_path, self.fourcc, 50.0, (250, 250))

            s = self._unwrap_reset(self.env.reset())
            # Always condition on parent skill one-hot, not child index
            s = self.concat_state_latent(s, self.parent_skill, self.n_skills)

            episode_reward = 0.0

            for _ in range(self.env.spec.max_episode_steps):
                action = self.agent.choose_action(s)

                s_, r, done, _ = self._unwrap_step(self.env.step(action))
                s_ = self.concat_state_latent(s_, self.parent_skill, self.n_skills)
                episode_reward += r

                frame = self.env.render()
                if frame is not None:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    frame = cv2.resize(frame, (250, 250))
                    video_writer.write(frame)

                s = s_

                if done:
                    break

            print(f"child skill: {z}, episode reward: {episode_reward:.1f}")
            video_writer.release()

        self.env.close()
        cv2.destroyAllWindows()