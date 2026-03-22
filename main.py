import gym
from Brain import SACAgent
from Common import Play, Logger, get_params
import numpy as np
from tqdm import tqdm

if not hasattr(np, "bool8"):
    np.bool8 = np.bool_

def concat_state_latent(s, z_, n):
    """z_ is the PARENT skill index used for one-hot conditioning.
    We always condition on the parent skill so the policy knows
    which region of state space to stay in."""
    z_one_hot = np.zeros(n)
    z_one_hot[z_] = 1
    return np.concatenate([s, z_one_hot])


def reset_env(env):
    s = env.reset()
    if isinstance(s, tuple):
        s = s[0]
    return s


def step_env(env, action):
    result = env.step(action)
    if len(result) == 5:
        s_, r, terminated, truncated, _ = result
        done = terminated or truncated
    else:
        s_, r, done, _ = result
    return s_, r, done


if __name__ == "__main__":
    params = get_params()

    test_env = gym.make(params["env_name"])
    n_states = test_env.observation_space.shape[0]
    n_actions = test_env.action_space.shape[0]
    action_bounds = [test_env.action_space.low[0], test_env.action_space.high[0]]

    params.update({
        "n_states": n_states,
        "n_actions": n_actions,
        "action_bounds": action_bounds
    })

    print("params:", params)

    test_env.close()
    del test_env, n_states, n_actions, action_bounds

    if params["do_train"]:
        env = gym.make(params["env_name"])
    else:
        env = gym.make(params["env_name"], render_mode="rgb_array")

    # p_z is uniform over CHILDREN
    n_children = params["n_children"]
    p_z = np.full(n_children, 1 / n_children)
    agent = SACAgent(p_z=p_z, **params)
    logger = Logger(agent, **params)

    # ============================================================
    # ========================= TRAIN =============================
    # ============================================================
    if params["do_train"]:

        if not params["train_from_scratch"]:
            episode, last_logq_zs, np_rng_state, *env_rng_states, torch_rng_state, random_rng_state = logger.load_weights()
            agent.hard_update_target_network()
            min_episode = episode
            np.random.set_state(np_rng_state)
            try:
                env.np_random.set_state(env_rng_states[0])
                env.observation_space.np_random.set_state(env_rng_states[1])
                env.action_space.np_random.set_state(env_rng_states[2])
            except:
                pass
            agent.set_rng_states(torch_rng_state, random_rng_state)
            print("Keep training from previous run.")

        elif params.get("pretrain_path"):
            # Load frozen original discriminator + optionally pretrained policy
            import torch
            ckpt = torch.load(params["pretrain_path"], map_location="cpu", weights_only=False)
            agent.discriminator.load_state_dict(ckpt["discriminator_state_dict"])
            # Freeze original discriminator
            for param in agent.discriminator.parameters():
                param.requires_grad = False
            min_episode = 0
            last_logq_zs = 0
            np.random.seed(params["seed"])
            print(f"Loaded frozen discriminator from {params['pretrain_path']}.")
            print(f"Training {n_children} child skills nested under parent skill {params['parent_skill']}.")

        else:
            min_episode = 0
            last_logq_zs = 0
            np.random.seed(params["seed"])
            print("Training from scratch.")

        logger.on()

        for episode in tqdm(range(1 + min_episode, params["max_n_episodes"] + 1)):

            # Sample a child skill (0..n_children-1) for this episode
            z_child = np.random.choice(n_children, p=p_z)

            # Always condition policy on the PARENT skill one-hot
            parent_skill = params["parent_skill"]
            state = reset_env(env)
            state = concat_state_latent(state, parent_skill, params["n_skills"])

            episode_reward = 0
            logq_zses = []

            max_n_steps = min(params["max_episode_len"], env.spec.max_episode_steps)

            for step in range(1, 1 + max_n_steps):

                action = agent.choose_action(state)
                next_state, reward, done = step_env(env, action)
                next_state = concat_state_latent(next_state, parent_skill, params["n_skills"])

                # Store child index z_child — this is what the child discriminator trains on
                agent.store(state, z_child, done, action, next_state)

                logq_zs = agent.train()

                if logq_zs is None:
                    logq_zses.append(last_logq_zs)
                else:
                    last_logq_zs = logq_zs
                    logq_zses.append(logq_zs)

                episode_reward += reward
                state = next_state

                if done:
                    break

            logger.log(
                episode,
                episode_reward,
                z_child,
                sum(logq_zses) / len(logq_zses),
                step,
                np.random.get_state(),
                getattr(env, "np_random", None),
                getattr(env.observation_space, "np_random", None),
                getattr(env.action_space, "np_random", None),
                *agent.get_rng_states(),
            )

    # ============================================================
    # ========================= TEST ==============================
    # ============================================================
    else:
        logger.load_weights()
        print("Running skill visualization...")
        player = Play(env, agent,
                      n_skills=params["n_skills"],
                      n_children=params["n_children"],
                      parent_skill=params["parent_skill"])
        player.evaluate()