import gym
from Brain import SACAgent
from Common import Play, Logger, get_params
import numpy as np
from tqdm import tqdm
 
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_
 
def concat_state_latent(s, z_, n):
    z_one_hot = np.zeros(n)
    z_one_hot[z_] = 1
    return np.concatenate([s, z_one_hot])
 
 
def reset_env(env):
    s = env.reset()
    if isinstance(s, tuple):  # gymnasium compatibility
        s = s[0]
    return s
 
 
def step_env(env, action):
    result = env.step(action)
    if len(result) == 5:  # gymnasium
        s_, r, terminated, truncated, _ = result
        done = terminated or truncated
    else:  # old gym
        s_, r, done, _ = result
    return s_, r, done
 
 
if __name__ == "__main__":
    params = get_params()
 
    # ===== Get env dimensions =====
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
 
    # ===== Create env =====
    if params["do_train"]:
        env = gym.make(params["env_name"])
    else:
        # IMPORTANT for video rendering
        env = gym.make(params["env_name"], render_mode="rgb_array")
 
    # ===== Agent =====
    p_z = np.full(params["n_skills"], 1 / params["n_skills"])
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
 
        elif params.get("blend_pretrain"):
            import torch
            ckpt = torch.load(params["blend_pretrain"], map_location="cpu", weights_only=False)
            agent.discriminator.load_state_dict(ckpt["discriminator_state_dict"])
            # Freeze the discriminator — we don't want it to change
            for param in agent.discriminator.parameters():
                param.requires_grad = False
            min_episode = 0
            last_logq_zs = 0
            np.random.seed(params["seed"])
            print("Loaded discriminator from pretrained checkpoint. Training fresh policy with blended reward.")
 
        else:
            min_episode = 0
            last_logq_zs = 0
            np.random.seed(params["seed"])
            print("Training from scratch.")
 
        logger.on()
 
        for episode in tqdm(range(1 + min_episode, params["max_n_episodes"] + 1)):
 
            z = np.random.choice(n_children, p=p_z_child) 
            state = reset_env(env)
            state = concat_state_latent(state, z, params["n_skills"])
 
            episode_reward = 0
            logq_zses = []
 
            max_n_steps = min(params["max_episode_len"], env.spec.max_episode_steps)
 
            for step in range(1, 1 + max_n_steps):
 
                action = agent.choose_action(state)
 
                next_state, reward, done = step_env(env, action)
                next_state = concat_state_latent(next_state, z, params["n_skills"])
 
                agent.store(state, z, done, action, next_state)
 
                logq_zs = agent.train()
 
                if logq_zs is None:
                    logq_zses.append(last_logq_zs)
                else:
                    last_logq_zs = logq_zs  # keep it updated so future None fallbacks are fresh
                    logq_zses.append(logq_zs)
 
                episode_reward += reward
                state = next_state
 
                if done:
                    break
 
            logger.log(
                episode,
                episode_reward,
                z,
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
 
        player = Play(env, agent, n_skills=params["n_skills"])
        player.evaluate()