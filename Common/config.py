import argparse


def get_params():
    parser = argparse.ArgumentParser(
        description="Variable parameters based on the configuration of the machine or user's choice")

    parser.add_argument("--env_name", default="BipedalWalker-v3", type=str,
                        help="Name of the environment.")
    parser.add_argument("--interval", default=20, type=int,
                        help="The interval specifies how often different parameters should be saved and printed,"
                             " counted by episodes.")
    parser.add_argument("--do_train", action="store_true",
                        help="The flag determines whether to train the agent or play with it.")
    parser.add_argument("--train_from_scratch", action="store_false",
                        help="The flag determines whether to train from scratch or continue previous tries.")
    parser.add_argument("--mem_size", default=int(1e+6), type=int,
                        help="The memory size.")
    parser.add_argument("--n_skills", default=50, type=int,
                        help="The number of skills in the ORIGINAL pretrained discriminator.")
    parser.add_argument("--n_children", default=10, type=int,
                        help="The number of child skills to learn under the parent.")
    parser.add_argument("--parent_skill", default=11, type=int,
                        help="The parent skill index to nest children under.")
    parser.add_argument("--parent_alpha", default=0.8, type=float,
                        help="Weight on parent reward (0-1). Remainder goes to child reward.")
    parser.add_argument("--reward_scale", default=1, type=float,
                        help="The reward scaling factor introduced in SAC.")
    parser.add_argument("--seed", default=123, type=int,
                        help="The randomness' seed for torch, numpy, random & gym[env].")
    parser.add_argument("--max_n_episodes", default=1000, type=int,
                        help="Maximum number of training episodes.")
    parser.add_argument("--pretrain_path", default=None, type=str,
                        help="Path to pretrained checkpoint to load frozen discriminator from.")

    parser_params = parser.parse_args()

    default_params = {"lr": 3e-4,
                      "batch_size": 256,
                      "max_episode_len": 1000,
                      "gamma": 0.99,
                      "alpha": 0.1,
                      "tau": 0.005,
                      "n_hiddens": 300
                      }

    total_params = {**vars(parser_params), **default_params}
    return total_params