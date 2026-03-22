import numpy as np
from .model import PolicyNetwork, QvalueNetwork, ValueNetwork, Discriminator
import torch
from .replay_memory import Memory, Transition
from torch import from_numpy
from torch.optim.adam import Adam
from torch.nn.functional import log_softmax
 
 
class SACAgent:
    def __init__(self,
                 p_z,
                 **config):
        self.config = config
        self.n_states = self.config["n_states"]
        self.n_skills = self.config["n_skills"]         # original number of skills (e.g. 50)
        self.n_children = self.config["n_children"]     # number of nested child skills (e.g. 10)
        self.parent_skill = self.config["parent_skill"] # which parent skill to nest under (e.g. 11)
        self.parent_alpha = self.config.get("parent_alpha", 0.8)  # weight on parent reward
        self.child_alpha = 1.0 - self.parent_alpha                # weight on child reward
 
        self.batch_size = self.config["batch_size"]
        # p_z is over children, not original skills
        self.p_z = np.tile(p_z, self.batch_size).reshape(self.batch_size, self.n_children)
        self.memory = Memory(self.config["mem_size"], self.config["seed"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
 
        torch.manual_seed(self.config["seed"])
 
        # Policy and value networks use n_skills (original) for the one-hot conditioning
        # so the observation space matches the pretrained checkpoint's policy input size
        self.policy_network = PolicyNetwork(n_states=self.n_states + self.n_skills,
                                            n_actions=self.config["n_actions"],
                                            action_bounds=self.config["action_bounds"],
                                            n_hidden_filters=self.config["n_hiddens"]).to(self.device)
 
        self.q_value_network1 = QvalueNetwork(n_states=self.n_states + self.n_skills,
                                              n_actions=self.config["n_actions"],
                                              n_hidden_filters=self.config["n_hiddens"]).to(self.device)
 
        self.q_value_network2 = QvalueNetwork(n_states=self.n_states + self.n_skills,
                                              n_actions=self.config["n_actions"],
                                              n_hidden_filters=self.config["n_hiddens"]).to(self.device)
 
        self.value_network = ValueNetwork(n_states=self.n_states + self.n_skills,
                                          n_hidden_filters=self.config["n_hiddens"]).to(self.device)
 
        self.value_target_network = ValueNetwork(n_states=self.n_states + self.n_skills,
                                                 n_hidden_filters=self.config["n_hiddens"]).to(self.device)
        self.hard_update_target_network()
 
        # Original discriminator — frozen, loaded from pretrained checkpoint
        # Distinguishes among all n_skills original skills
        self.discriminator = Discriminator(n_states=self.n_states, n_skills=self.n_skills,
                                           n_hidden_filters=self.config["n_hiddens"]).to(self.device)
 
        # Child discriminator — trained from scratch
        # Distinguishes among n_children nested skills within the parent
        self.child_discriminator = Discriminator(n_states=self.n_states, n_skills=self.n_children,
                                                 n_hidden_filters=self.config["n_hiddens"]).to(self.device)
 
        self.mse_loss = torch.nn.MSELoss()
        self.cross_ent_loss = torch.nn.CrossEntropyLoss()
 
        self.value_opt = Adam(self.value_network.parameters(), lr=self.config["lr"])
        self.q_value1_opt = Adam(self.q_value_network1.parameters(), lr=self.config["lr"])
        self.q_value2_opt = Adam(self.q_value_network2.parameters(), lr=self.config["lr"])
        self.policy_opt = Adam(self.policy_network.parameters(), lr=self.config["lr"])
        # No optimizer for original discriminator — it stays frozen
        self.child_discriminator_opt = Adam(self.child_discriminator.parameters(), lr=self.config["lr"])
 
    def choose_action(self, states):
        states = np.expand_dims(states, axis=0)
        states = from_numpy(states).float().to(self.device)
        action, _ = self.policy_network.sample_or_likelihood(states)
        return action.detach().cpu().numpy()[0]
 
    def store(self, state, z, done, action, next_state):
        state = from_numpy(state).float().to("cpu")
        z = torch.ByteTensor([z]).to("cpu")         # z is now child skill index (0..n_children-1)
        done = torch.BoolTensor([done]).to("cpu")
        action = torch.Tensor([action]).to("cpu")
        next_state = from_numpy(next_state).float().to("cpu")
        self.memory.add(state, z, done, action, next_state)
 
    def unpack(self, batch):
        batch = Transition(*zip(*batch))
 
        states = torch.cat(batch.state).view(self.batch_size, self.n_states + self.n_skills).to(self.device)
        zs = torch.cat(batch.z).view(self.batch_size, 1).long().to(self.device)  # child indices
        dones = torch.cat(batch.done).view(self.batch_size, 1).to(self.device)
        actions = torch.cat(batch.action).view(-1, self.config["n_actions"]).to(self.device)
        next_states = torch.cat(batch.next_state).view(self.batch_size, self.n_states + self.n_skills).to(self.device)
 
        return states, zs, dones, actions, next_states
 
    def train(self):
        if len(self.memory) < self.batch_size:
            return None
        else:
            batch = self.memory.sample(self.batch_size)
            states, zs, dones, actions, next_states = self.unpack(batch)
            p_z = from_numpy(self.p_z).to(self.device)
 
            # Calculating the value target
            reparam_actions, log_probs = self.policy_network.sample_or_likelihood(states)
            q1 = self.q_value_network1(states, reparam_actions)
            q2 = self.q_value_network2(states, reparam_actions)
            q = torch.min(q1, q2)
            target_value = q.detach() - self.config["alpha"] * log_probs.detach()
 
            value = self.value_network(states)
            value_loss = self.mse_loss(value, target_value)
 
            # Extract raw states (strip one-hot skill conditioning)
            raw_next_states = torch.split(next_states, [self.n_states, self.n_skills], dim=-1)[0]
 
            # --- Parent reward: how confidently does frozen discriminator ID parent_skill? ---
            with torch.no_grad():
                parent_logits = self.discriminator(raw_next_states)
                logq_parent = log_softmax(parent_logits, dim=-1)
                r_parent = logq_parent[:, self.parent_skill].unsqueeze(-1)  # shape [batch, 1]
 
            # --- Child reward: how well can child discriminator tell children apart? ---
            child_logits = self.child_discriminator(raw_next_states)
            logq_child = log_softmax(child_logits, dim=-1)
            r_child = logq_child.gather(-1, zs)  # shape [batch, 1]
 
            log_p_z = torch.log(torch.tensor(1.0 / self.n_children, device=self.device) + 1e-6)
 
            # Combined reward: stay recognizable as parent + be distinct among children
            rewards = (self.parent_alpha * r_parent + self.child_alpha * r_child - log_p_z).detach()
 
            # Calculating the Q-Value target
            with torch.no_grad():
                target_q = self.config["reward_scale"] * rewards.float() + \
                           self.config["gamma"] * self.value_target_network(next_states) * (~dones)
            q1 = self.q_value_network1(states, actions)
            q2 = self.q_value_network2(states, actions)
            q1_loss = self.mse_loss(q1, target_q)
            q2_loss = self.mse_loss(q2, target_q)
 
            policy_loss = (self.config["alpha"] * log_probs - q).mean()
 
            # Only train child discriminator — original discriminator is frozen
            raw_states = torch.split(states, [self.n_states, self.n_skills], dim=-1)[0]
            child_logits_for_loss = self.child_discriminator(raw_states)
            child_discriminator_loss = self.cross_ent_loss(child_logits_for_loss, zs.squeeze(-1))
 
            self.policy_opt.zero_grad()
            policy_loss.backward()
            self.policy_opt.step()
 
            self.value_opt.zero_grad()
            value_loss.backward()
            self.value_opt.step()
 
            self.q_value1_opt.zero_grad()
            q1_loss.backward()
            self.q_value1_opt.step()
 
            self.q_value2_opt.zero_grad()
            q2_loss.backward()
            self.q_value2_opt.step()
 
            self.child_discriminator_opt.zero_grad()
            child_discriminator_loss.backward()
            self.child_discriminator_opt.step()
 
            self.soft_update_target_network(self.value_network, self.value_target_network)
 
            return -child_discriminator_loss.item()
 
    def soft_update_target_network(self, local_network, target_network):
        for target_param, local_param in zip(target_network.parameters(), local_network.parameters()):
            target_param.data.copy_(self.config["tau"] * local_param.data +
                                    (1 - self.config["tau"]) * target_param.data)
 
    def hard_update_target_network(self):
        self.value_target_network.load_state_dict(self.value_network.state_dict())
        self.value_target_network.eval()
 
    def get_rng_states(self):
        return torch.get_rng_state(), self.memory.get_rng_state()
 
    def set_rng_states(self, torch_rng_state, random_rng_state):
        torch.set_rng_state(torch_rng_state.to("cpu"))
        self.memory.set_rng_state(random_rng_state)
 
    def set_policy_net_to_eval_mode(self):
        self.policy_network.eval()
 
    def set_policy_net_to_cpu_mode(self):
        self.device = torch.device("cpu")
        self.policy_network.to(self.device)