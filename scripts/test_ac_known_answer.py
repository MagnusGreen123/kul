"""
Known-answer test for the actor-critic. Run from project root (CPU, ~10 min):
    python scripts/test_ac_known_answer.py

Why: every AC change used to be tested on a 40 hour Pong run. This is a small
"catch the ball" game where the world model is perfect and the right answer can
be computed exactly, so any error comes from the actor-critic code.

The game: a ball falls 24 rows. +1 if the paddle is under it, -1 if not. Then a
new ball. 24 steps between points is longer than the horizon of 15, like Pong.

The test, for each version:
  1. Freeze the actor and train the critic until it is done.
  2. Compare the actor gradient from the real train_step with the exact one.
         direction = 1 is correct, 0 is noise
         strength  = 1 is correct, 0 means the learning signal is gone
  3. Let the actor train and see if it catches more balls (random = 0.15).
"""

import math
import sys

sys.path.insert(0, ".")

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.actor import Actor
from models.critic import Critic
from training.jepa_actor_critic import JEPAActorCriticTrainer

WIDTH, HEIGHT, DIRS = 7, 24, 3            # ball x, ball y, ball direction
N_STATES = WIDTH * HEIGHT * DIRS * WIDTH  # last WIDTH is paddle x
N_ACTIONS = 6                             # NOOP FIRE RIGHT LEFT RIGHTFIRE LEFTFIRE
MOVE = torch.tensor([0, 0, 1, -1, 1, -1])
EMBED = 256
GAMMA, LAMBDA, HORIZON = 0.997, 0.95, 15
BATCH, SEQ_LEN = 128, 30


# ── The game ────────────────────────────────────────────────────────────

def pack(ball_x, ball_y, ball_dir, paddle):
    return ((ball_x * HEIGHT + ball_y) * DIRS + ball_dir) * WIDTH + paddle


def unpack(state):
    paddle = state % WIDTH
    state = state // WIDTH
    ball_dir = state % DIRS
    state = state // DIRS
    return state // HEIGHT, state % HEIGHT, ball_dir, paddle


ALL = torch.arange(N_STATES)
BALL_X, BALL_Y, BALL_DIR, PADDLE = unpack(ALL)
LANDED = BALL_Y == 0                      # next step starts a new ball
WIN = math.log(2.0)                       # symlog(1), same scale as in training
REWARD = torch.where(LANDED, torch.where(BALL_X == PADDLE, WIN, -WIN), 0.0)

NEXT = torch.zeros(N_STATES, N_ACTIONS, dtype=torch.long)
NEXT_PADDLE = torch.zeros(N_STATES, N_ACTIONS, dtype=torch.long)
for a in range(N_ACTIONS):
    new_paddle = (PADDLE + MOVE[a]).clamp(0, WIDTH - 1)
    d = BALL_DIR - 1
    hits_wall = (BALL_X + d < 0) | (BALL_X + d > WIDTH - 1)
    d = torch.where(hits_wall, -d, d)
    new_x = (BALL_X + d).clamp(0, WIDTH - 1)
    NEXT[:, a] = pack(new_x, (BALL_Y - 1).clamp(min=0), d + 1, new_paddle)
    NEXT_PADDLE[:, a] = new_paddle


def step(state, action):
    new = NEXT[state, action].clone()
    done = LANDED[state]
    n = int(done.sum())
    if n > 0:
        new[done] = pack(torch.randint(0, WIDTH, (n,)),
                         torch.full((n,), HEIGHT - 1),
                         torch.randint(0, DIRS, (n,)),
                         NEXT_PADDLE[state[done], action[done]])
    return new


# ── Exact answers ───────────────────────────────────────────────────────

def expected_next(values):
    """Average of values[next state] for every (state, action)."""
    out = values[NEXT]
    new_ball = torch.zeros(WIDTH, dtype=values.dtype)
    for p in range(WIDTH):
        starts = LANDED.new_zeros(N_STATES)
        starts[(BALL_Y == HEIGHT - 1) & (PADDLE == p)] = True
        new_ball[p] = values[starts].mean()
    return torch.where(LANDED[:, None], new_ball[NEXT_PADDLE], out)


def exact_values(policy):
    """V(s) = expected future reward after s. Q(s, a) the same for one action."""
    r = REWARD.double()
    v = torch.zeros(N_STATES, dtype=torch.float64)
    for _ in range(6000):
        v = (policy * expected_next(r + GAMMA * v)).sum(1)
    return v, expected_next(r + GAMMA * v)


def state_visits(policy):
    """How often each state is used by the actor loss (starts x horizon)."""
    dist = torch.full((N_STATES,), 1.0 / N_STATES, dtype=torch.float64)
    starts = torch.zeros_like(dist)
    for _ in range(SEQ_LEN - 1):
        starts += dist / (SEQ_LEN - 1)
        dist = push(dist, policy)
    visits, dist = torch.zeros_like(starts), starts
    for _ in range(HORIZON):
        visits += dist / HORIZON
        dist = push(dist, policy)
    return visits


def push(dist, policy):
    """Move a probability distribution over states one step forward."""
    mass = dist[:, None] * policy
    out = torch.zeros(N_STATES, dtype=torch.float64)
    alive = ~LANDED
    out.index_add_(0, NEXT[alive].flatten(), mass[alive].flatten())
    per_paddle = torch.zeros(WIDTH, dtype=torch.float64)
    per_paddle.index_add_(0, NEXT_PADDLE[LANDED].flatten(), mass[LANDED].flatten())
    top = BALL_Y == HEIGHT - 1
    out[top] += per_paddle[PADDLE[top]] / (WIDTH * DIRS)
    return out


# ── The game dressed up as a (perfect) JEPA world model ─────────────────

class PerfectWorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        rows = WIDTH + HEIGHT + DIRS + WIDTH
        q, _ = torch.linalg.qr(torch.randn(EMBED, EMBED))
        self.code = q[:rows] * math.sqrt(EMBED / 4.0)
        self.table = (self.code[BALL_X] + self.code[WIDTH + BALL_Y]
                      + self.code[WIDTH + HEIGHT + BALL_DIR]
                      + self.code[WIDTH + HEIGHT + DIRS + PADDLE])
        world = self

        class Predictor(nn.Module):
            def forward(self, embs, acts):
                state = world.decode(embs[:, -1])
                return world.table[step(state, acts[:, -1].argmax(-1))].unsqueeze(1)

        self.predictor = Predictor()
        self.reward_pred = lambda emb: REWARD[world.decode(emb)]
        self.cont_pred = lambda emb: torch.full(emb.shape[:-1], 20.0)

    def decode(self, emb):
        scores = emb @ self.code.t()
        parts, i = [], 0
        for n in (WIDTH, HEIGHT, DIRS, WIDTH):
            parts.append(scores[..., i:i + n].argmax(-1))
            i += n
        return pack(*parts)


def replay_batch(world, policy):
    """Sequences from the real game, same format as the replay buffer gives."""
    state = torch.randint(0, N_STATES, (BATCH,))
    embs, rewards = [], []
    for _ in range(SEQ_LEN):
        embs.append(world.table[state])
        state = step(state, torch.multinomial(policy[state].float(), 1).squeeze(1))
        rewards.append(REWARD[state].sign())
    return torch.stack(embs, 1), torch.stack(rewards, 1), torch.zeros(BATCH, SEQ_LEN)


@torch.no_grad()
def catch_rate(world, policy, n_games=2048, n_steps=240):
    """Play the real game and count how many balls the paddle catches."""
    state = torch.randint(0, N_STATES, (n_games,))
    caught, total = 0, 0
    for _ in range(n_steps):
        state = step(state, torch.multinomial(policy[state].float(), 1).squeeze(1))
        caught += (LANDED[state] & (REWARD[state] > 0)).sum().item()
        total += LANDED[state].sum().item()
    return caught / total


# ── The test ────────────────────────────────────────────────────────────

def check(name, settings, critic_steps=1200, grad_steps=300, learn_steps=450):
    torch.manual_seed(0)
    cfg = {
        "horizon": HORIZON, "gamma": GAMMA, "lambda_": LAMBDA,
        "entropy_coeff": 0.0, "actor_lr": 0.0,          # actor is frozen
        "critic_lr": 3e-4, "critic_lr_min": 3e-5, "critic_lr_decay_steps": critic_steps,
        "critic_ema_decay": 0.98, "critic_grad_clip": 1.5, "history_size": 3,
        **settings,
    }
    world = PerfectWorldModel()
    actor = Actor(hidden_dim=EMBED, stoch_dim=0, act_dim=N_ACTIONS, units=400)
    critic = Critic(hidden_dim=EMBED, stoch_dim=0, units=400)
    policy = actor(world.table).probs.detach().double()
    v, q = exact_values(policy)
    with torch.no_grad():
        critic.net[-1].bias.fill_(float(v.mean()))      # start at the right level
    trainer = JEPAActorCriticTrainer(actor, critic, world, cfg, torch.device("cpu"))

    def train_once():
        current = actor(world.table).probs.detach()
        embs, rewards, dones = replay_batch(world, current)
        trainer.train_step(embs, dones=dones, real_rewards=rewards)

    # 1. Only the critic learns here (actor_lr is 0)
    for _ in range(critic_steps):
        train_once()

    # 2. Average of the real gradients
    grad, scale = 0.0, 0.0
    for _ in range(grad_steps):
        train_once()
        grad = grad + torch.cat([p.grad.flatten() for p in actor.parameters()])
        scale += float(trainer._return_scale_offset()[0])
    grad, scale = grad / grad_steps, scale / grad_steps

    # ... compared with the exact gradient
    log_probs = torch.log_softmax(actor(world.table).logits, -1).double()
    advantage = q - v[:, None]
    loss = -(state_visits(policy)[:, None] * policy * advantage * log_probs).sum() / scale
    actor.zero_grad()
    loss.backward()
    exact = torch.cat([p.grad.flatten() for p in actor.parameters()])

    direction = F.cosine_similarity(grad, exact, dim=0).item()
    strength = (grad @ exact / (exact @ exact)).item()

    # 3. Let the actor learn (entropy_coeff and actor_lr from training)
    before = catch_rate(world, policy)
    trainer.entropy_coeff = 3e-3
    for group in trainer.actor_opt.param_groups:
        group["lr"] = 1e-4
    for _ in range(learn_steps):
        train_once()
    after = catch_rate(world, actor(world.table).probs.detach())

    print(f"  {name:26s} direction = {direction:+.2f}   strength = {strength:+.2f}   "
          f"catches {before:.0%} -> {after:.0%}", flush=True)
    return direction, strength, after


if __name__ == "__main__":
    print("Actor gradient compared with the exact answer (1 = correct, 0 = gone)")
    old = check("v21 (V on the wrong state)", {"use_value_baseline": True})
    new = check("v23 (align_values: true)", {"use_value_baseline": True, "align_values": True})
    assert abs(old[1]) < 0.2, "the old bug should remove the signal"
    assert new[0] > 0.7, "direction is wrong"
    assert 0.5 < new[1] < 1.5, "strength is wrong"
    assert new[2] > 0.5, "the actor does not learn"
    print("Known-answer test passed!")
