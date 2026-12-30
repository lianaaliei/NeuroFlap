"""
NeuroFlap: A Neural Network That Teaches Itself to Play Flappy Bird
========================================================
A population of small neural networks, all starting as random noise, evolve
across generations: through selection, crossover, and mutation, into
agents that can expertly dodge an endless stream of pipes.

No PyTorch. No TensorFlow. No Gym/RL library. Everything is built from
first principles with just numpy:
  - The neural network (forward pass = matrix multiplies + sigmoid)
  - The genetic algorithm (elitism, tournament selection, crossover, mutation)
  - The physics simulation (gravity, flap impulse, pipe collision)
  - The whole population is simulated *simultaneously*, fully vectorized,
    150 birds' brains all evaluated in a single matrix operation per frame.

Usage:
    python neuroflap.py --generations 60 --population 150 --out neuroflap
Produces:
    <out>_progress.png  : fitness curve across generations (proof of learning)
    <out>_best.gif       : a replay of the best evolved bird playing live
"""

import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# World constants
# ---------------------------------------------------------------------------
WIDTH, HEIGHT = 480, 360
BIRD_X = 90
GRAVITY = 0.45
FLAP_VELOCITY = -7.5
MAX_FALL_SPEED = 9.0
PIPE_SPEED = 3.2
PIPE_GAP = 130
PIPE_SPACING = 220
PIPE_WIDTH = 60
BIRD_RADIUS = 12
MAX_STEPS = 1200


# ---------------------------------------------------------------------------
# Neural network: fully vectorized across the whole population at once
# ---------------------------------------------------------------------------
N_INPUTS = 5
N_HIDDEN = 8
N_OUTPUTS = 1
GENOME_SIZE = N_INPUTS * N_HIDDEN + N_HIDDEN + N_HIDDEN * N_OUTPUTS + N_OUTPUTS


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class Brains:
    """Holds the weights for an entire population and computes all forward
    passes for all agents in one batched operation."""

    def __init__(self, genomes):
        self.pop = genomes.shape[0]
        i1 = N_INPUTS * N_HIDDEN
        i2 = i1 + N_HIDDEN
        i3 = i2 + N_HIDDEN * N_OUTPUTS
        self.W1 = genomes[:, :i1].reshape(self.pop, N_HIDDEN, N_INPUTS)
        self.b1 = genomes[:, i1:i2]
        self.W2 = genomes[:, i2:i3].reshape(self.pop, N_OUTPUTS, N_HIDDEN)
        self.b2 = genomes[:, i3:]

    def decide(self, X):
        """X: (pop, N_INPUTS) -> bool array (pop,) of flap decisions."""
        h = sigmoid(np.einsum('phi,pi->ph', self.W1, X) + self.b1)
        out = sigmoid(np.einsum('poh,ph->po', self.W2, h) + self.b2)
        return out[:, 0] > 0.5


# ---------------------------------------------------------------------------
# Vectorized environment: simulates the whole population at once
# ---------------------------------------------------------------------------
class FlappyEnv:
    def __init__(self, pop_size, seed=0, single_agent=False):
        self.pop = pop_size
        self.rng = np.random.default_rng(seed)
        self.single_agent = single_agent
        self.reset()

    def reset(self):
        self.bird_y = np.full(self.pop, HEIGHT / 2, dtype=float)
        self.bird_vel = np.zeros(self.pop, dtype=float)
        self.alive = np.ones(self.pop, dtype=bool)
        self.fitness = np.zeros(self.pop, dtype=float)
        self.pipes_passed = np.zeros(self.pop, dtype=int)
        self.pipes = self._make_initial_pipes()
        self.step_count = 0

    def _make_initial_pipes(self):
        pipes = []
        x = WIDTH + 100
        for _ in range(6):
            gap_y = self.rng.uniform(60, HEIGHT - 60 - PIPE_GAP) + PIPE_GAP / 2
            pipes.append({"x": float(x), "gap_y": gap_y, "scored": False})
            x += PIPE_SPACING
        return pipes

    def _next_pipe_for_bird(self):
        for p in self.pipes:
            if p["x"] + PIPE_WIDTH >= BIRD_X - BIRD_RADIUS:
                return p
        return self.pipes[-1]

    def get_observations(self):
        pipe = self._next_pipe_for_bird()
        dist = (pipe["x"] - BIRD_X) / WIDTH
        gap_top = (pipe["gap_y"] - PIPE_GAP / 2) / HEIGHT
        gap_bot = (pipe["gap_y"] + PIPE_GAP / 2) / HEIGHT
        obs = np.zeros((self.pop, N_INPUTS))
        obs[:, 0] = self.bird_y / HEIGHT
        obs[:, 1] = np.clip(self.bird_vel / MAX_FALL_SPEED, -1, 1)
        obs[:, 2] = dist
        obs[:, 3] = gap_top
        obs[:, 4] = gap_bot
        return obs

    def step(self, flap_decisions):
        self.step_count += 1
        flap_decisions = flap_decisions & self.alive

        self.bird_vel = np.where(flap_decisions, FLAP_VELOCITY, self.bird_vel + GRAVITY)
        self.bird_vel = np.clip(self.bird_vel, FLAP_VELOCITY, MAX_FALL_SPEED)
        self.bird_y = self.bird_y + self.bird_vel * self.alive

        # move pipes
        for p in self.pipes:
            p["x"] -= PIPE_SPEED
        if self.pipes[0]["x"] < -PIPE_WIDTH:
            self.pipes.pop(0)
            last_x = self.pipes[-1]["x"]
            gap_y = self.rng.uniform(60, HEIGHT - 60 - PIPE_GAP) + PIPE_GAP / 2
            self.pipes.append({"x": last_x + PIPE_SPACING, "gap_y": gap_y, "scored": False})

        # collisions
        out_of_bounds = (self.bird_y < 0) | (self.bird_y > HEIGHT)
        collided = np.zeros(self.pop, dtype=bool)
        for p in self.pipes:
            overlapping_x = (p["x"] < BIRD_X + BIRD_RADIUS) & (p["x"] + PIPE_WIDTH > BIRD_X - BIRD_RADIUS)
            top_edge = p["gap_y"] - PIPE_GAP / 2
            bot_edge = p["gap_y"] + PIPE_GAP / 2
            in_gap = (self.bird_y - BIRD_RADIUS > top_edge) & (self.bird_y + BIRD_RADIUS < bot_edge)
            hit = overlapping_x & (~in_gap)
            collided |= hit

            if not p["scored"] and p["x"] + PIPE_WIDTH < BIRD_X - BIRD_RADIUS:
                p["scored"] = True
                self.pipes_passed += self.alive.astype(int)

        newly_dead = self.alive & (out_of_bounds | collided)
        self.alive &= ~(out_of_bounds | collided)

        self.fitness += self.alive * 1.0
        self.fitness += newly_dead * 0.0

        return self.alive.any()

    # -------- rendering (single-agent replay) --------
    def render_frame(self, bird_idx=0, generation=None, score=None):
        img = Image.new("RGB", (WIDTH, HEIGHT), (18, 22, 38))
        draw = ImageDraw.Draw(img)
        for i in range(0, WIDTH, 40):
            draw.line([(i, 0), (i, HEIGHT)], fill=(24, 28, 46), width=1)

        for p in self.pipes:
            top_edge = p["gap_y"] - PIPE_GAP / 2
            bot_edge = p["gap_y"] + PIPE_GAP / 2
            draw.rectangle([p["x"], 0, p["x"] + PIPE_WIDTH, top_edge], fill=(60, 200, 130))
            draw.rectangle([p["x"], bot_edge, p["x"] + PIPE_WIDTH, HEIGHT], fill=(60, 200, 130))
            draw.rectangle([p["x"] - 3, top_edge - 14, p["x"] + PIPE_WIDTH + 3, top_edge], fill=(40, 160, 100))
            draw.rectangle([p["x"] - 3, bot_edge, p["x"] + PIPE_WIDTH + 3, bot_edge + 14], fill=(40, 160, 100))

        by = self.bird_y[bird_idx]
        draw.ellipse([BIRD_X - BIRD_RADIUS, by - BIRD_RADIUS, BIRD_X + BIRD_RADIUS, by + BIRD_RADIUS],
                     fill=(255, 205, 60), outline=(255, 255, 255))
        eye_x = BIRD_X + 5
        draw.ellipse([eye_x - 2, by - 6, eye_x + 2, by - 2], fill=(30, 30, 30))

        label = f"Gen {generation}" if generation is not None else ""
        if score is not None:
            label += f"   Score {score}"
        draw.text((10, 10), label, fill=(230, 230, 240))
        return img


# ---------------------------------------------------------------------------
# Genetic algorithm
# ---------------------------------------------------------------------------
def evaluate_population(genomes, seed):
    """Average fitness across two different pipe layouts so agents generalize
    instead of memorizing one specific sequence of gaps."""
    total_fitness = np.zeros(genomes.shape[0])
    max_pipes = 0
    for s_offset in (0, 777):
        env = FlappyEnv(pop_size=genomes.shape[0], seed=seed + s_offset)
        brains = Brains(genomes)
        for _ in range(MAX_STEPS):
            obs = env.get_observations()
            decisions = brains.decide(obs)
            alive_any = env.step(decisions)
            if not alive_any:
                break
        total_fitness += env.fitness + env.pipes_passed * 150.0
        max_pipes = max(max_pipes, env.pipes_passed.max())
    return total_fitness / 2, max_pipes


def tournament_select(genomes, fitness, k=4):
    idx = np.random.randint(0, len(genomes), size=k)
    best = idx[np.argmax(fitness[idx])]
    return genomes[best]


def crossover(parent_a, parent_b):
    mask = np.random.rand(GENOME_SIZE) < 0.5
    child = np.where(mask, parent_a, parent_b)
    return child


def mutate(genome, rate=0.12, strength=0.5):
    mask = np.random.rand(GENOME_SIZE) < rate
    genome = genome.copy()
    genome[mask] += np.random.normal(0, strength, mask.sum())
    return genome


def evolve(pop_size=150, generations=60, elite_frac=0.08, seed=42):
    rng = np.random.default_rng(seed)
    genomes = rng.normal(0, 1.0, (pop_size, GENOME_SIZE))

    history_best, history_mean, history_pipes = [], [], []
    best_genome_ever, best_fitness_ever = None, -np.inf

    n_elite = max(2, int(pop_size * elite_frac))

    for gen in range(generations):
        fitness, max_pipes = evaluate_population(genomes, seed=gen)
        history_best.append(fitness.max())
        history_mean.append(fitness.mean())
        history_pipes.append(max_pipes)

        if fitness.max() > best_fitness_ever:
            best_fitness_ever = fitness.max()
            best_genome_ever = genomes[np.argmax(fitness)].copy()

        order = np.argsort(-fitness)
        elites = genomes[order[:n_elite]]

        new_genomes = [g.copy() for g in elites]
        while len(new_genomes) < pop_size:
            pa = tournament_select(genomes, fitness)
            pb = tournament_select(genomes, fitness)
            child = crossover(pa, pb)
            child = mutate(child)
            new_genomes.append(child)
        genomes = np.array(new_genomes)

        print(f"Gen {gen+1:3d}/{generations} | best fitness {fitness.max():7.1f} "
              f"| mean {fitness.mean():7.1f} | pipes passed (best) {max_pipes}")

    return best_genome_ever, history_best, history_mean, history_pipes


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def plot_progress(history_best, history_mean, history_pipes, out_path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    fig.patch.set_facecolor("#0B0F19")
    gens = np.arange(1, len(history_best) + 1)

    for ax in (ax1, ax2):
        ax.set_facecolor("#131a2b")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#333a4d")

    ax1.plot(gens, history_best, color="#22D3EE", linewidth=2, label="Best fitness")
    ax1.plot(gens, history_mean, color="#7C3AED", linewidth=1.5, alpha=0.8, label="Mean fitness")
    ax1.set_ylabel("Fitness", color="white")
    ax1.set_title("NeuroFlap — Evolution Progress", color="white", fontsize=14)
    leg = ax1.legend(facecolor="#131a2b", labelcolor="white")

    ax2.plot(gens, history_pipes, color="#FACC15", linewidth=2)
    ax2.set_ylabel("Pipes passed (best)", color="white")
    ax2.set_xlabel("Generation", color="white")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor="#0B0F19")
    plt.close(fig)


def render_replay(genome, out_prefix, seed=999, max_frames=900):
    env = FlappyEnv(pop_size=1, seed=seed)
    brains = Brains(genome.reshape(1, -1))
    frames = []
    score = 0
    for step in range(max_frames):
        obs = env.get_observations()
        decisions = brains.decide(obs)
        alive_any = env.step(decisions)
        score = int(env.pipes_passed[0])
        if step % 2 == 0:
            frames.append(env.render_frame(bird_idx=0, generation="best", score=score))
        if not alive_any:
            for _ in range(6):
                frames.append(env.render_frame(bird_idx=0, generation="best", score=score))
            break

    gif_path = f"{out_prefix}_best.gif"
    png_path = f"{out_prefix}_best.png"
    frames[len(frames) // 2].save(png_path)
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=35, loop=0)
    return gif_path, png_path, score


def main():
    parser = argparse.ArgumentParser(description="NeuroFlap — neuroevolution agent learns to play Flappy Bird")
    parser.add_argument("--population", type=int, default=150)
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--out", default="neuroflap")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Evolving a population of {args.population} birds over {args.generations} generations...\n")
    best_genome, hist_best, hist_mean, hist_pipes = evolve(
        pop_size=args.population, generations=args.generations, seed=args.seed
    )

    progress_path = f"{args.out}_progress.png"
    plot_progress(hist_best, hist_mean, hist_pipes, progress_path)
    print(f"\nSaved progress chart: {progress_path}")

    gif_path, png_path, score = render_replay(best_genome, args.out)
    print(f"Saved best-agent replay: {gif_path} (scored {score} pipes)")


if __name__ == "__main__":
    main()
