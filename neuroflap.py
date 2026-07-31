"""
NeuroFlap — AI That Teaches Itself to Play Flappy Bird
========================================================
A population of small neural networks, all starting as random noise, evolve
across generations — through selection, crossover, and mutation — into
agents that can expertly dodge an endless stream of pipes.

No PyTorch. No TensorFlow. No Gym/RL library. Everything is built from
first principles with just numpy:
  - The neural network (forward pass = matrix multiplies + sigmoid)
  - The genetic algorithm (elitism, tournament selection, crossover, mutation)
  - The physics simulation (gravity, flap impulse, pipe collision)
  - The whole population is simulated *simultaneously*, fully vectorized —
    150 birds' brains all evaluated in a single matrix operation per frame.

Usage:
    python neuroflap.py --generations 60 --population 150 --out neuroflap
Produces:
    <out>_progress.png   — fitness curve across generations (proof of learning)
    <out>_best.gif        — a replay of the best evolved bird playing live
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
# Neural network — fully vectorized across the whole population at once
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
