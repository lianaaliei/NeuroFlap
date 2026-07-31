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
