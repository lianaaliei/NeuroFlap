# 🧠🐦 NeuroFlap — AI That Teaches Itself to Play Flappy Bird

A population of tiny neural networks — starting as pure random noise — evolves across generations into agents that expertly dodge an endless stream of pipes. No PyTorch, no TensorFlow, no Gym, no RL library. Everything is built from first principles with just `numpy`:

- **The neural network**: a real feed-forward net (5 inputs → 8 hidden → 1 output), forward pass = matrix multiplies + sigmoid, written by hand
- **The genetic algorithm**: elitism, tournament selection, crossover, and mutation — no gradient descent anywhere, evolution does all the learning
- **The physics simulation**: gravity, flap impulse, pipe collision, all custom
- **Full vectorization**: the entire population (150 birds, 150 separate brains) is simulated *simultaneously* — one batched matrix operation evaluates every bird's brain each frame, not a Python loop per bird

## Watch it learn
Generation 1 birds fall out of the sky immediately — pure random weights. By generation ~20, birds are consistently clearing every pipe on screen. The included progress chart shows fitness (and pipes cleared) climbing generation over generation — real, visible evolution.

## Run it

```bash
pip install numpy pillow matplotlib

python neuroflap.py --population 150 --generations 70 --out neuroflap
```

Produces:
- `neuroflap_progress.png` — fitness curve across all generations
- `neuroflap_best.gif` — a live replay of the best bird evolution ever produced

## Why it's cool
There's no reward signal telling any individual bird "flap now" — no supervised labels, no gradients, no backprop. Fitness is just "how long did you survive." Everything else — timing flaps, judging gap distance, reacting to velocity — emerges purely from survival-of-the-fittest acting on random neural network weights. It's evolution, not training, and you can watch it happen.
