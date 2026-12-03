"""Evaluate score occlusion on a trained Pong DQN; run as a module from repo root."""
import argparse
import csv
import random
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import torch

from src.models.dqn import DQN
from src.utils.pong_environment import PongEnvironment
from src.utils.preprocessing import preprocess_frame


def mask_score(frame):
    """Remove the fixed score region using its dominant RGB color."""
    if frame.shape != (210, 160, 3):
        raise ValueError(f"Unexpected RGB frame shape: {frame.shape}")
    masked = frame.copy()
    pixels = frame[:22].reshape(-1, 3)
    colors, counts = np.unique(pixels, axis=0, return_counts=True)
    background = colors[np.argmax(counts)].copy()
    masked[:22] = background
    return masked


class ScoreObservation(gym.ObservationWrapper):
    def __init__(self, env, occlude):
        super().__init__(env)
        self.occlude = occlude
        self.original = None

    def observation(self, observation):
        self.original = observation.copy()
        return mask_score(observation) if self.occlude else observation


def make_env(occlude):
    env = PongEnvironment(num_frames=4, rally_bonus=0.0)
    env.env = ScoreObservation(env.env, occlude)
    return env


def choose(network, state, device, epsilon=0.0, rng=None):
    if rng is not None and rng.random() < epsilon:
        return rng.randrange(3)
    with torch.no_grad():
        state_tensor = torch.as_tensor(state, device=device).unsqueeze(0)
        q_values = network(state_tensor)
        return int(q_values.argmax(dim=1).item())


def preview(network, device, seed, output):
    env = make_env(False)
    try:
        state = env.reset(seed=seed)
        # Obtain a nonzero score before inspecting the mask.
        scored = False
        for _ in range(10000):
            state, reward, terminated, truncated, info = env.step(choose(network, state, device))
            if info['original_reward'] != 0:
                scored = True
                break
            if terminated or truncated:
                break
        if not scored:
            raise RuntimeError('No point scored for preview.')
        original = env.env.original
        masked = mask_score(original)
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(7, 8))
        for ax, image, title in zip(axes.flat, [original, masked, preprocess_frame(original), preprocess_frame(masked)],
                                    ['Original RGB', 'Masked RGB', 'Original 84 x 84', 'Masked 84 x 84']):
            ax.imshow(image, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            ax.set_title(title); ax.axis('off')
        fig.tight_layout(); fig.savefig(output / 'score_occlusion_preview.png', dpi=160); plt.close(fig)
        print('Preview saved:', output / 'score_occlusion_preview.png')
    finally:
        env.close()


def evaluate(network, device, seeds, occlude, epsilon):
    env = make_env(occlude)
    rows = []
    condition = 'score_occlusion' if occlude else 'original'
    try:
        for seed in seeds:
            rng = random.Random(seed)
            state = env.reset(seed=seed)
            total = won = lost = steps = 0
            while True:
                state, _, terminated, truncated, info = env.step(choose(network, state, device, epsilon, rng))
                reward = info['original_reward']
                total += reward; won += max(0, reward); lost += max(0, -reward); steps += 1
                if terminated or truncated:
                    break
            rows.append(dict(condition=condition, seed=seed, reward=total, points_won=won,
                             points_lost=lost, steps=steps, terminated=terminated, truncated=truncated))
            print(f'{condition} | seed {seed} | reward {total:+.0f} | lost {lost:.0f}', flush=True)
    finally:
        env.close()
    return rows


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--epsilon', type=float, default=0.01)
    parser.add_argument('--seed-start', type=int, default=1000)
    parser.add_argument('--output-dir', default='experiments/results/score_occlusion')
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    if not 0.0 <= args.epsilon <= 1.0:
        parser.error('--epsilon must be between 0 and 1')
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    activation = checkpoint.get('activation', 'leaky_relu')
    network = DQN(num_actions=3, activation=activation).to(device)
    network.load_state_dict(checkpoint['online_network']); network.eval()
    step = int(checkpoint['step']); del checkpoint
    print(f'Checkpoint step: {step:,} | activation: {activation} | device: {device} | epsilon: {args.epsilon}')
    preview(network, device, args.seed_start, output)
    if args.preview_only:
        return
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    original = evaluate(network, device, seeds, False, args.epsilon)
    masked = evaluate(network, device, seeds, True, args.epsilon)
    write_csv(output / 'episode_results.csv', original + masked)
    metrics = []
    for rows in (original, masked):
        rewards = np.array([r['reward'] for r in rows])
        metrics.append(dict(condition=rows[0]['condition'], checkpoint_step=step, epsilon=args.epsilon,
                            episodes=len(rows), mean_reward=rewards.mean(), std_reward=rewards.std(),
                            median_reward=np.median(rewards), min_reward=rewards.min(), max_reward=rewards.max(),
                            win_rate=100 * np.mean(rewards > 0),
                            mean_points_lost=np.mean([r['points_lost'] for r in rows]),
                            truncated_episodes=sum(r['truncated'] for r in rows)))
    write_csv(output / 'metrics.csv', metrics)
    paired = [dict(seed=a['seed'], original_reward=a['reward'], masked_reward=b['reward'],
                   reward_difference=b['reward']-a['reward']) for a,b in zip(original, masked)]
    write_csv(output / 'paired_results.csv', paired)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(['Original', 'Score occlusion'], [m['mean_reward'] for m in metrics],
           yerr=[m['std_reward'] for m in metrics], capsize=5)
    ax.set_ylabel('Mean episode reward (± SD)'); ax.set_ylim(-25, 25); ax.axhline(0, color='gray', linewidth=.8)
    fig.tight_layout(); fig.savefig(output / 'reward_comparison.png', dpi=180); plt.close(fig)
    for m in metrics: print(m)
    print('Mean paired reward difference:', np.mean([r['reward_difference'] for r in paired]))


if __name__ == '__main__':
    main()

