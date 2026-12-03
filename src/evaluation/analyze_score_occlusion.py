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


def mask_score(frame: np.ndarray) -> np.ndarray:
    """Remove the fixed score region using its dominant RGB color."""
    if frame.shape != (210, 160, 3):
        raise ValueError(f"Unexpected RGB frame shape: {frame.shape}")

    masked = frame.copy()
    pixels = frame[:22].reshape(-1, 3)

    colors, counts = np.unique(
        pixels,
        axis=0,
        return_counts=True
    )

    background = colors[np.argmax(counts)].copy()
    masked[:22] = background

    return masked


class ScoreObservation(gym.ObservationWrapper):
    """Preserve original observations and optionally mask the score region."""

    def __init__(self, env: gym.Env, occlude: bool) -> None:
        """Initialize the observation wrapper."""
        super().__init__(env)
        self.occlude = occlude
        self.original = None

    def observation(self, observation: np.ndarray) -> np.ndarray:
        """Store the original frame and return the selected observation."""
        self.original = observation.copy()
        return mask_score(observation) if self.occlude else observation


def make_env(occlude: bool) -> PongEnvironment:
    """Create a four-frame Pong environment without reward shaping."""
    env = PongEnvironment(num_frames=4, rally_bonus=0.0)
    env.env = ScoreObservation(env.env, occlude)

    return env


def choose(
    network: torch.nn.Module,
    state: np.ndarray,
    device: torch.device,
    epsilon: float = 0.0,
    rng: random.Random | None = None
) -> int:
    """Select an action using the epsilon-greedy policy."""
    if rng is not None and rng.random() < epsilon:
        return rng.randrange(3)

    with torch.no_grad():
        state_tensor = torch.as_tensor(
            state,
            device=device
        ).unsqueeze(0)

        q_values = network(state_tensor)
        return int(q_values.argmax(dim=1).item())


def preview(
    network: torch.nn.Module,
    device: torch.device,
    seed: int,
    output: Path
) -> None:
    """Save original and masked observations before and after preprocessing."""
    env = make_env(False)

    try:
        state = env.reset(seed=seed)

        # Obtain a nonzero score before inspecting the mask.
        scored = False

        for _ in range(10000):
            state, reward, terminated, truncated, info = env.step(
                choose(network, state, device)
            )

            if info["original_reward"] != 0:
                scored = True
                break

            if terminated or truncated:
                break

        if not scored:
            raise RuntimeError("No point scored for preview.")

        original = env.env.original
        masked = mask_score(original)

        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(7, 8))

        images = [
            original,
            masked,
            preprocess_frame(original),
            preprocess_frame(masked)
        ]

        titles = [
            "Original RGB",
            "Masked RGB",
            "Original 84 x 84",
            "Masked 84 x 84"
        ]

        for ax, image, title in zip(axes.flat, images, titles):
            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255,
                interpolation="nearest"
            )
            ax.set_title(title)
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(output / "score_occlusion_preview.png", dpi=160)
        plt.close(fig)

        print("Preview saved:", output / "score_occlusion_preview.png")

    finally:
        env.close()


def evaluate(
    network: torch.nn.Module,
    device: torch.device,
    seeds: range,
    occlude: bool,
    epsilon: float
) -> list[dict]:
    """Evaluate the selected observation condition over the given seeds."""
    env = make_env(occlude)
    rows = []
    condition = "score_occlusion" if occlude else "original"

    try:
        for seed in seeds:
            rng = random.Random(seed)
            state = env.reset(seed=seed)
            total = won = lost = steps = 0

            while True:
                state, _, terminated, truncated, info = env.step(
                    choose(network, state, device, epsilon, rng)
                )

                reward = info["original_reward"]
                total += reward
                won += max(0, reward)
                lost += max(0, -reward)
                steps += 1

                if terminated or truncated:
                    break

            rows.append({
                "condition": condition,
                "seed": seed,
                "reward": total,
                "points_won": won,
                "points_lost": lost,
                "steps": steps,
                "terminated": terminated,
                "truncated": truncated
            })

            print(
                f"{condition} | seed {seed} | reward {total:+.0f} | lost {lost:.0f}",
                flush=True
            )

    finally:
        env.close()

    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write result rows to a CSV file."""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_score_occlusion(
    checkpoint_path: str,
    output_dir: str = "experiments/results/score_occlusion",
    num_episodes: int = 100,
    epsilon: float = 0.01,
    seed_start: int = 1000,
    preview_only: bool = False
) -> None:
    """Compare original and score-occluded observations using a trained DQN.

    Args:
        checkpoint_path: Path to the trained checkpoint.
        output_dir: Directory for preview, evaluation results and plot.
        num_episodes: Number of episodes per condition.
        epsilon: Exploration probability during evaluation.
        seed_start: First seed in the evaluation sequence.
        preview_only: Save the observation preview without running evaluation.
    """
    if num_episodes < 1:
        raise ValueError("--episodes must be positive")

    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("--epsilon must be between 0 and 1")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
        mmap=True
    )

    activation = checkpoint.get("activation", "leaky_relu")

    network = DQN(
        num_actions=3,
        activation=activation
    ).to(device)

    network.load_state_dict(checkpoint["online_network"])
    network.eval()

    step = int(checkpoint["step"])
    del checkpoint

    print(
        f"Checkpoint step: {step:,} | activation: {activation} | "
        f"device: {device} | epsilon: {epsilon}"
    )

    preview(network, device, seed_start, output)

    if preview_only:
        return

    seeds = range(seed_start, seed_start + num_episodes)
    original = evaluate(network, device, seeds, False, epsilon)
    masked = evaluate(network, device, seeds, True, epsilon)

    write_csv(output / "episode_results.csv", original + masked)

    metrics = []

    for rows in (original, masked):
        rewards = np.array([row["reward"] for row in rows])

        metrics.append({
            "condition": rows[0]["condition"],
            "checkpoint_step": step,
            "epsilon": epsilon,
            "episodes": len(rows),
            "mean_reward": rewards.mean(),
            "std_reward": rewards.std(),
            "median_reward": np.median(rewards),
            "min_reward": rewards.min(),
            "max_reward": rewards.max(),
            "win_rate": 100 * np.mean(rewards > 0),
            "mean_points_lost": np.mean([row["points_lost"] for row in rows]),
            "truncated_episodes": sum(row["truncated"] for row in rows)
        })

    write_csv(output / "metrics.csv", metrics)

    paired = [
        {
            "seed": a["seed"],
            "original_reward": a["reward"],
            "masked_reward": b["reward"],
            "reward_difference": b["reward"] - a["reward"]
        }
        for a, b in zip(original, masked)
    ]

    write_csv(output / "paired_results.csv", paired)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        ["Original", "Score occlusion"],
        [m["mean_reward"] for m in metrics],
        yerr=[m["std_reward"] for m in metrics],
        capsize=5
    )

    ax.set_ylabel("Mean episode reward (± SD)")
    ax.set_ylim(-25, 25)
    ax.axhline(0, color="gray", linewidth=.8)
    fig.tight_layout()
    fig.savefig(output / "reward_comparison.png", dpi=180)
    plt.close(fig)

    for m in metrics:
        print(m)

    print(
        "Mean paired reward difference:",
        np.mean([row["reward_difference"] for row in paired])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=100
    )

    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--seed-start",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/results/score_occlusion"
    )

    parser.add_argument(
        "--preview-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be positive")

    if not 0.0 <= args.epsilon <= 1.0:
        parser.error("--epsilon must be between 0 and 1")

    analyze_score_occlusion(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        num_episodes=args.episodes,
        epsilon=args.epsilon,
        seed_start=args.seed_start,
        preview_only=args.preview_only
    )


