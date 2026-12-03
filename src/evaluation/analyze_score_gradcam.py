import argparse
import csv
import gc
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from src.evaluation.analyze_score_occlusion import choose, make_env, mask_score
from src.evaluation.record_xray_gameplay_gradcam import (
    create_gradcam_overlay,
    draw_text
)
from src.training.dqn_agent import DQNAgent
from src.utils.frame_stack import FrameStack
from src.utils.preprocessing import preprocess_frame


ACTIONS = ["NOOP", "UP", "DOWN"]
SCORE_ROWS = 22
GRADCAM_LAYERS = ["features.0", "features.2", "features.4"]


def compute_raw_gradcam(
    network: torch.nn.Module,
    state: np.ndarray,
    action: int,
    device: torch.device,
    layer_name: str = "features.0"
) -> np.ndarray:
    """Compute positive action-specific Grad-CAM without normalization."""
    layers = dict(network.named_modules())

    if layer_name not in layers or not isinstance(layers[layer_name], torch.nn.Conv2d):
        raise ValueError(f"Convolutional layer not found: {layer_name}")

    captured = {}

    def forward_hook(module, inputs, output):
        captured["activation"] = output

    handle = layers[layer_name].register_forward_hook(forward_hook)

    try:
        with torch.enable_grad():
            state_tensor = torch.as_tensor(
                state,
                device=device
            ).unsqueeze(0)

            q_values = network(state_tensor)
            activations = captured["activation"]
            gradients, = torch.autograd.grad(
                q_values[0, action],
                activations
            )

            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * activations).sum(dim=1))[0]
            cam = cam.detach().cpu().numpy()

        return cv2.resize(
            cam,
            (state.shape[2], state.shape[1]),
            interpolation=cv2.INTER_LINEAR
        )

    finally:
        handle.remove()


def compute_q_values(
    network: torch.nn.Module,
    state: np.ndarray,
    device: torch.device
) -> np.ndarray:
    """Return the Q-values for all three actions."""
    state_tensor = torch.as_tensor(
        state,
        device=device
    ).unsqueeze(0)

    with torch.inference_mode():
        q_values = network(state_tensor)

    return q_values[0].cpu().numpy().copy()


def compute_score_cam_fraction(cam: np.ndarray) -> float:
    """Measure the fraction of positive CAM mass in the score region."""
    height = cam.shape[0]
    score_height = SCORE_ROWS * height / 210
    weights = np.clip(score_height - np.arange(height), 0.0, 1.0)
    mass = float(cam.sum())

    if mass <= 0.0:
        return float("nan")

    return float((cam * weights[:, None]).sum() / mass)


def normalize_gradcam_pair(
    original_cam: np.ndarray,
    masked_cam: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Normalize both heatmaps using the same maximum within the pair."""
    peak = max(float(original_cam.max()), float(masked_cam.max()))

    if peak > 0.0:
        return original_cam / peak, masked_cam / peak, peak

    return original_cam, masked_cam, 0.0


def create_comparison_frame(
    original_state: np.ndarray,
    masked_state: np.ndarray,
    original_cam: np.ndarray,
    masked_cam: np.ndarray,
    original_q_values: np.ndarray,
    masked_q_values: np.ndarray,
    target_action: int,
    step: int,
    seed: int,
    gradcam_layer: str,
    peak: float
) -> np.ndarray:
    """Compose paired Grad-CAM overlays and action Q-values."""
    canvas = np.full(
        (560, 720, 3),
        (22, 24, 30),
        dtype=np.uint8
    )

    draw_text(canvas, "PAIRED SCORE OCCLUSION | GRAD-CAM", (20, 30), scale=0.72)
    draw_text(
        canvas,
        f"Seed {seed} | step {step} | {gradcam_layer} | target: {ACTIONS[target_action]}",
        (20, 55),
        scale=0.52
    )

    panels = [
        (20, "Original input", original_state, original_cam, original_q_values),
        (380, "Score occlusion", masked_state, masked_cam, masked_q_values)
    ]

    for x, label, state, cam, q_values in panels:
        draw_text(canvas, label, (x, 80))
        canvas[92:412, x:x + 320] = create_gradcam_overlay(state, cam)
        greedy_action = int(np.argmax(q_values))
        draw_text(
            canvas,
            f"Greedy action: {ACTIONS[greedy_action]}",
            (x, 438),
            scale=0.55
        )

        for index, name in enumerate(ACTIONS):
            draw_text(
                canvas,
                f"{name}: {q_values[index]:+.5f}",
                (x, 462 + index * 20),
                scale=0.52
            )

    draw_text(
        canvas,
        f"Shared peak: {peak:.3e} | original trajectory",
        (20, 545),
        scale=0.48
    )

    return canvas


def create_result_row(
    seed: int,
    step: int,
    original_q_values: np.ndarray,
    masked_q_values: np.ndarray,
    original_cam: np.ndarray,
    masked_cam: np.ndarray
) -> dict:
    """Collect paired measurements before visualization normalization."""
    target_action = int(np.argmax(original_q_values))
    masked_action = int(np.argmax(masked_q_values))

    row = {
        "seed": seed,
        "step": step,
        "target_action": ACTIONS[target_action],
        "masked_greedy_action": ACTIONS[masked_action],
        "action_changed": int(target_action != masked_action),
        "mean_abs_q_difference": float(np.abs(original_q_values - masked_q_values).mean()),
        "original_score_cam_fraction": compute_score_cam_fraction(original_cam),
        "masked_score_cam_fraction": compute_score_cam_fraction(masked_cam),
        "original_cam_mass": float(original_cam.sum()),
        "masked_cam_mass": float(masked_cam.sum()),
        "original_target_q": float(original_q_values[target_action]),
        "masked_target_q": float(masked_q_values[target_action])
    }

    for index, name in enumerate(ACTIONS):
        row[f"original_q_{name.lower()}"] = float(original_q_values[index])

    for index, name in enumerate(ACTIONS):
        row[f"masked_q_{name.lower()}"] = float(masked_q_values[index])

    return row


def finite_mean(rows: list[dict], key: str) -> float | None:
    """Compute a mean excluding undefined or non-finite measurements."""
    values = np.asarray([row[key] for row in rows], dtype=float)
    values = values[np.isfinite(values)]

    return float(values.mean()) if values.size else None


def save_results(
    rows: list[dict],
    output_path: Path,
    checkpoint_step: int,
    gradcam_layer: str,
    epsilon: float,
    seeds: list[int]
) -> None:
    """Save per-state measurements and aggregate descriptive statistics."""
    with (output_path / "gradcam_paired_results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    paired_valid = [
        row for row in rows
        if np.isfinite(row["original_score_cam_fraction"])
        and np.isfinite(row["masked_score_cam_fraction"])
    ]

    summary = {
        "checkpoint_step": checkpoint_step,
        "layer": gradcam_layer,
        "epsilon": epsilon,
        "seeds": seeds,
        "sampled_states": len(rows),
        "action_change_rate_percent": 100.0 * finite_mean(rows, "action_changed"),
        "mean_abs_q_difference": finite_mean(rows, "mean_abs_q_difference"),
        "original_mean_score_cam_fraction": finite_mean(rows, "original_score_cam_fraction"),
        "masked_mean_score_cam_fraction": finite_mean(rows, "masked_score_cam_fraction"),
        "original_valid_cam_count": int(sum(np.isfinite(row["original_score_cam_fraction"]) for row in rows)),
        "masked_valid_cam_count": int(sum(np.isfinite(row["masked_score_cam_fraction"]) for row in rows)),
        "paired_valid_cam_count": len(paired_valid),
        "paired_mean_score_cam_fraction_difference": (
            float(np.mean([
                row["masked_score_cam_fraction"] - row["original_score_cam_fraction"]
                for row in paired_valid
            ])) if paired_valid else None
        )
    }

    summary_text = json.dumps(summary, indent=2, allow_nan=False)
    (output_path / "gradcam_summary.json").write_text(summary_text, encoding="utf-8")
    print(summary_text)


def analyze_score_gradcam(
    checkpoint_path: str,
    output_dir: str,
    seed: int = 1000,
    num_episodes: int = 1,
    max_steps: int = 1500,
    gradcam_frequency: int = 5,
    gradcam_layer: str = "features.0",
    epsilon: float = 0.01,
    fps: int = 30,
    no_video: bool = False
) -> None:
    """Compare action-specific Grad-CAM on matched Pong observations.

    Only the original policy interacts with the environment. The masked
    observations share its trajectory and are used for counterfactual inference.
    Both CAMs explain the original greedy action using a shared display scale.
    """
    if min(num_episodes, max_steps, gradcam_frequency, fps) <= 0:
        raise ValueError("Episodes, steps, Grad-CAM frequency and FPS must be positive.")

    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("Epsilon must be between 0 and 1.")

    if gradcam_layer not in GRADCAM_LAYERS:
        raise ValueError(f"Unsupported Grad-CAM layer: {gradcam_layer}")

    path = Path(checkpoint_path)

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
        mmap=True
    )

    activation = checkpoint.get("activation")

    if activation not in ("relu", "leaky_relu"):
       raise ValueError(f"Unsupported checkpoint activation: {activation}")

    agent = DQNAgent(
        num_actions=3,
        device=device,
        activation=activation
    )

    network = agent.online_network
    network.load_state_dict(checkpoint["online_network"])
    network.eval()

    checkpoint_step = int(checkpoint["step"])
    del checkpoint
    gc.collect()

    print(f"Checkpoint step: {checkpoint_step:,}")
    print(f"Activation: {activation}")
    print(f"Device: {device}")
    print(f"Grad-CAM layer: {gradcam_layer}")

    rows = []
    episode_seeds = list(range(seed, seed + num_episodes))

    for episode_seed in episode_seeds:
        env = make_env(False)
        writer = None

        try:
            state = env.reset(seed=episode_seed)
            masked_stack = FrameStack(num_frames=4)
            masked_state = masked_stack.reset(
                preprocess_frame(mask_score(env.env.original))
            )
            rng = random.Random(episode_seed)

            for step in range(max_steps):
                if step % gradcam_frequency == 0:
                    original_q_values = compute_q_values(network, state, device)
                    masked_q_values = compute_q_values(network, masked_state, device)
                    target_action = int(np.argmax(original_q_values))

                    original_cam = compute_raw_gradcam(
                        network, state, target_action, device, gradcam_layer
                    )
                    masked_cam = compute_raw_gradcam(
                        network, masked_state, target_action, device, gradcam_layer
                    )

                    rows.append(create_result_row(
                        episode_seed, step, original_q_values,
                        masked_q_values, original_cam, masked_cam
                    ))

                    normalized_original, normalized_masked, peak = normalize_gradcam_pair(
                        original_cam, masked_cam
                    )

                    save_image = step == 0 or step % (gradcam_frequency * 50) == 0

                    if save_image or not no_video:
                        frame = create_comparison_frame(
                            original_state=state,
                            masked_state=masked_state,
                            original_cam=normalized_original,
                            masked_cam=normalized_masked,
                            original_q_values=original_q_values,
                            masked_q_values=masked_q_values,
                            target_action=target_action,
                            step=step,
                            seed=episode_seed,
                            gradcam_layer=gradcam_layer,
                            peak=peak
                        )

                        if save_image:
                            image_path = output_path / f"comparison_{episode_seed}_{step:05d}.png"
                            if not cv2.imwrite(str(image_path), frame):
                                raise RuntimeError(f"Could not save image: {image_path}")

                        if not no_video:
                            if writer is None:
                                writer = cv2.VideoWriter(
                                    str(output_path / f"gradcam_comparison_{episode_seed}.mp4"),
                                    cv2.VideoWriter_fourcc(*"mp4v"),
                                    fps / gradcam_frequency,
                                    (720, 560)
                                )
                                if not writer.isOpened():
                                    raise RuntimeError("Could not initialize MP4 video writer.")

                            writer.write(frame)

                action = choose(network, state, device, epsilon, rng)
                state, _, terminated, truncated, _ = env.step(action)
                masked_state = masked_stack.step(
                    preprocess_frame(mask_score(env.env.original))
                )

                if terminated or truncated:
                    break

            print(f"Seed {episode_seed} completed: {step + 1} steps", flush=True)

        finally:
            if writer is not None:
                writer.release()

            env.close()

    save_results(
        rows=rows,
        output_path=output_path,
        checkpoint_step=checkpoint_step,
        gradcam_layer=gradcam_layer,
        epsilon=epsilon,
        seeds=episode_seeds
    )

    print("\nScore Grad-CAM analysis completed!")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=1
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=1500
    )

    parser.add_argument(
        "--gradcam-frequency",
        type=int,
        default=5
    )

    parser.add_argument(
        "--gradcam-layer",
        type=str,
        choices=GRADCAM_LAYERS,
        default="features.0"
    )

    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=30
    )

    parser.add_argument(
        "--no-video",
        action="store_true"
    )

    args = parser.parse_args()

    analyze_score_gradcam(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        seed=args.seed,
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        gradcam_frequency=args.gradcam_frequency,
        gradcam_layer=args.gradcam_layer,
        epsilon=args.epsilon,
        fps=args.fps,
        no_video=args.no_video
    )
