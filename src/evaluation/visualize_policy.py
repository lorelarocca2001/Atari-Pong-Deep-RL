import argparse
import csv
import gc
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from src.training.dqn_agent import DQNAgent
from src.utils.pong_environment import PongEnvironment


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def extract_game_positions(frame: np.ndarray) -> dict | None:
    """Detect ball, paddle and visible horizontal playfield boundaries."""
    height, width = frame.shape[:2]

    rgb = frame.astype(np.int16)
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    paddle_mask = (
        (green > red + 25)
        & (green > blue + 25)
        & (green > 80)
    ).astype(np.uint8)

    paddle_mask[:, : int(width * 0.65)] = 0
    paddle_mask[: int(height * 0.12), :] = 0

    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        paddle_mask,
        connectivity=8,
    )

    paddle_candidates = [
        i
        for i in range(1, count)
        if 4 <= stats[i, cv2.CC_STAT_HEIGHT] <= 50
        and 2 <= stats[i, cv2.CC_STAT_WIDTH] <= 8
    ]

    if not paddle_candidates:
        return None

    paddle_index = max(
        paddle_candidates,
        key=lambda i: stats[i, cv2.CC_STAT_AREA],
    )

    paddle_y = float(centroids[paddle_index, 1])
    paddle_left = float(stats[paddle_index, cv2.CC_STAT_LEFT])

    white = (rgb.min(axis=2) >= 190) & (
        rgb.max(axis=2) - rgb.min(axis=2) <= 15
    )
    wall_rows = np.flatnonzero(white.mean(axis=1) >= 0.7)
    upper_rows = wall_rows[wall_rows < height * 0.30]
    lower_rows = wall_rows[wall_rows > height * 0.70]
    top = float(upper_rows.max() + 1) if upper_rows.size else None
    bottom = float(lower_rows.min() - 1) if lower_rows.size else None

    ball_mask = (
        (rgb.min(axis=2) >= 190)
        & ((rgb.max(axis=2) - rgb.min(axis=2)) <= 15)
    ).astype(np.uint8)

    ball_mask[:, : int(width * 0.08)] = 0
    ball_mask[:, int(width * 0.92) :] = 0
    ball_mask[: int(top if top is not None else height * 0.18), :] = 0
    ball_mask[int(bottom + 1 if bottom is not None else height * 0.92) :, :] = 0

    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        ball_mask,
        connectivity=8,
    )

    ball_candidates = [
        i
        for i in range(1, count)
        if 2 <= stats[i, cv2.CC_STAT_AREA] <= 80
        and stats[i, cv2.CC_STAT_WIDTH] <= 10
        and stats[i, cv2.CC_STAT_HEIGHT] <= 10
    ]

    if not ball_candidates:
        return None

    ball_index = max(
        ball_candidates,
        key=lambda i: stats[i, cv2.CC_STAT_AREA],
    )

    ball_x, ball_y = centroids[ball_index]

    relative_y = (ball_y - paddle_y) / height
    normalized_x = ball_x / width

    half_ball_w = (stats[ball_index, cv2.CC_STAT_WIDTH] - 1) / 2
    half_ball_h = (stats[ball_index, cv2.CC_STAT_HEIGHT] - 1) / 2

    return {
        "relative_ball_y": float(relative_y),
        "ball_x": float(normalized_x),
        "ball_x_px": float(ball_x),
        "ball_y_px": float(ball_y),
        "paddle_y_px": paddle_y,
        "screen_height": height,
        "screen_width": width,
        "contact_x": paddle_left - half_ball_w - 1,
        "wall_top": None if top is None else top + half_ball_h,
        "wall_bottom": None if bottom is None else bottom - half_ball_h,
    }


def estimate_motion(current: dict | None, previous: dict | None) -> dict:
    """Estimate ball motion and predicted interception from consecutive frames."""
    result = {
        "vx": None,
        "vy": None,
        "direction": None,
        "predicted_relative_y": None,
        "steps_to_contact": None,
    }

    if current is None or previous is None:
        return result

    vx = current["ball_x_px"] - previous["ball_x_px"]
    vy = current["ball_y_px"] - previous["ball_y_px"]

    if (
        abs(vx) < 0.5
        or abs(vx) > 0.12 * current["screen_width"]
        or abs(vy) > 0.12 * current["screen_height"]
    ):
        return result

    result.update(
        vx=vx,
        vy=vy,
        direction="incoming" if vx > 0 else "outgoing",
    )

    if vx <= 0:
        return result

    lo = current["wall_top"]
    hi = current["wall_bottom"]

    if lo is None or hi is None or hi <= lo:
        return result

    y = current["ball_y_px"]
    prev_y = previous["ball_y_px"]

    margin = max(3.0, abs(vy))
    if not (
        lo + margin < y < hi - margin
        and lo + margin < prev_y < hi - margin
    ):
        return result

    t = (current["contact_x"] - current["ball_x_px"]) / vx
    if t <= 0:
        return result

    span = hi - lo
    phase = (y + vy * t - lo) % (2 * span)
    intercept = lo + min(phase, 2 * span - phase)

    result.update(
        predicted_relative_y=(intercept - current["paddle_y_px"]) / current["screen_height"],
        steps_to_contact=t,
    )
    return result


def collect_policy_data(
    agent: DQNAgent,
    num_episodes: int,
    seed_start: int,
    gamma: float,
) -> list[dict]:
    """Collect Q-values, TD errors, positions, and action-gap statistics."""
    env = PongEnvironment(num_frames=4)
    records = []

    agent.online_network.eval()
    agent.target_network.eval()

    try:
        for episode in range(num_episodes):
            state = env.reset(seed=seed_start + episode)
            done = False
            step = 0
            episode_reward = 0.0
            previous_positions = None

            while not done:
                frame = np.asarray(env.env.render())
                positions = extract_game_positions(frame)
                motion = estimate_motion(positions, previous_positions)

                state_tensor = torch.as_tensor(state, device=agent.device).unsqueeze(0)

                with torch.no_grad():
                    q_values = agent.online_network(state_tensor)
                    q_numpy = q_values.squeeze(0).detach().cpu().numpy()
                    action = int(np.argmax(q_numpy))
                    selected_q = float(q_numpy[action])
                    sorted_q = np.sort(q_numpy)
                    best_q = float(sorted_q[-1])
                    second_best_q = float(sorted_q[-2])
                    action_gap = best_q - second_best_q

                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                next_state_tensor = torch.as_tensor(next_state, device=agent.device).unsqueeze(0)

                with torch.no_grad():
                    next_q_values = agent.target_network(next_state_tensor)
                    next_q_max = float(next_q_values.max(dim=1).values.item())

                target = reward + gamma * (1 - int(done)) * next_q_max
                td_error = target - selected_q

                default_positions = {
                    key: None
                    for key in (
                        "relative_ball_y",
                        "ball_x",
                        "ball_x_px",
                        "ball_y_px",
                        "paddle_y_px",
                        "screen_height",
                        "screen_width",
                        "contact_x",
                        "wall_top",
                        "wall_bottom",
                    )
                }

                records.append({
                    "episode": episode + 1,
                    "step": step,
                    "action": action,
                    "reward": reward,
                    "q_noop": float(q_numpy[0]),
                    "q_up": float(q_numpy[1]),
                    "q_down": float(q_numpy[2]),
                    "selected_q": selected_q,
                    "best_q": best_q,
                    "second_best_q": second_best_q,
                    "action_gap": float(action_gap),
                    "td_error": float(td_error),
                    "absolute_td_error": float(abs(td_error)),
                    **(positions if positions is not None else default_positions),
                    **motion,
                })

                previous_positions = positions if reward == 0 and not done else None
                state = next_state
                episode_reward += reward
                step += 1

            print(
                f"Episode {episode + 1}/{num_episodes} | "
                f"Reward: {episode_reward:.0f} | "
                f"Steps: {step}"
            )

    finally:
        env.close()

    return records


def save_records(records: list[dict], output_path: Path) -> None:
    """Save list of dictionaries as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def plot_td_errors(records: list[dict], figure_dir: Path) -> None:
    """Plot signed and absolute TD error distributions."""
    td_errors = np.array([row["td_error"] for row in records], dtype=np.float64)

    plt.figure(figsize=(9, 5))
    plt.hist(td_errors, bins=60)
    plt.axvline(0, linestyle="--", color="black")
    plt.xlabel("TD error")
    plt.ylabel("Frequency")
    plt.title("TD Error Distribution")
    plt.tight_layout()
    plt.savefig(figure_dir / "td_error_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.hist(np.abs(td_errors), bins=60)
    plt.xlabel("Absolute TD error")
    plt.ylabel("Frequency")
    plt.title("Absolute TD Error Distribution")
    plt.tight_layout()
    plt.savefig(figure_dir / "absolute_td_error_distribution.png", dpi=300)
    plt.close()


def plot_q_values(records: list[dict], figure_dir: Path) -> None:
    """Plot Q-value estimates during the first episode."""
    episode_records = [row for row in records if row["episode"] == 1]
    steps = [row["step"] for row in episode_records]

    plt.figure(figsize=(12, 5))
    for key, label in [("q_noop", "NOOP"), ("q_up", "UP"), ("q_down", "DOWN")]:
        values = [row[key] for row in episode_records]
        plt.plot(steps, values, label=label, linewidth=1)

    plt.xlabel("Environment step")
    plt.ylabel("Estimated Q-value")
    plt.title("Q-Value Estimates During Gameplay")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "q_values_over_time.png", dpi=300)
    plt.close()


def plot_q_advantages(records: list[dict], figure_dir: Path) -> None:
    """Plot action advantages during the first episode."""
    episode_records = [row for row in records if row["episode"] == 1]
    steps = np.array([row["step"] for row in episode_records])
    q_values = np.array([[row["q_noop"], row["q_up"], row["q_down"]] for row in episode_records])
    advantages = q_values - q_values.mean(axis=1, keepdims=True)

    plt.figure(figsize=(12, 5))
    for action, label in enumerate(["NOOP", "UP", "DOWN"]):
        plt.plot(steps, advantages[:, action], label=label, linewidth=1)

    plt.axhline(0, color="black", linestyle="--", linewidth=0.8)
    plt.xlabel("Environment step")
    plt.ylabel("Q-value advantage")
    plt.title("Action Advantages During Gameplay")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "q_value_advantages.png", dpi=300)
    plt.close()


def plot_policy_heatmap(records: list[dict], figure_dir: Path) -> None:
    """Original state-based heatmap retained for reference."""
    valid_records = [
        row
        for row in records
        if row["relative_ball_y"] is not None and row["ball_x"] is not None
    ]

    if not valid_records:
        raise ValueError("No valid ball and paddle positions detected.")

    relative_y = np.array([row["relative_ball_y"] for row in valid_records])
    ball_x = np.array([row["ball_x"] for row in valid_records])
    actions = np.array([row["action"] for row in valid_records])

    x_edges = np.linspace(-1.0, 1.0, 21)
    y_edges = np.linspace(0.0, 1.0, 13)

    counts = np.zeros((len(y_edges) - 1, len(x_edges) - 1, 3), dtype=np.int64)

    x_bins = np.searchsorted(x_edges, relative_y, side="right") - 1
    y_bins = np.searchsorted(y_edges, ball_x, side="right") - 1

    for x_bin, y_bin, action in zip(x_bins, y_bins, actions):
        if 0 <= x_bin < counts.shape[1] and 0 <= y_bin < counts.shape[0]:
            counts[y_bin, x_bin, action] += 1

    totals = counts.sum(axis=2)
    dominant_actions = counts.argmax(axis=2).astype(float)
    dominant_actions[totals < 10] = np.nan

    cmap = ListedColormap(["#1f77b4", "#ff7f0e", "#2ca02c"])
    cmap.set_bad("#dddddd")
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    fig, ax = plt.subplots(figsize=(11, 6))
    image = ax.imshow(
        dominant_actions,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
        cmap=cmap,
        norm=norm,
    )
    colorbar = fig.colorbar(image, ax=ax, ticks=[0, 1, 2])
    colorbar.ax.set_yticklabels(["NOOP", "UP", "DOWN"])

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Relative ball height (ball_y - paddle_y) / screen_height")
    ax.set_ylabel("Normalized ball X position")
    ax.set_title("DQN Policy Heatmap")

    fig.tight_layout()
    fig.savefig(figure_dir / "policy_heatmap.png", dpi=300)
    plt.close(fig)


def plot_conditioned_heatmaps(records: list[dict], figure_dir: Path) -> None:
    """Direction-conditioned heatmaps retained for reference."""
    from matplotlib.colors import LogNorm

    specs = [
        ("incoming", "relative_ball_y", "ball_x", "Incoming ball"),
        ("outgoing", "relative_ball_y", "ball_x", "Outgoing ball"),
        (
            "incoming",
            "predicted_relative_y",
            "ball_x",
            "Predicted interception (incoming)",
        ),
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    labels = ["NOOP", "UP", "DOWN"]
    cmap = ListedColormap(colors)
    cmap.set_bad("#dddddd")
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    xe, ye = np.linspace(-1, 1, 21), np.linspace(0, 1, 13)
    min_samples = 30
    rows = []

    for direction, xkey, ykey, title in specs:
        counts = np.zeros((12, 20, 3), dtype=int)
        episode_sets = [[set() for _ in range(20)] for _ in range(12)]

        for record in records:
            if record["direction"] != direction or record[xkey] is None or record[ykey] is None:
                continue
            ix = np.searchsorted(xe, record[xkey], side="right") - 1
            iy = np.searchsorted(ye, record[ykey], side="right") - 1
            if 0 <= ix < 20 and 0 <= iy < 12:
                counts[iy, ix, record["action"]] += 1
                episode_sets[iy][ix].add(record["episode"])

        totals = counts.sum(axis=2)
        episode_counts = np.array([[len(e) for e in row] for row in episode_sets])
        eligible = (totals >= min_samples) & (episode_counts >= 3)
        maxima = counts.max(axis=2)
        ties = (counts == maxima[..., None]).sum(axis=2) > 1
        mode = np.where(eligible & ~ties, counts.argmax(axis=2), np.nan)
        dominance = np.divide(maxima, totals, out=np.zeros_like(totals, dtype=float), where=totals > 0)
        dominance = np.where(eligible, dominance, np.nan)

        fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
        extent = [-1, 1, 0, 1]

        im = axes[0].imshow(mode, origin="lower", aspect="auto", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
        axes[0].legend(
            handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)] + [Patch(color="#dddddd", label="Insufficient / tied")],
            loc="upper left",
            fontsize=8,
        )

        dcmap = plt.get_cmap("viridis").copy()
        dcmap.set_bad("#dddddd")
        im = axes[1].imshow(dominance, origin="lower", aspect="auto", extent=extent, cmap=dcmap, vmin=1 / 3, vmax=1, interpolation="nearest")
        fig.colorbar(im, ax=axes[1], label="Dominant action fraction")

        im = axes[2].imshow(np.ma.masked_equal(totals, 0), origin="lower", aspect="auto", extent=extent, cmap="Blues", norm=LogNorm(vmin=1, vmax=max(2, int(totals.max()))), interpolation="nearest")
        fig.colorbar(im, ax=axes[2], label="Observations (log scale)")

        for ax, _ in zip(axes, ["Dominant action", "Action dominance", "State coverage"]):
            ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
            if xkey.startswith("predicted"):
                ax.set_xlabel("Relative height (predicted intercept - paddle) / H")
            else:
                ax.set_xlabel("Relative height (ball - paddle) / H")
            ax.set_ylabel("Normalized ball X position")
        axes[0].set_title("Dominant action")
        axes[1].set_title("Action dominance")
        axes[2].set_title("State coverage")

        fig.suptitle(f"{title} | action maps: ≥{min_samples} observations, ≥3 episodes")
        slug = "interception" if xkey.startswith("predicted") else direction
        fig.savefig(figure_dir / f"policy_heatmap_{slug}.png", dpi=250)
        plt.close(fig)

        for iy in range(12):
            for ix in range(20):
                rows.append({
                    "map": slug,
                    "x_low": xe[ix],
                    "x_high": xe[ix + 1],
                    "y_low": ye[iy],
                    "y_high": ye[iy + 1],
                    "n": int(totals[iy, ix]),
                    "episodes": int(episode_counts[iy, ix]),
                    "noop": int(counts[iy, ix, 0]),
                    "up": int(counts[iy, ix, 1]),
                    "down": int(counts[iy, ix, 2]),
                    "eligible": bool(eligible[iy, ix]),
                    "dominance": float(dominance[iy, ix]) if np.isfinite(dominance[iy, ix]) else np.nan,
                    "dominant_action": labels[int(mode[iy, ix])] if np.isfinite(mode[iy, ix]) else "",
                })

    save_records(rows, figure_dir / "policy_heatmap_cells.csv")


def plot_interception_policy_heatmap(records: list[dict], figure_dir: Path) -> None:
    """Plot the new policy heatmap based on predicted interception and time-to-contact."""
    filtered = [
        row
        for row in records
        if row["direction"] == "incoming"
        and row["predicted_relative_y"] is not None
        and row["steps_to_contact"] is not None
        and row["action_gap"] is not None
        and 0 < row["steps_to_contact"] < 30
        and -0.8 <= row["predicted_relative_y"] < 0.8
    ]

    if not filtered:
        raise ValueError("No valid incoming states with predicted interception were found.")

    intercept = np.array([row["predicted_relative_y"] for row in filtered], dtype=np.float64)
    steps = np.array([row["steps_to_contact"] for row in filtered], dtype=np.float64)
    actions = np.array([row["action"] for row in filtered], dtype=np.int64)
    action_gap = np.array([row["action_gap"] for row in filtered], dtype=np.float64)
    episodes = np.array([row["episode"] for row in filtered], dtype=np.int64)

    # Finer central bins reveal action preferences near alignment.
    # The central interval is [-0.025, 0.025); time horizon is [0, 30).
    x_edges = np.array([-0.8, -0.5, -0.3, -0.2, -0.1, -0.05, -0.025, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8], dtype=np.float64)
    y_edges = np.array([0, 2, 4, 6, 8, 10, 12, 15, 20, 30], dtype=np.float64)

    nx = len(x_edges) - 1
    ny = len(y_edges) - 1

    counts = np.zeros((ny, nx, 3), dtype=np.int64)
    gap_sum = np.zeros((ny, nx), dtype=np.float64)
    total_sum = np.zeros((ny, nx), dtype=np.int64)
    episode_sets = [[set() for _ in range(nx)] for _ in range(ny)]

    x_bins = np.searchsorted(x_edges, intercept, side="right") - 1
    y_bins = np.searchsorted(y_edges, steps, side="right") - 1

    for xb, yb, action, gap, episode in zip(x_bins, y_bins, actions, action_gap, episodes):
        if 0 <= xb < nx and 0 <= yb < ny:
            counts[yb, xb, action] += 1
            gap_sum[yb, xb] += gap
            total_sum[yb, xb] += 1
            episode_sets[yb][xb].add(int(episode))

    totals = counts.sum(axis=2)
    episode_counts = np.array([[len(cell) for cell in row] for row in episode_sets], dtype=np.int64)
    dominant_counts = counts.max(axis=2)
    ties = (counts == dominant_counts[..., None]).sum(axis=2) > 1

    min_samples = 20
    min_episodes = 2
    supported = (totals >= min_samples) & (episode_counts >= min_episodes)

    dominant_action = np.where(supported & ~ties, counts.argmax(axis=2), np.nan)
    dominance = np.divide(dominant_counts, totals, out=np.zeros_like(totals, dtype=np.float64), where=totals > 0)
    dominance = np.where(supported, dominance, np.nan)
    mean_gap = np.divide(gap_sum, total_sum, out=np.full_like(gap_sum, np.nan), where=total_sum > 0)
    mean_gap = np.where(supported, mean_gap, np.nan)
    support_map = np.where(totals > 0, totals, np.nan)

    cmap_actions = ListedColormap(["#1f77b4", "#ff7f0e", "#2ca02c"])
    cmap_actions.set_bad("#dddddd")
    norm_actions = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap_actions.N)

    cmap_gap = plt.get_cmap("magma").copy()
    cmap_gap.set_bad("#dddddd")

    cmap_support = plt.get_cmap("Blues").copy()
    cmap_support.set_bad("#dddddd")

    # Non-uniform bin widths require their actual edges, not imshow.
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
    panels = [
        (dominant_action, cmap_actions, norm_actions, "Dominant action", None),
        (mean_gap, cmap_gap, None, "Mean action gap", "Q(best) − Q(second best)"),
        (support_map, cmap_support, None, "State coverage", "Observations"),
    ]
    for ax, (values, cmap, norm, title, label) in zip(axes, panels):
        mesh = ax.pcolormesh(
            x_edges, y_edges, np.ma.masked_invalid(values),
            cmap=cmap, norm=norm, shading="flat",
            edgecolors="white", linewidth=0.25,
            **({"vmin": 0} if norm is None else {}),
        )
        ax.set_facecolor("#dddddd")
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.set_ylim(y_edges[-1], y_edges[0])
        ax.set_xticks([-0.8, -0.5, -0.2, 0, 0.2, 0.5, 0.8])
        ax.set_yticks(y_edges)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=15, fontweight="bold")
        ax.set_xlabel("Relative predicted interception height (Δy / H)", fontsize=11)
        ax.set_ylabel("Estimated steps to interception", fontsize=11)
        ax.tick_params(labelsize=11)
        if label:
            fig.colorbar(mesh, ax=ax, label=label, shrink=0.9)
        else:
            ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(
                ["#1f77b4", "#ff7f0e", "#2ca02c", "#dddddd"],
                ["NOOP", "UP", "DOWN", "Insufficient / tied"]
            )], loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2,
                frameon=False, fontsize=10)
    fig.suptitle(
        f"Incoming ball · predicted interception · refined central bins | ≥{min_samples} observations and ≥{min_episodes} episodes per supported cell",
        fontsize=15, fontweight="bold",
    )
    fig.savefig(figure_dir / "policy_heatmap_interception_time.png", dpi=300)
    plt.close(fig)

    summary_rows = []
    labels = ["NOOP", "UP", "DOWN"]
    for iy in range(ny):
        for ix in range(nx):
            summary_rows.append({
                "x_low": float(x_edges[ix]),
                "x_high": float(x_edges[ix + 1]),
                "steps_low": float(y_edges[iy]),
                "steps_high": float(y_edges[iy + 1]),
                "observations": int(totals[iy, ix]),
                "episodes": int(episode_counts[iy, ix]),
                "noop": int(counts[iy, ix, 0]),
                "up": int(counts[iy, ix, 1]),
                "down": int(counts[iy, ix, 2]),
                "supported": bool(supported[iy, ix]),
                "dominance": float(dominance[iy, ix]) if np.isfinite(dominance[iy, ix]) else np.nan,
                "mean_action_gap": float(mean_gap[iy, ix]) if np.isfinite(mean_gap[iy, ix]) else np.nan,
                "dominant_action": labels[int(dominant_action[iy, ix])] if np.isfinite(dominant_action[iy, ix]) else "",
            })
    save_records(summary_rows, figure_dir / "policy_heatmap_interception_time_cells.csv")

    print(
        f"Interception-time heatmap: {totals.sum()} incoming states | "
        f"{supported.sum()}/{supported.size} supported cells"
    )


def visualize_policy(
    checkpoint_path: str,
    num_episodes: int = 10,
    seed_start: int = 1000,
    gamma: float = 0.99,
    figures_root: str | None = None,
    results_root: str | None = None,
) -> None:
    """Analyze a trained DQN policy and save visualizations."""
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive.")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("Gamma must be between 0 and 1.")

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    experiment_name = path.parent.name

    figures_dir = (Path(figures_root) if figures_root else PROJECT_ROOT / "figures") / experiment_name
    results_dir = ((Path(results_root) if results_root else PROJECT_ROOT / "experiments" / "results") / experiment_name)

    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    activation = checkpoint.get("activation", "relu")
    double_dqn = checkpoint.get("double_dqn", False)

    agent = DQNAgent(
        num_actions=3,
        device=device,
        activation=activation,
        double_dqn=double_dqn,
    )

    agent.online_network.load_state_dict(checkpoint["online_network"])
    agent.target_network.load_state_dict(checkpoint["target_network"])
    agent.online_network.eval()
    agent.target_network.eval()

    del checkpoint
    gc.collect()

    print(f"Experiment: {experiment_name}")
    print(f"Device: {device}")
    print(f"Episodes: {num_episodes}")
    print(f"Activation: {activation}")
    print(f"Double DQN: {double_dqn}")

    records = collect_policy_data(
        agent=agent,
        num_episodes=num_episodes,
        seed_start=seed_start,
        gamma=gamma,
    )

    save_records(records, results_dir / "policy_analysis.csv")

    plot_td_errors(records, figures_dir)
    plot_q_values(records, figures_dir)
    plot_q_advantages(records, figures_dir)
    plot_policy_heatmap(records, figures_dir)
    plot_conditioned_heatmaps(records, figures_dir)
    plot_interception_policy_heatmap(records, figures_dir)

    errors = np.array([row["td_error"] for row in records], dtype=np.float64)

    print("\nPolicy analysis completed!")
    print(f"Transitions: {len(records)}")
    print(f"Mean TD error: {errors.mean():.4f}")
    print(f"Mean absolute TD error: {np.abs(errors).mean():.4f}")
    print(f"TD error std: {errors.std():.4f}")
    print(f"Figures: {figures_dir}")
    print(f"Results: {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--figures-root", type=str, default=None)
    parser.add_argument("--results-root", type=str, default=None)
    args = parser.parse_args()

    visualize_policy(
        checkpoint_path=args.checkpoint,
        num_episodes=args.episodes,
        seed_start=args.seed_start,
        gamma=args.gamma,
        figures_root=args.figures_root,
        results_root=args.results_root,
    )
