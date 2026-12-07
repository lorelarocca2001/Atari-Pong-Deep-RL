"""Save pre-loss states from a trained Pong DQN (greedy evaluation).
Run from the repository root: python -m src.evaluation.analyze_failure_cases
"""
import argparse
import csv
import json
from collections import deque
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.dqn import DQN
from src.utils.pong_environment import PongEnvironment
from src.evaluation.visualize_policy import extract_game_positions, estimate_motion

ACTIONS = ('NOOP', 'UP', 'DOWN')
PROJECT_ROOT = Path(__file__).resolve().parents[2]
POSITION_KEYS = ('relative_ball_y', 'ball_x', 'ball_x_px', 'ball_y_px',
                 'paddle_y_px', 'screen_height', 'screen_width', 'contact_x',
                 'wall_top', 'wall_bottom')


def write_csv(path, rows, fields=None):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rgb_frame(env):
    frame = np.asarray(env.env.render())
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f'Expected RGB frame, got {frame.shape}')
    return frame.copy()


def raw_gradcam(network, state, action, device, layer_name):
    captured = {}
    def hook(module, inputs, output):
        captured['activation'] = output
    layer = dict(network.named_modules())[layer_name]
    if not isinstance(layer, torch.nn.Conv2d):
        raise ValueError('Grad-CAM requires a convolutional layer.')
    handle = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            q = network(torch.as_tensor(state, device=device).unsqueeze(0))
            activation = captured['activation']
            gradient, = torch.autograd.grad(q[0, action], activation)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activation).sum(dim=1).relu()[0]
            return cv2.resize(cam.detach().cpu().numpy(), (84, 84),
                              interpolation=cv2.INTER_LINEAR)
    finally:
        handle.remove()


def save_rgb(path, frame):
    if not cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Could not save {path}')


def selected_indices(length):
    # t=0 is the pre-action observation of the transition producing reward -1.
    offsets = (29, 20, 15, 10, 5, 3, 1, 0)
    return sorted({length - 1 - offset for offset in offsets if offset < length}
                  | {0})


def draw_sequence(path, entries, images, loss_step, title, cam=False):
    cols = min(4, len(entries))
    rows = (len(entries) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 4.0 * rows),
                             squeeze=False, layout='constrained')
    for ax in axes.flat:
        ax.axis('off')
    for ax, entry, image in zip(axes.flat, entries, images):
        row = entry['row']
        offset = row['step'] - loss_step
        ax.imshow(image, interpolation='nearest')
        ax.set_title(f"t={offset:+d} | {row['action_name']} | gap={row['action_gap']:.4f}",
                     fontsize=10)
        q = f"NOOP {row['q_noop']:.3f} | UP {row['q_up']:.3f} | DOWN {row['q_down']:.3f}"
        t = row['steps_to_contact']
        dy = row['predicted_relative_y']
        geometry = f'T={t:.2f} | relative y={dy:+.3f}' if t is not None and dy is not None else 'Interception estimate unavailable'
        ax.text(.5, -.035, q + '\n' + geometry, transform=ax.transAxes,
                ha='center', va='top', fontsize=8)
    fig.suptitle(title + (' | Grad-CAM: selected action, common peak' if cam else ' | RGB pre-action states'), fontsize=14)
    fig.savefig(path, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def save_failure(directory, entries, after_frame, network, device, layer, no_gradcam):
    directory.mkdir(parents=True, exist_ok=False)
    frames = directory / 'rgb_frames'
    frames.mkdir()
    loss_step = entries[-1]['row']['step']
    rows = []
    for entry in entries:
        row = entry['row']
        offset = row['step'] - loss_step
        name = f'pre_{-offset:03d}.png'
        save_rgb(frames / name, entry['frame'])
        rows.append(dict(relative_step=offset, rgb_file=f'rgb_frames/{name}', **row))
    write_csv(directory / 'states.csv', rows)
    np.savez_compressed(directory / 'frame_stacks.npz',
                        states=np.stack([entry['state'] for entry in entries]),
                        steps=np.array([row['step'] for row in rows]))
    save_rgb(directory / 'post_loss_frame.png', after_frame)
    chosen = [entries[i] for i in selected_indices(len(entries))]
    title = f"{directory.name} | point lost at step {loss_step}"
    draw_sequence(directory / 'rgb_sequence.png', chosen,
                  [entry['frame'] for entry in chosen], loss_step, title)
    if not no_gradcam:
        cams = [raw_gradcam(network, entry['state'], entry['row']['action'], device, layer)
                for entry in chosen]
        peak = max(float(cam.max()) for cam in cams)
        overlays = []
        for entry, cam in zip(chosen, cams):
            # Overlay on the last preprocessed observation, not the RGB render.
            gray = entry['state'][-1].astype(np.uint8)
            base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            scaled = np.clip(cam / peak, 0, 1) if peak > 0 else np.zeros_like(cam)
            heat = cv2.cvtColor(cv2.applyColorMap((scaled * 255).astype(np.uint8),
                                                cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
            alpha = .6 * scaled[..., None]
            overlay = (base * (1 - alpha) + heat * alpha).astype(np.uint8)
            overlays.append(overlay)
        draw_sequence(directory / 'gradcam_sequence.png', chosen, overlays,
                      loss_step, title, cam=True)
        (directory / 'gradcam_metadata.json').write_text(json.dumps({
            'layer': layer, 'target': 'selected greedy action per state',
            'shared_peak': peak, 'sampled_steps': [e['row']['step'] for e in chosen]
        }, indent=2))
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--seed-start', type=int, default=1000)
    parser.add_argument('--window', type=int, default=30)
    parser.add_argument('--gradcam-layer', default='features.0',
                        choices=['features.0', 'features.2', 'features.4'])
    parser.add_argument('--no-gradcam', action='store_true')
    parser.add_argument('--output-dir', default=None)
    args = parser.parse_args()
    if args.episodes < 1 or args.window < 1:
        parser.error('episodes and window must be positive')
    checkpoint_path = Path(args.checkpoint)
    output = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / 'experiments' / 'results' / checkpoint_path.parent.name / 'failure_cases')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'failure_summary.csv').exists() or any(output.glob('failure_[0-9]*')):
        raise FileExistsError(f'Choose a new output directory to avoid overwriting: {output}')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    network = DQN(num_actions=3, activation=checkpoint.get('activation', 'relu')).to(device)
    network.load_state_dict(checkpoint['online_network'])
    network.eval()
    checkpoint_step = checkpoint.get('step')
    del checkpoint
    summary, episodes = [], []
    env = PongEnvironment(num_frames=4, rally_bonus=0.0)
    try:
        for episode in range(1, args.episodes + 1):
            seed = args.seed_start + episode - 1
            state = env.reset(seed=seed)
            history = deque(maxlen=args.window)
            previous = None
            step = 0
            points_won = points_lost = 0
            while True:
                frame = rgb_frame(env)
                positions = extract_game_positions(frame)
                motion = estimate_motion(positions, previous)
                with torch.no_grad():
                    q = network(torch.as_tensor(state, device=device).unsqueeze(0))[0].cpu().numpy()
                action = int(q.argmax())
                ordered = np.sort(q)
                # Copy state before step: frame stack may be mutable.
                entry = {'frame': frame, 'state': np.array(state, copy=True), 'row': {
                    'episode': episode, 'seed': seed, 'step': step,
                    'action': action, 'action_name': ACTIONS[action],
                    'q_noop': float(q[0]), 'q_up': float(q[1]), 'q_down': float(q[2]),
                    'action_gap': float(ordered[-1] - ordered[-2]),
                    **{key: None for key in POSITION_KEYS}, **(positions or {}), **motion}}
                next_state, reward, terminated, truncated, info = env.step(action)
                reward = float(info.get('original_reward', reward))
                entry['row']['reward'] = reward
                entry['row']['terminated'] = bool(terminated)
                entry['row']['truncated'] = bool(truncated)
                history.append(entry)
                if reward < 0:
                    points_lost += 1
                    failure_id = len(summary) + 1
                    directory = output / f'failure_{failure_id:03d}'
                    n = save_failure(directory, list(history), rgb_frame(env), network,
                                     device, args.gradcam_layer, args.no_gradcam)
                    summary.append(dict(failure_id=failure_id, episode=episode, seed=seed,
                                        loss_step=step, states_saved=n, points_won=points_won,
                                        points_lost=points_lost, directory=directory.name))
                    print(f'Failure {failure_id}: seed={seed}, step={step}, saved={n}', flush=True)
                elif reward > 0:
                    points_won += 1
                if reward != 0:
                    history.clear()  # Never include states from the preceding point.
                    previous = None
                else:
                    previous = positions
                state = next_state
                step += 1
                if terminated or truncated:
                    break
            episodes.append(dict(episode=episode, seed=seed, steps=step,
                                 points_won=points_won, points_lost=points_lost,
                                 reward=points_won-points_lost, terminated=terminated,
                                 truncated=truncated))
            print(f'Episode {episode}: {points_won}-{points_lost}, steps={step}', flush=True)
    finally:
        env.close()
    write_csv(output / 'failure_summary.csv', summary,
              ['failure_id','episode','seed','loss_step','states_saved','points_won','points_lost','directory'])
    write_csv(output / 'episode_summary.csv', episodes)
    (output / 'protocol.json').write_text(json.dumps({
        'checkpoint': str(checkpoint_path), 'checkpoint_step': checkpoint_step,
        'epsilon': 0, 'window': args.window, 'seed_start': args.seed_start,
        'episodes': args.episodes, 'gradcam_layer': None if args.no_gradcam else args.gradcam_layer,
        'time_reference': 't=0 is the state before the action whose transition returns a negative reward',
        'failure_count': len(summary)
    }, indent=2, default=str))
    print(f'Completed: {len(summary)} failures | {output}')


if __name__ == '__main__':
    main()
