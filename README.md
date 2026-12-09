# Atari Pong with Deep Q-Learning

[Report (Italian)](docs/REPORT.md) | [License: MIT](LICENSE)

## 👥 Group and Project Information

- **Group members:** Lorenzo La Rocca
- **Project ID:** 34

## 📝 Project Description

This project implements a Deep Q-Network (DQN) agent to play Atari Pong using PyTorch and Gymnasium. A convolutional neural network processes four stacked grayscale frames to learn a policy through experience replay, epsilon-greedy exploration, and a target network.

Additional experiments investigate exploration schedules, Double DQN, and rally-based reward shaping to analyze their effects on learning efficiency, Q-value estimation, and agent performance. The learned policy is further investigated through TD-error distributions, centered action advantages, geometry-based policy heatmaps, and a score occlusion experiment combining performance evaluation with paired Grad-CAM analysis.

> 📖 **Official Report:** For theoretical details, architecture, experimental analysis, and limitations, see [REPORT.md](docs/REPORT.md).

## 🎮 Gameplay Demo

The following demo showcases the trained DQN agent playing Atari Pong. The X-Ray visualization combines gameplay, network observations, Grad-CAM saliency maps, and Q-value estimates for each available action.

<!-- Upload gameplay_demo.mp4 here using the GitHub web editor to insert the video URL. -->

## 🛠 Technical Reproducibility

### 1. Data and Environment Setup

**Prerequisites:** Git, Conda, and a CUDA-enabled GPU (recommended for local training).

Clone the repository and create the environment:

```bash
git clone https://github.com/lorelarocca2001/Atari-Pong-Deep-RL.git
cd Atari-Pong-Deep-RL

conda env create -f environment.yml
conda activate dl-project
```

**Dataset:** No external dataset is required. Training observations and rewards are generated online using the `ALE/Pong-v5` environment provided by Gymnasium and `ale-py`. The experience replay buffer is populated during training.

**Google Colab:** All final training experiments were conducted on Google Colab using an NVIDIA Tesla T4 GPU. The `setup.ipynb` notebook provides the workflow for repository setup, dependency installation, training, checkpoint recovery, evaluation, and visualization. Enable a GPU runtime, mount Google Drive, clone the repository, install the dependencies, and authenticate with Weights & Biases using your own credentials. Do not store API keys in the notebook.

The notebook uses `/content/drive/MyDrive/Atari-Pong-Deep-RL` for persistent experiment artifacts. Adjust checkpoint and output paths to match the selected experiment. The commands below use repository-relative paths for local execution; when running on Colab, use the corresponding Google Drive paths for persistent outputs.

### 2. Network Training

Run the following commands from the repository root.

**Baseline DQN Training:**

```bash
python -m src.training.train --config experiments/configs/dqn_baseline.yaml
```

**Improved Model Training — Reward Shaping:**

```bash
python -m src.training.train --config experiments/configs/dqn_reward_shaping.yaml
```

**Additional Experiments — Epsilon-Greedy Ablation:**

```bash
python -m src.training.train --config experiments/configs/dqn_exponential.yaml
python -m src.training.train --config experiments/configs/dqn_constant.yaml
```

**Additional Experiment — Double DQN:**

```bash
python -m src.training.train --config experiments/configs/dqn_double.yaml
```

All final experiments use 6,000,000 environment steps and training seed 42. Training hyperparameters and exploration strategies are specified in the corresponding YAML configuration files. Training checkpoints and logs are stored in separate experiment directories according to the experiment configuration.

**Resume Training:**

```bash
python -m src.training.train \
  --config experiments/configs/dqn_baseline.yaml \
  --resume-from experiments/checkpoints/<RUN_NAME>/dqn_step_2800000.pth
```

Replace placeholders such as `<RUN_NAME>` with actual experiment directory names before executing the commands. Use an existing checkpoint and the configuration associated with that training run.

### 3. Evaluation

Models are evaluated over 100 episodes using epsilon = 0.01 and seeds from 1000 to 1099. All models are evaluated using the original Pong reward, including the model trained with reward shaping.

**Baseline Evaluation:**

```bash
python -m src.evaluation.final_evaluation \
  --checkpoints experiments/checkpoints/<BASELINE_RUN>/dqn_step_6000000.pth \
  --output-dir experiments/results \
  --episodes 100 \
  --epsilon 0.01 \
  --seed-start 1000
```

**Improved Model Evaluation — Reward Shaping:**

```bash
python -m src.evaluation.final_evaluation \
  --checkpoints experiments/checkpoints/<REWARD_SHAPING_RUN>/dqn_step_6000000.pth \
  --output-dir experiments/results \
  --episodes 100 \
  --epsilon 0.01 \
  --seed-start 1000
```

The same evaluation command can be used for the exponential decay, constant epsilon, and Double DQN models by providing their respective checkpoints.

Results are saved as `metrics.csv` and `episode_rewards.csv` in the corresponding experiment results directory.

**Experimental Results:**

The following table summarizes the final evaluation results obtained after 6,000,000 training steps. Each model was evaluated over 100 episodes.

| Model | Mean Reward | Std. Dev. | Win Rate |
|---|---:|---:|---:|
| DQN Baseline | 17.75 | 1.84 | 100% |
| DQN + Exponential Epsilon Decay | 17.31 | 2.22 | 100% |
| DQN + Constant Epsilon | 18.38 | 1.84 | 100% |
| Double DQN | 18.79 | 1.56 | 100% |
| **DQN + Reward Shaping** | **18.81** | **1.55** | **100%** |

Reward shaping achieved the highest mean reward, Double DQN reduced empirical Q-value estimation errors compared with the baseline, and constant epsilon reached the +10 moving-average training reward threshold using 43.5% fewer environment steps than the baseline. Results are based on a single training run per configuration; standard deviations describe variability across evaluation episodes.

### 4. Gameplay Recording

Generate a gameplay video of the trained agent, including Grad-CAM visualizations and Q-value estimates:

```bash
python -m src.evaluation.record_xray_gameplay_gradcam \
  --checkpoint experiments/checkpoints/<BASELINE_RUN>/dqn_step_6000000.pth \
  --output experiments/results/<BASELINE_RUN>/gameplay.mp4 \
  --seed 1000 \
  --gradcam-layer features.0 \
  --gradcam-frequency 5 \
  --max-steps 4000
```

The generated MP4 video displays the agent's gameplay alongside Grad-CAM saliency maps and action-value estimates.

### 5. Q-Value Estimation Analysis

To analyze Q-value estimation errors for DQN and Double DQN:

```bash
python -m src.evaluation.analyze_overestimation \
  --checkpoints \
    experiments/checkpoints/<BASELINE_RUN>/dqn_step_6000000.pth \
    experiments/checkpoints/<DOUBLE_DQN_RUN>/dqn_step_6000000.pth \
  --output-dir experiments/results \
  --episodes 100 \
  --epsilon 0.01 \
  --gamma 0.99 \
  --seed-start 1000
```

This analysis compares predicted Q-values with observed discounted returns to investigate differences in empirical value estimation between DQN and Double DQN.

### 6. Policy Visualization and Interpretability

To reproduce the policy analysis of the final baseline checkpoint:

```bash
python -m src.evaluation.visualize_policy \
  --checkpoint experiments/checkpoints/<BASELINE_RUN>/dqn_step_6000000.pth \
  --episodes 100 \
  --seed-start 1000 \
  --gamma 0.99 \
  --figures-root figures \
  --results-root experiments/results
```

Unlike the final performance evaluation, this analysis uses a purely greedy policy (epsilon = 0). It generates TD-error distributions, Q-value and centered action-advantage plots, and interception-based policy heatmaps (Dominant Action, Mean Action Gap, and State Coverage).

Figures are saved in `figures/<BASELINE_RUN>/policy_analysis/`. The transition-level `policy_analysis.csv` and aggregated `policy_heatmap_interception_time_cells.csv` are saved in `experiments/results/<BASELINE_RUN>/policy_analysis/`. The geometric features used to construct the heatmaps are extracted only for interpretation and are not provided to the DQN.

### 7. Score Occlusion Analysis

To evaluate the baseline with and without the score region masked, using the same checkpoint and matched evaluation seeds:

```bash
python -m src.evaluation.analyze_score_occlusion \
  --checkpoint experiments/checkpoints/<BASELINE_RUN>/dqn_step_6000000.pth \
  --episodes 100 \
  --epsilon 0.01 \
  --seed-start 1000 \
  --output-dir experiments/results/<BASELINE_RUN>/score_occlusion
```

The experiment compares the original input with an input whose upper score region is masked before preprocessing. Both conditions use the original environment reward and the same trained network, without retraining.

### 8. Paired Grad-CAM Analysis

To investigate changes in saliency and greedy decisions on matched game states:

```bash
python -m src.evaluation.analyze_score_gradcam \
  --checkpoint experiments/checkpoints/<BASELINE_RUN>/dqn_step_6000000.pth \
  --seed 1000 \
  --episodes 1 \
  --epsilon 0.01 \
  --max-steps 1500 \
  --gradcam-frequency 5 \
  --gradcam-layer features.0 \
  --output-dir experiments/results/<BASELINE_RUN>/score_gradcam
```

The analysis compares original and score-occluded inputs from the same sampled states, using the original greedy action as the common Grad-CAM target. It measures the score-region saliency fraction, Action Change Rate, and mean absolute Q-value difference. The report discusses the resulting evidence and limitations.

Detailed experimental results and discussions are provided in the official report.

---

*For the declaration of individual contributions and the use of AI tools, refer to [REPORT.md](docs/REPORT.md).*
