"""Run the full DQN knapsack experiment and regenerate paper assets.

Usage from the project root:
    python experiments/run_experiments.py --episodes 500 --test-size 300
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

# Allow running the script directly from the project root without installation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.baselines import dynamic_programming_optimal, greedy_value_density
from src.dqn_agent import DQNAgent
from src.environment import KnapsackEnv


def run_policy(agent: DQNAgent, env: KnapsackEnv) -> float:
    state = env.reset()
    done = False
    while not done:
        action = agent.act(state, epsilon=0.0)
        state, _, done, _ = env.step(action)
    return float(env.total_value)


def evaluate_agent(
    agent: DQNAgent,
    distribution: str,
    n_instances: int,
    n_items: int,
    seed: int,
) -> Dict[str, float]:
    rows: List[Tuple[float, float, float, float, float, float]] = []
    dqn_wins = 0

    for i in range(n_instances):
        env = KnapsackEnv(n_items=n_items, distribution=distribution, seed=seed + i)

        start = time.perf_counter()
        dqn_value = run_policy(agent, env)
        dqn_time = time.perf_counter() - start

        start = time.perf_counter()
        greedy_value = greedy_value_density(env.weights, env.values, env.capacity)
        greedy_time = time.perf_counter() - start

        start = time.perf_counter()
        optimal_value = dynamic_programming_optimal(env.weights, env.values, env.capacity)
        dp_time = time.perf_counter() - start

        if dqn_value > greedy_value + 1e-6:
            dqn_wins += 1
        rows.append((dqn_value, greedy_value, optimal_value, dqn_time, greedy_time, dp_time))

    arr = np.asarray(rows, dtype=float)
    dqn_values = arr[:, 0]
    greedy_values = arr[:, 1]
    optimal_values = arr[:, 2]

    return {
        "distribution": distribution,
        "instances": n_instances,
        "dqn_avg_value": float(np.mean(dqn_values)),
        "greedy_avg_value": float(np.mean(greedy_values)),
        "optimal_avg_value": float(np.mean(optimal_values)),
        "dqn_ratio": float(np.mean(dqn_values / optimal_values)),
        "greedy_ratio": float(np.mean(greedy_values / optimal_values)),
        "dqn_win_rate_vs_greedy": float(dqn_wins / n_instances),
        "dqn_avg_ms": float(np.mean(arr[:, 3]) * 1000),
        "greedy_avg_ms": float(np.mean(arr[:, 4]) * 1000),
        "dp_avg_ms": float(np.mean(arr[:, 5]) * 1000),
    }


def train_agent(
    episodes: int,
    train_distribution: str,
    validation_size: int,
    n_items: int,
    seed: int,
) -> Tuple[DQNAgent, pd.DataFrame, Dict[str, float]]:
    agent = DQNAgent(seed=seed)
    env = KnapsackEnv(n_items=n_items, distribution=train_distribution, seed=seed + 1)
    logs: List[Dict[str, float]] = []
    losses: List[float] = []
    best_score = -np.inf
    best_checkpoint = None
    best_metadata: Dict[str, float] = {}

    for episode in range(1, episodes + 1):
        state = env.reset()
        done = False
        episode_return = 0.0
        epsilon = max(0.03, 1.0 - episode / (episodes * 0.75))

        while not done:
            action = agent.act(state, epsilon=epsilon)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, float(done))
            loss = agent.learn(batch_size=64, learn_every=2, target_update_every=100)
            if loss is not None:
                losses.append(loss)
            state = next_state
            episode_return += reward

        log_row = {
            "episode": episode,
            "episode_return": episode_return,
            "epsilon": epsilon,
            "loss": float(np.mean(losses[-100:])) if losses else np.nan,
            "validation_dqn_ratio": np.nan,
            "validation_greedy_ratio": np.nan,
        }

        if episode % 100 == 0 or episode == episodes:
            validation = evaluate_agent(
                agent=agent,
                distribution="trap",
                n_instances=validation_size,
                n_items=n_items,
                seed=seed + 900,
            )
            log_row["validation_dqn_ratio"] = validation["dqn_ratio"]
            log_row["validation_greedy_ratio"] = validation["greedy_ratio"]

            if validation["dqn_ratio"] > best_score:
                best_score = validation["dqn_ratio"]
                best_checkpoint = {
                    key: value.detach().clone()
                    for key, value in agent.q_network.state_dict().items()
                }
                best_metadata = {
                    "best_episode": episode,
                    "best_validation_dqn_ratio": validation["dqn_ratio"],
                    "best_validation_greedy_ratio": validation["greedy_ratio"],
                    "best_validation_win_rate_vs_greedy": validation["dqn_win_rate_vs_greedy"],
                }

        logs.append(log_row)

    if best_checkpoint is not None:
        agent.q_network.load_state_dict(best_checkpoint)
        agent.target_network.load_state_dict(best_checkpoint)

    return agent, pd.DataFrame(logs), best_metadata


def write_latex_results(metrics: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Veri seti & DP optimum & Greedy & DQN & Greedy/Opt. & DQN/Opt. \\",
        r"\midrule",
    ]
    for _, row in metrics.iterrows():
        lines.append(
            f"{row['distribution_label']} & {row['optimal_avg_value']:.2f} & "
            f"{row['greedy_avg_value']:.2f} & {row['dqn_avg_value']:.2f} & "
            f"{row['greedy_ratio']:.3f} & {row['dqn_ratio']:.3f} \\\\" 
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output_dir / "results_main.tex").write_text("\n".join(lines), encoding="utf-8")

    runtime_lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Veri seti & Greedy (ms) & DQN (ms) & DP (ms) \\",
        r"\midrule",
    ]
    for _, row in metrics.iterrows():
        runtime_lines.append(
            f"{row['distribution_label']} & {row['greedy_avg_ms']:.3f} & "
            f"{row['dqn_avg_ms']:.3f} & {row['dp_avg_ms']:.3f} \\\\" 
        )
    runtime_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (output_dir / "runtime.tex").write_text("\n".join(runtime_lines), encoding="utf-8")


def make_plots(logs: pd.DataFrame, metrics: pd.DataFrame, figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)

    rolling_return = logs["episode_return"].rolling(window=25, min_periods=1).mean()
    plt.figure(figsize=(6.2, 3.6))
    plt.plot(logs["episode"], rolling_return)
    plt.xlabel("Eğitim bölümü")
    plt.ylabel("25-bölümlük ortalama ödül")
    plt.title("DQN eğitim eğrisi")
    plt.tight_layout()
    plt.savefig(figure_dir / "training_curve.pdf")
    plt.close()

    validation = logs.dropna(subset=["validation_dqn_ratio"])
    plt.figure(figsize=(6.2, 3.6))
    plt.plot(validation["episode"], validation["validation_dqn_ratio"], marker="o", label="DQN")
    plt.plot(validation["episode"], validation["validation_greedy_ratio"], marker="o", label="Greedy")
    plt.xlabel("Eğitim bölümü")
    plt.ylabel("Optimuma oran")
    plt.title("Doğrulama performansı")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "validation_curve.pdf")
    plt.close()

    x = np.arange(len(metrics))
    width = 0.35
    plt.figure(figsize=(6.2, 3.6))
    plt.bar(x - width / 2, metrics["greedy_ratio"], width, label="Greedy")
    plt.bar(x + width / 2, metrics["dqn_ratio"], width, label="DQN")
    plt.xticks(x, metrics["distribution_label"], rotation=15, ha="right")
    plt.ylabel("Optimuma oran")
    plt.ylim(0.0, 1.08)
    plt.title("Görülmemiş test örneklerinde başarı")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "approximation_ratios.pdf")
    plt.close()

    plt.figure(figsize=(6.2, 3.6))
    plt.bar(metrics["distribution_label"], metrics["dqn_win_rate_vs_greedy"])
    plt.xticks(rotation=15, ha="right")
    plt.ylabel("DQN'in Greedy'yi geçme oranı")
    plt.ylim(0.0, 1.05)
    plt.title("DQN - Greedy karşılaştırması")
    plt.tight_layout()
    plt.savefig(figure_dir / "win_rate.pdf")
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DQN ile 0/1 Knapsack deneyi")
    parser.add_argument("--episodes", type=int, default=500, help="Eğitim bölüm sayısı")
    parser.add_argument("--test-size", type=int, default=300, help="Her test dağılımı için örnek sayısı")
    parser.add_argument("--validation-size", type=int, default=100, help="Doğrulama örneği sayısı")
    parser.add_argument("--n-items", type=int, default=25, help="Her problem örneğindeki eşya sayısı")
    parser.add_argument("--train-distribution", type=str, default="trap", choices=["trap", "uniform", "correlated", "mixed"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = PROJECT_ROOT / "results"
    models_dir = PROJECT_ROOT / "models"
    latex_tables_dir = PROJECT_ROOT / "latex" / "tables"
    latex_figures_dir = PROJECT_ROOT / "latex" / "figures"
    results_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    start_time = time.perf_counter()
    agent, logs, best_metadata = train_agent(
        episodes=args.episodes,
        train_distribution=args.train_distribution,
        validation_size=args.validation_size,
        n_items=args.n_items,
        seed=args.seed,
    )
    training_seconds = time.perf_counter() - start_time

    labels = {
        "trap": "Greedy-tuzak",
        "uniform": "Rastgele",
        "correlated": "Korelasyonlu",
        "mixed": "Karma",
    }
    metric_rows = []
    for distribution in ["trap", "uniform", "correlated", "mixed"]:
        row = evaluate_agent(
            agent=agent,
            distribution=distribution,
            n_instances=args.test_size,
            n_items=args.n_items,
            seed=2024,
        )
        row["distribution_label"] = labels[distribution]
        metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows)
    logs.to_csv(results_dir / "training_log.csv", index=False)
    metrics.to_csv(results_dir / "metrics.csv", index=False)

    checkpoint = agent.state_dict()
    checkpoint.update(
        {
            "train_distribution": args.train_distribution,
            "n_items": args.n_items,
            "seed": args.seed,
            "best_metadata": best_metadata,
        }
    )
    torch.save(checkpoint, models_dir / "dqn_knapsack.pt")

    summary = {
        "episodes": args.episodes,
        "test_size": args.test_size,
        "validation_size": args.validation_size,
        "n_items": args.n_items,
        "train_distribution": args.train_distribution,
        "seed": args.seed,
        "training_seconds": training_seconds,
        **best_metadata,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    write_latex_results(metrics, latex_tables_dir)
    make_plots(logs, metrics, latex_figures_dir)

    print("Experiment completed.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(metrics[["distribution", "dqn_ratio", "greedy_ratio", "dqn_win_rate_vs_greedy"]].to_string(index=False))
    sys.stdout.flush()
    sys.stderr.flush()


if __name__ == "__main__":
    main()
    os._exit(0)
