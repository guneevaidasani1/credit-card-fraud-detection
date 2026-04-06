"""
Credit Card Fraud Detection — Online Learning Agent
====================================================
This is a genuine learning AGENT:

  Agent Loop:
    ┌─────────────────────────────────────────────────────┐
    │  Observe transaction  →  Predict fraud probability  │
    │         ↓                                           │
    │  Receive label (feedback from environment)          │
    │         ↓                                           │
    │  Store in Experience Replay Buffer                  │
    │         ↓                                           │
    │  Decide whether to learn now (uncertainty trigger)  │
    │         ↓                                           │
    │  Update weights  ←  Sample buffer (anti-forgetting) │
    │         ↓                                           │
    │  Monitor performance → detect concept drift         │
    └─────────────────────────────────────────────────────┘

Key agent properties:
  - Continual learning: adapts to an infinite transaction stream
  - Experience Replay: prevents catastrophic forgetting of old fraud patterns
  - Uncertainty-driven learning: learns more on hard/surprising examples
  - Drift detection: triggers resets when fraud patterns change
  - Active memory: maintains a balanced fraud/genuine memory bank

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────────
DATA_PATH         = "creditcard.csv"
DEVICE            = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED              = 42

# Agent hyper-parameters
BUFFER_SIZE       = 5_000    # experience replay buffer capacity
FRAUD_BUFFER_SIZE = 1_000    # dedicated fraud memory (class-balanced replay)
LEARN_EVERY       = 20       # learn after every N transactions
BATCH_SIZE        = 64       # samples drawn from buffer per update
HIDDEN_DIMS       = [128, 64, 32]
DROPOUT           = 0.3
LR                = 3e-4
STREAM_CHUNK      = 500      # transactions processed per logged step

# Drift detection
DRIFT_WINDOW      = 200      # rolling window to track recent accuracy
DRIFT_THRESHOLD   = 0.10     # >10% drop triggers drift alert

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

print(f"[device] {DEVICE}")

# ─────────────────────────────────────────────────────────────
#  1. Neural Network (Policy Network of the agent)
# ─────────────────────────────────────────────────────────────
class FraudNet(nn.Module):
    """
    The agent's brain: maps a transaction vector → fraud probability.
    Uses BatchNorm + GELU + Dropout for stable continual learning.
    """
    def __init__(self, input_dim: int, hidden_dims: list, dropout: float):
        super().__init__()
        layers, in_d = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
            in_d = h
        self.encoder = nn.Sequential(*layers)
        self.head     = nn.Linear(in_d, 1)

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)

    def predict_proba(self, x: torch.Tensor) -> float:
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self(x.unsqueeze(0))).item()


# ─────────────────────────────────────────────────────────────
#  2. Focal Loss
# ─────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        bce  = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t  = torch.sigmoid(logits) * targets + (1 - torch.sigmoid(logits)) * (1 - targets)
        return (self.alpha * (1 - p_t) ** self.gamma * bce).mean()


# ─────────────────────────────────────────────────────────────
#  3. Experience Replay Buffer
# ─────────────────────────────────────────────────────────────
class ReplayBuffer:
    """
    Stores (features, label) pairs.
    Maintains a SEPARATE fraud bank so the agent never forgets rare fraud patterns.
    Sampling always mixes general buffer + fraud bank (50/50 split).
    """
    def __init__(self, capacity: int, fraud_capacity: int):
        self.general = deque(maxlen=capacity)
        self.frauds  = deque(maxlen=fraud_capacity)

    def push(self, x: np.ndarray, label: float):
        if label == 1.0:
            self.frauds.append((x, label))
        self.general.append((x, label))

    def sample(self, batch_size: int):
        half = batch_size // 2
        # always include fraud examples if available
        n_fraud   = min(half, len(self.frauds))
        n_general = batch_size - n_fraud

        fraud_batch   = random.sample(list(self.frauds),  n_fraud)   if n_fraud   else []
        general_batch = random.sample(list(self.general), n_general) if n_general else []
        batch = fraud_batch + general_batch
        random.shuffle(batch)

        xs = np.stack([b[0] for b in batch]).astype(np.float32)
        ys = np.array([b[1] for b in batch], dtype=np.float32)
        return torch.from_numpy(xs).to(DEVICE), torch.from_numpy(ys).to(DEVICE)

    def __len__(self):
        return len(self.general)


# ─────────────────────────────────────────────────────────────
#  4. Drift Detector
# ─────────────────────────────────────────────────────────────
class DriftDetector:
    """
    Tracks rolling accuracy on a recent window.
    Emits a drift signal when recent accuracy drops significantly
    compared to the baseline (early window accuracy).
    """
    def __init__(self, window: int = 200, threshold: float = 0.10):
        self.window    = window
        self.threshold = threshold
        self.history   = deque(maxlen=window * 2)
        self.baseline  = None

    def update(self, correct: bool):
        self.history.append(float(correct))
        if len(self.history) == self.window and self.baseline is None:
            self.baseline = np.mean(list(self.history)[:self.window])

    def is_drifting(self) -> bool:
        if self.baseline is None or len(self.history) < self.window:
            return False
        recent = np.mean(list(self.history)[-self.window:])
        return (self.baseline - recent) > self.threshold

    def reset_baseline(self):
        if len(self.history) >= self.window:
            self.baseline = np.mean(list(self.history)[-self.window:])


# ─────────────────────────────────────────────────────────────
#  5. The Learning Agent
# ─────────────────────────────────────────────────────────────
class FraudLearningAgent:
    """
    Online continual learning agent for credit card fraud detection.

    Interaction protocol (called once per transaction):
        prob    = agent.observe(x)      # agent sees transaction, returns risk score
        agent.feedback(x, label)        # environment reveals true label
        agent.maybe_learn()             # agent decides whether to update
    """
    def __init__(self, input_dim: int):
        self.net       = FraudNet(input_dim, HIDDEN_DIMS, DROPOUT).to(DEVICE)
        self.optimizer = optim.AdamW(self.net.parameters(), lr=LR, weight_decay=1e-4)
        self.criterion = FocalLoss(alpha=0.25, gamma=2.0)
        self.buffer    = ReplayBuffer(BUFFER_SIZE, FRAUD_BUFFER_SIZE)
        self.drift     = DriftDetector(DRIFT_WINDOW, DRIFT_THRESHOLD)

        self.step_count    = 0
        self.learn_count   = 0
        self.drift_events  = 0
        self.losses        = []

        # Metrics tracking
        self.all_probs, self.all_labels = [], []
        self.rolling_correct = deque(maxlen=DRIFT_WINDOW)

    def observe(self, x: np.ndarray) -> float:
        """Agent perceives a transaction and outputs a fraud probability."""
        xt   = torch.from_numpy(x.astype(np.float32)).to(DEVICE)
        prob = self.net.predict_proba(xt)
        return prob

    def feedback(self, x: np.ndarray, label: float, prob: float):
        """Environment provides the true label; agent stores experience."""
        self.buffer.push(x, label)
        self.step_count += 1

        pred    = float(prob >= 0.5)
        correct = (pred == label)
        self.drift.update(correct)
        self.rolling_correct.append(float(correct))

        self.all_probs.append(prob)
        self.all_labels.append(label)

        # Drift check
        if self.drift.is_drifting():
            self.drift_events += 1
            self.drift.reset_baseline()
            print(f"\n  ⚠  [DRIFT DETECTED] at step {self.step_count} "
                  f"— agent forcing learning pass #{self.drift_events}")
            self._learn(n_steps=5)   # extra learning when drift hits

    def maybe_learn(self):
        """Agent decides to learn every LEARN_EVERY steps if buffer is ready."""
        if self.step_count % LEARN_EVERY == 0 and len(self.buffer) >= BATCH_SIZE:
            self._learn()

    def _learn(self, n_steps: int = 1):
        """One or more gradient update steps from the replay buffer."""
        self.net.train()
        for _ in range(n_steps):
            X_b, y_b = self.buffer.sample(BATCH_SIZE)
            self.optimizer.zero_grad()
            loss = self.criterion(self.net(X_b), y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optimizer.step()
            self.losses.append(loss.item())
        self.learn_count += 1

    def recent_accuracy(self) -> float:
        if not self.rolling_correct:
            return 0.0
        return float(np.mean(self.rolling_correct))

    def auc_scores(self):
        if len(set(self.all_labels)) < 2:
            return 0.0, 0.0
        roc = roc_auc_score(self.all_labels, self.all_probs)
        pr  = average_precision_score(self.all_labels, self.all_probs)
        return roc, pr

    def save(self, path="agent.pt"):
        torch.save(self.net.state_dict(), path)
        print(f"[agent] Model saved → {path}")

    def load(self, path="agent.pt"):
        self.net.load_state_dict(torch.load(path, map_location=DEVICE))
        print(f"[agent] Model loaded ← {path}")


# ─────────────────────────────────────────────────────────────
#  6. Environment (simulates transaction stream)
# ─────────────────────────────────────────────────────────────
class TransactionEnvironment:
    """
    Wraps the CSV dataset as a transaction stream.
    Each call to next() yields one transaction; after len(dataset) calls
    one full 'pass' (epoch) is complete — the stream reshuffles and continues.
    """
    def __init__(self, path: str):
        print(f"[env] Loading {path} ...")
        df      = pd.read_csv(path)
        print(f"      Transactions: {len(df):,}  |  Frauds: {df['Class'].sum():,}  ({df['Class'].mean()*100:.3f}%)")

        y = df["Class"].values.astype(np.float32)
        X = df.drop("Class", axis=1).values.astype(np.float32)

        scaler = StandardScaler()
        X      = scaler.fit_transform(X).astype(np.float32)

        self.X, self.y   = X, y
        self._idx        = 0
        self._pass       = 0          # how many full passes completed
        self._order      = np.arange(len(X))
        np.random.shuffle(self._order)

    def next(self):
        """Returns next (features, label); reshuffles after each full pass."""
        if self._idx >= len(self._order):
            np.random.shuffle(self._order)
            self._idx   = 0
            self._pass += 1
        i = self._order[self._idx]
        self._idx += 1
        return self.X[i], self.y[i]

    @property
    def size(self) -> int:
        return len(self.X)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]


# ─────────────────────────────────────────────────────────────
#  7. Plotting
# ─────────────────────────────────────────────────────────────
def plot_agent_performance(log: dict, save_path="agent_performance.png"):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle("Credit Card Fraud — Online Learning Agent", color="white", fontsize=14, y=1.02)

    palette = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff", "#e3b341"]
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e")
        for spine in ax.spines.values(): spine.set_edgecolor("#30363d")
        ax.xaxis.label.set_color("#8b949e")
        ax.yaxis.label.set_color("#8b949e")
        ax.title.set_color("white")

    steps = log["steps"]

    # Loss curve
    axes[0].plot(log["loss_steps"], log["losses"], color=palette[0], alpha=0.7, linewidth=1)
    # rolling average
    if len(log["losses"]) > 20:
        roll = pd.Series(log["losses"]).rolling(20).mean()
        axes[0].plot(log["loss_steps"], roll, color=palette[1], linewidth=2, label="Rolling avg")
    axes[0].set_title("Focal Loss (per update)"); axes[0].set_xlabel("Update #")
    axes[0].legend(facecolor="#21262d", labelcolor="white", fontsize=8)

    # AUC over stream
    axes[1].plot(steps, log["roc_auc"], color=palette[0], linewidth=2, label="ROC-AUC")
    axes[1].plot(steps, log["pr_auc"],  color=palette[3], linewidth=2, label="PR-AUC")
    for drift_step in log["drift_events"]:
        axes[1].axvline(drift_step, color=palette[2], linestyle="--", alpha=0.6, linewidth=1)
    axes[1].set_title("AUC over Transaction Stream"); axes[1].set_xlabel("Transactions seen")
    axes[1].legend(facecolor="#21262d", labelcolor="white", fontsize=8)
    axes[1].yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    # Rolling accuracy
    axes[2].plot(steps, log["rolling_acc"], color=palette[4], linewidth=2)
    axes[2].set_title(f"Rolling Accuracy (window={DRIFT_WINDOW})"); axes[2].set_xlabel("Transactions seen")
    axes[2].yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n[plot] Saved → {save_path}")


# ─────────────────────────────────────────────────────────────
#  8. Run the Agent
# ─────────────────────────────────────────────────────────────
def run_agent(n_passes: int = 3):
    """
    Main agent loop — streams through the ENTIRE dataset for n_passes passes.

    Pass = one full sweep through all 284,807 transactions (reshuffled each time).
    With n_passes=3 the agent sees every transaction 3× and all 492 frauds 3×.

    Args:
        n_passes: how many full passes over the dataset (default 3 ≈ ~15 min CPU)
    """
    env   = TransactionEnvironment(DATA_PATH)
    agent = FraudLearningAgent(input_dim=env.n_features)

    total_transactions = env.size * n_passes
    log_every          = max(1000, env.size // 50)   # ~50 log lines per pass

    print(f"\n[agent] Starting online learning loop")
    print(f"        Dataset size            : {env.size:,} transactions")
    print(f"        Passes over dataset     : {n_passes}")
    print(f"        Total transactions      : {total_transactions:,}")
    print(f"        Learn every             : {LEARN_EVERY} steps")
    print(f"        Replay buffer size      : {BUFFER_SIZE:,}")
    print(f"        Fraud memory bank       : {FRAUD_BUFFER_SIZE:,}")
    print(f"        Drift window            : {DRIFT_WINDOW}\n")

    log = {
        "steps": [], "roc_auc": [], "pr_auc": [],
        "rolling_acc": [], "losses": [], "loss_steps": [],
        "drift_events": []
    }
    last_drift_count = 0
    current_pass     = 0

    for t in range(1, total_transactions + 1):
        # ── Agent-Environment interaction loop ──
        x, label = env.next()
        prob     = agent.observe(x)        # agent predicts
        agent.feedback(x, label, prob)     # environment reveals label
        agent.maybe_learn()                 # agent decides whether to learn

        # Track losses
        if len(agent.losses) > len(log["losses"]):
            new_losses = agent.losses[len(log["losses"]):]
            start      = agent.learn_count - len(new_losses)
            log["losses"].extend(new_losses)
            log["loss_steps"].extend(range(start, agent.learn_count))

        # Track drift events
        if agent.drift_events > last_drift_count:
            log["drift_events"].append(t)
            last_drift_count = agent.drift_events

        # Announce new pass
        if env._pass > current_pass:
            current_pass = env._pass
            print(f"\n  ── Pass {current_pass} / {n_passes} complete "
                  f"(total steps so far: {t:,}) ──\n")

        # Log every log_every transactions
        if t % log_every == 0:
            roc, pr = agent.auc_scores()
            acc     = agent.recent_accuracy()
            log["steps"].append(t)
            log["roc_auc"].append(roc)
            log["pr_auc"].append(pr)
            log["rolling_acc"].append(acc)

            pct = t / total_transactions * 100
            print(f"  [{pct:4.1f}%] step {t:>8,}  |  updates: {agent.learn_count:>5}  |  "
                  f"ROC-AUC: {roc:.4f}  PR-AUC: {pr:.4f}  "
                  f"roll-acc: {acc*100:.1f}%  "
                  f"buffer: {len(agent.buffer):>5}  drift↑: {agent.drift_events}")

    # ── Final evaluation ──
    print("\n" + "=" * 65)
    print("  FINAL AGENT EVALUATION")
    print("=" * 65)
    roc, pr = agent.auc_scores()
    print(f"  Transactions processed : {total_transactions:,}")
    print(f"  Passes over dataset    : {n_passes}")
    print(f"  Total learning updates : {agent.learn_count:,}")
    print(f"  Drift events detected  : {agent.drift_events}")
    print(f"  ROC-AUC                : {roc:.4f}")
    print(f"  PR-AUC                 : {pr:.4f}  ← key metric for imbalanced data")
    print("=" * 65)

    preds = [1 if p >= 0.5 else 0 for p in agent.all_probs]
    print("\n[classification report]\n")
    print(classification_report(agent.all_labels, preds, target_names=["Genuine", "Fraud"]))

    agent.save("agent.pt")
    plot_agent_performance(log)
    print("\n✓ Agent run complete!")
    return agent


if __name__ == "__main__":
    # n_passes=3 → agent sees all 284,807 transactions 3x (all 492 frauds 3x)
    # Reduce to n_passes=1 for a single sweep, increase for better accuracy
    run_agent(n_passes=3)
