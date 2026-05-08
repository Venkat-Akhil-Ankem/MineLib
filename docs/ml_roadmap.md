# Machine Learning Integration Roadmap

This document outlines the planned ML and LLM integration for the
MineLib Optimization Framework. This roadmap is designed to be
progressive — each phase builds on the previous one.

---

## Phase 2 — Machine Learning for Mine Scheduling

### 2A. Feature Engineering (Foundation)

Before applying any ML, we need rich features from the block model:

```python
# src/ml/features.py (planned)
def extract_block_features(block_model: BlockModel) -> np.ndarray:
    """
    Features per block:
      - Economic value (raw)
      - Depth / bench index (normalized)
      - Ore grade
      - Tonnage
      - Number of predecessors (local graph degree)
      - Number of successors
      - Longest path to surface (from utils/precedence.py)
      - Local neighborhood value (average of 26-block neighbourhood)
      - Discounted value at each period (T features)
    """
```

**Why it matters:** Good features dramatically improve ML model quality
and interpretability. These features are also useful for the GNN.

---

### 2B. Block Value Prediction with GNN

**Problem:** In practice, block economic values are uncertain (grade
uncertainty, price uncertainty). We want to predict the value of undrilled
blocks from nearby drilled blocks.

**Architecture: Graph Neural Network (GNN)**

```python
# src/ml/gnn_predictor.py (planned)
# Uses PyTorch Geometric

import torch
from torch_geometric.nn import GCNConv, SAGEConv

class BlockValueGNN(torch.nn.Module):
    """
    Graph Neural Network for block value prediction.

    Graph structure:
      - Nodes = blocks
      - Edges = adjacency (6-connected or 26-connected 3D neighbourhood)
      - Node features = [grade, depth, x, y, ...known attributes...]
      - Target = economic value

    Trained on blocks with known values; predicts for unknown blocks.
    """
    def __init__(self, in_channels, hidden, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.head  = torch.nn.Linear(hidden, out_channels)
    ...
```

**Training data:** Use MineLib instances as ground truth; simulate partial
knowledge by masking some block values and predicting the rest.

**Research angle:** Compare GNN predictions vs. kriging (traditional
geostatistical method). This is publishable.

---

### 2C. ML-Guided Block Prioritization (Scheduling)

**Problem:** The greedy scheduler uses hand-crafted priority metrics (NPV
per tonne, grade, etc.). Can we learn a better priority function?

**Approach: Learning to Rank**

```python
# src/ml/learned_priority.py (planned)
from sklearn.ensemble import GradientBoostingRegressor

class LearnedPriorityScheduler:
    """
    Trains a ranking model on optimal (or near-optimal) PCPSP solutions.

    For each block in a known-good schedule:
      - Features: block attributes, depth, neighborhood stats
      - Target: period it was assigned in the optimal schedule

    At inference time: rank available blocks by predicted priority.
    Much faster than MIP, better than hand-crafted greedy.
    """
```

**Training:** Generate many small toy instances, solve them optimally
(via MIP), and use those schedules as training labels.

---

### 2D. Reinforcement Learning for Production Scheduling

**Problem:** PCPSP can be framed as a sequential decision process —
at each period, an agent decides which blocks to extract.

**Formulation:**
- **State:** Current extraction status + available blocks + remaining capacity
- **Action:** Set of blocks to extract in this period
- **Reward:** Discounted NPV of extracted blocks (immediate) + future value
- **Environment:** The mine scheduling MDP

```python
# src/ml/rl_scheduler.py (planned)
# Uses Stable-Baselines3 or RLlib

from stable_baselines3 import PPO

class MineSchedulingEnv(gym.Env):
    """
    OpenAI Gym environment for mine production scheduling.
    """
    def reset(self): ...
    def step(self, action): ...
    def reward(self): ...
```

**Why RL?** RL agents can discover novel scheduling strategies that no
hand-crafted heuristic would find, especially for complex constraint
combinations.

---

### 2E. ML-Guided MIP (Branch-and-Bound Improvement)

**Problem:** MIP solvers spend most time in branching decisions. ML can
help by predicting which variable to branch on next (imitation learning
from strong branching).

This is state-of-the-art research (Gasse et al., 2019; Nair et al., 2020).

```python
# src/ml/branching.py (planned)
# Requires custom MIP solver hook (via PySCIPOpt or Gurobi callbacks)
class NeuralBranchingPolicy:
    """
    GNN-based branching policy trained on PCPSP instances.
    Learns from expert strong branching decisions.
    """
```

**Research angle:** Apply neural branching to PCPSP for the first time.
High-impact contribution.

---

## Phase 3 — LLM Integration

### 3A. Natural Language Problem Setup

Allow users to describe their mine scheduling problem in plain English:

```python
# src/llm/nl_interface.py (planned)

user_prompt = """
    I have a copper mine with 15,000 blocks, a 10% discount rate,
    and want to maximize NPV over 15 years. My mining fleet can handle
    2 million tonnes per year, and the mill processes 800,000 tonnes/year.
    The slope angle is 45 degrees.
"""

# LLM translates this into a structured config:
config = LLMProblemParser(user_prompt).parse()
# → PCPSPInstance(n_periods=15, discount_rate=0.10, ...)
```

### 3B. LLM-Assisted Hyperparameter Tuning

```python
# Let an LLM analyze solver results and suggest better parameters:
llm_advisor = SolverAdvisor(model="claude-3-sonnet")
suggestion = llm_advisor.suggest_parameters(
    instance_stats=instance.summary(),
    solver_result=solution.to_dict(),
)
# → "Try window_size=7 for this instance size. The greedy solution
#    used only 60% of mining capacity — increase lower bounds."
```

### 3C. Automated Experiment Reporting

```python
# Auto-generate research report from benchmark results
reporter = LLMReporter(model="claude-3-sonnet")
report = reporter.generate_report(
    benchmark_results=results,
    template="research_paper_section",
)
# → LaTeX-formatted results section with analysis
```

---

## Implementation Priority

```
Phase 1 (Now):          Core optimization ✓
Phase 2A (Next):        Feature engineering
Phase 2B (Month 2-3):   GNN block value prediction
Phase 2C (Month 3-4):   Learned priority scheduling
Phase 2D (Month 4-6):   RL scheduling environment
Phase 2E (Month 6+):    Neural branching (research)
Phase 3  (Month 6+):    LLM interfaces
```

---

## Papers to Read for Each Phase

| Phase | Paper |
|-------|-------|
| 2B | Gilmer et al. (2017) — Neural Message Passing for Quantum Chemistry |
| 2B | Jiang et al. (2021) — Graph Neural Networks for Block Model |
| 2C | Mazyavkina et al. (2021) — RL for Combinatorial Optimization (survey) |
| 2D | Nazari et al. (2018) — RL for VRP |
| 2E | Gasse et al. (2019) — Exact Combinatorial Optimization with GNNs |
| 2E | Nair et al. (2020) — Solving MIPs with ML |
| 3  | Huang et al. (2024) — LLM for Optimization (survey) |

---

## CV / GitHub Impact

Each phase produces a concrete, demonstrable artifact:

- **Phase 2B:** "GNN-based block value prediction on MineLib — compared to kriging baseline"
- **Phase 2C:** "Learning to rank blocks for production scheduling"
- **Phase 2D:** "Deep RL environment for open-pit mine scheduling (Gym-compatible)"
- **Phase 2E:** "Neural branching for PCPSP"
- **Phase 3:** "LLM-powered mine scheduling assistant"

Each of these is either a conference paper contribution or a strong GitHub
project that demonstrates ML + Operations Research skills to employers.
