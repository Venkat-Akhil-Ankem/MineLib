# Mathematical Formulations

This document describes the exact mathematical formulations for all three
problem classes implemented in this repository, as defined in:

> Espinoza, D., Goycoolea, M., Moreno, E., & Newman, A. (2013).
> **MineLib: A library of open pit mining problems**.
> *Annals of Operations Research*, 206(1), 93–114.

---

## Notation

| Symbol | Meaning |
|--------|---------|
| $B$ | Set of all blocks in the mine |
| $v_b$ | Economic value of block $b$ (can be negative for waste) |
| $w_b$ | Tonnage of block $b$ |
| $\text{Pred}(b)$ | Set of predecessor blocks of $b$ (must be extracted first) |
| $T$ | Set of time periods $\{1, \ldots, \tau\}$ |
| $D$ | Set of destinations (e.g., mill, waste dump) |
| $v_{b,d}$ | Value of block $b$ sent to destination $d$ |
| $r$ | Discount rate per period |

---

## 1. Ultimate Pit Limit Problem (UPIT)

**Decision variables:**
$$x_b \in \{0, 1\}, \quad b \in B$$

where $x_b = 1$ means block $b$ is extracted.

**Formulation:**
$$\max \sum_{b \in B} v_b \cdot x_b$$

$$\text{s.t.} \quad x_b \leq x_p \quad \forall b \in B, \; \forall p \in \text{Pred}(b)$$

$$0 \leq x_b \leq 1 \quad \forall b \in B$$

**Key property:** The constraint matrix is totally unimodular (TU), so the LP
relaxation always has an integer optimal solution. UPIT can be solved in
polynomial time as a **maximum closure problem** (equivalent to max-flow / min-cut).

**Max-flow encoding:**
- Source $s$, sink $t$
- $s \to b$ with capacity $v_b$ for all $b$ with $v_b > 0$
- $b \to t$ with capacity $|v_b|$ for all $b$ with $v_b < 0$
- $b \to p$ with capacity $\infty$ for all precedence arcs $(b, p)$

Optimal pit = nodes reachable from $s$ in the residual graph after max-flow.

---

## 2. Constrained Pit Limit Problem (CPIT)

CPIT adds resource constraints to UPIT:

$$\max \sum_{b \in B} v_b \cdot x_b$$

$$\text{s.t.} \quad x_b \leq x_p \quad \forall b \in B, \; \forall p \in \text{Pred}(b)$$

$$L^{\text{mine}} \leq \sum_{b \in B} w_b \cdot x_b \leq U^{\text{mine}}$$

$$L^{\text{proc}} \leq \sum_{b \in B} w_b^{\text{ore}} \cdot x_b \leq U^{\text{proc}}$$

$$x_b \in \{0, 1\} \quad \forall b \in B$$

**Note:** Adding resource constraints destroys TU property → becomes NP-hard (MIP).

---

## 3. Precedence-Constrained Production Scheduling (PCPSP)

The hardest problem: schedule extraction **over multiple time periods** to
maximize NPV.

**Decision variables:**
$$x_{b,d,t} \in \{0, 1\}, \quad b \in B, \; d \in D, \; t \in T$$

where $x_{b,d,t} = 1$ means block $b$ is extracted in period $t$ and sent to destination $d$.

**Formulation:**

$$\max \sum_{t \in T} \sum_{b \in B} \sum_{d \in D} \frac{v_{b,d}}{(1+r)^t} \cdot x_{b,d,t}$$

**Constraints:**

**(1) Temporal precedence:** For each block $b$, all predecessors must be extracted no later than $b$:
$$\sum_{\tau=1}^{t} \sum_{d \in D} x_{p,d,\tau} \geq \sum_{\tau=1}^{t} \sum_{d \in D} x_{b,d,\tau} \quad \forall b \in B, \; p \in \text{Pred}(b), \; t \in T$$

**(2) Extract at most once:**
$$\sum_{t \in T} \sum_{d \in D} x_{b,d,t} \leq 1 \quad \forall b \in B$$

**(3) Mining capacity** (upper and lower bounds per period):
$$L_t^{\text{mine}} \leq \sum_{b \in B} \sum_{d \in D} w_b \cdot x_{b,d,t} \leq U_t^{\text{mine}} \quad \forall t \in T$$

**(4) Processing capacity** (ore sent to mill):
$$L_t^{\text{proc}} \leq \sum_{b \in B} w_b^{\text{ore}} \cdot x_{b,\text{mill},t} \leq U_t^{\text{proc}} \quad \forall t \in T$$

**(5) Binary:**
$$x_{b,d,t} \in \{0, 1\} \quad \forall b \in B, \; d \in D, \; t \in T$$

**Size:** With $|B|$ blocks, $|D|$ destinations, and $|T|$ periods:
- Variables: $|B| \cdot |D| \cdot |T|$
- Precedence constraints: $|T| \cdot \sum_{b} |\text{Pred}(b)|$

For the marvin instance: $53K \times 2 \times 15 = 1.6M$ variables — requires
heuristics or decomposition.

---

## Solution Methods

| Method | Applicable To | Complexity | Quality |
|--------|--------------|------------|---------|
| Max-flow / Pseudoflow | UPIT | $O(n^3)$ | Exact |
| LP Relaxation | CPIT, PCPSP | Poly | Upper bound |
| Branch & Bound (MIP) | CPIT, PCPSP | Exponential | Exact (slow) |
| Greedy | PCPSP | $O(nT \log n)$ | Feasible, suboptimal |
| Sliding Window | PCPSP | $O(T \cdot \text{MIP}(W))$ | Good quality |
| Local Search | PCPSP | $O(\text{iter} \cdot n)$ | Improves any solution |
| GNN + RL (Phase 2) | PCPSP | Learned | SOTA potential |

---

## Best Known Results (from MineLib paper)

| Instance | UPIT Value | PCPSP NPV (10%, 10 periods) |
|----------|-----------|------------------------------|
| mclaughlin | 99,270,288 | ~58M |
| kd | — | — |
| marvin | — | ~420M |
| p4hd | — | ~1.2B |

*Values are in the currency/unit of the original instance data.*
