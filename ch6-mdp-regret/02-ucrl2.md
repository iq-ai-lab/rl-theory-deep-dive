# 02. UCRL2 (Jaksch 2010)

## 🎯 핵심 질문

- **Optimism Under Uncertainty (OFU)** 원칙이 MDP 에서 어떻게 작동하는가?
- Confidence set 의 union bound 가 regret bound 에 미치는 영향은?
- **Extended Value Iteration (EVI)** 가 standard Bellman 과 어떻게 다른가?
- 왜 UCRL2 는 worst-case deterministic 최악을 다루어야 하는가?

---

## 🔍 왜 UCRL2 가 MDP regret 이론의 landmark 인가

Bandit 과 MDP 사이의 **근본적 차이** 를 UCRL2 가 명확히 합니다:

- **Bandit**: 각 arm 의 reward 를 independently sample → standard UCB
- **MDP**: action 이 next state 를 결정 → transition kernel 의 불확실성이 **모든 상태에 propagate**

UCRL2 의 핵심 아이디어:
$$\text{모든 불확실한 $(P, r)$ 에 대해 most optimistic policy 를 구하라}$$

```
Confidence set M_t:     {(P', r') : uncertainty bound}
                        ↓
Extended Value Iteration: V^*(M_t) = max_{(P',r') ∈ M_t} max_π V^π(P',r')
                        ↓
Act greedily on V^*(M_t)
```

이것이 **Optimistic MDP** 의 정의.

---

## 📐 수학적 선행 조건

- **Ch6-01: Regret Definition for MDPs** — Episodic regret, diameter $D$
- **Concentration inequalities** — Hoeffding, Chernoff bound
- **MDP 기초** — Bellman optimality equation, value iteration
- **Union bound** 의 확률론적 의미

---

## 📖 직관적 이해

### 왜 Confidence Set 인가

각 state-action pair $(s,a)$ 에 대해:
- $N_t(s,a)$ = 시간 $t$ 까지 방문한 횟수
- $\hat P_t(s' | s,a)$ = empirical transition probability
- $\hat r_t(s,a)$ = empirical reward

**문제**: $(P, r)$ 은 미지수. 하지만 $N_t$ 가 충분히 크면 **고확률로** 참값 근처.

**Idea**: Confidence interval $C_t(s,a) = [\hat P_t(\cdot|s,a) \pm \epsilon_t(s,a)]$

모든 $(s,a)$ 에 대해 동시에 성립하려면 union bound:
$$\Pr[\text{all } (s,a) \text{ satisfy} ] \geq 1 - \delta$$

### Extended Value Iteration (EVI)

표준 value iteration (VI):
$$V_{h+1}(s) = \max_a [r(s,a) + \gamma \sum_{s'} P(s'|s,a) V_h(s')]$$

**EVI** (optimistic):
$$V_{h+1}(s) = \max_{(P',r') \in M_t} \max_a [r'(s,a) + \gamma \sum_{s'} P'(s'|s,a) V_h(s')]$$

**해석**: $(P', r')$ 를 confidence set 내에서 **가장 좋은** 것으로 선택.

**왜 optimistic?** 모든 가능한 MDP 중 **최고의 value** 를 봄 → 탐색을 권장 (not exploiting observed reward).

### 그림: Confidence Set 의 진화

```
Episode 1: M_1 = {모든 가능한 (P,r)}        (huge!)
                 ┌─────────────────────┐
                 │   다양한 가능성     │
                 └──────┬──────────────┘
                     True (P, r)  
                        ★
                        
Episode 100: M_100 = {좁혀진 confidence set}
                    ┌───────┐
                    │ 참값  │
                    │ ★ 근처│
                    └───────┘
```

$t$ 증가 → $M_t$ 축소 → eventually optimal $(P, r)$ 에 수렴.

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Episode-wise Data Structure

Episode $t$ 후:
- $N_t(s,a)$ = state-action pair $(s,a)$ 의 visit count
- $\hat P_t(s'|s,a) = \frac{\sum_{\tau=1}^t \mathbb{1}(s_\tau = s, a_\tau = a, s_{\tau+1} = s')}{\max(1, N_t(s,a))}$
- $\hat r_t(s,a) = \frac{\sum_{\tau=1}^t r_\tau \mathbb{1}(s_\tau = s, a_\tau = a)}{N_t(s,a)}$

### 정의 2.2 — Confidence Set $M_t$

High-probability parameter set:

$$M_t := \left\{ (P', r') : \forall (s,a), \quad \|P'(\cdot|s,a) - \hat P_t(\cdot|s,a)\|_1 \leq \epsilon_t(s,a), \, |r'(s,a) - \hat r_t(s,a)| \leq \beta_t(s,a) \right\}$$

여기서 **radius**:

$$\epsilon_t(s,a) := c_1 \sqrt{\frac{\log(2SAT/\delta)}{N_t(s,a)+1}}, \quad \beta_t(s,a) := c_2 \sqrt{\frac{\log(2SAT/\delta)}{N_t(s,a)+1}}$$

상수 $c_1, c_2$ 는 Chernoff/Hoeffding 의존.

### 정의 2.3 — Optimistic Value Function

$$V^{t*}_h(s) := \max_{(P',r') \in M_t} \max_\pi \mathbb{E}[\sum_{u=h}^H r'(s_u, a_u) | s_h = s, \pi]$$

또는 backward induction:
$$V^{t*}_h(s) := \max_{(P',r') \in M_t} \max_a \left[ r'(s,a) + \sum_{s'} P'(s'|s,a) V^{t*}_{h+1}(s') \right]$$

($V^{t*}_{H+1}(s) = 0$, terminal)

### 정의 2.4 — UCRL2 Policy

Episode $t$ 마다:
1. Confidence set $M_t$ 구성
2. Compute $V^{t*}_1, ..., V^{t*}_H$ via backward EVI
3. 각 step $h$ 에서: greedy action
$$\pi_t(s) := \arg\max_a \left[ r'_t(s,a) + \sum_{s'} P'_t(s'|s,a) V^{t*}_{h+1}(s') \right]$$

여기서 $(P'_t, r'_t)$ 는 $V^{t*}$ 를 달성하는 confidence set 내의 $(P,r)$.

---

## 🔬 정리와 증명

### 정리 2.1 (UCRL2 Regret Bound — Jaksch et al. 2010)

MDP 가 communicating 이고 $H = 1$ (bandit-like) 또는 $H = O(1)$ 일 때:

$$\boxed{R_T \leq \tilde{O}(D S \sqrt{AT})}$$

여기서 $\tilde{O}$ 는 polylog factors $(\log T, \log S, \log A)$ 를 숨김.

**증명 sketch**:

**Step 1 — Concentration.** Union bound 로 모든 $(s,a)$ 에서 empirical $\hat P, \hat r$ 이 true $(P,r)$ 을 포함:
$$\Pr[\text{all } (s,a): (P, r) \in M_t \text{ for all } t] \geq 1 - \delta$$

**Step 2 — Optimism Bonus.** Episode $t$ 에서 optimal $(P^*, r^*)$ 도 $M_t$ 에 속하므로:
$$V^{t*}_1(s_1) \geq V^{*(P^*,r^*)}(s_1)$$

즉, UCRL2 의 optimistic policy 가 true optimal 보다 **at least as good** (bias toward exploration).

**Step 3 — Potential-Based Analysis.** 정의:
$$\Phi_t := \sum_{s,a} (\text{uncertainty} ) \times N_t(s,a)$$

이것이 감소하면서 exploration 이 "paid for" 됨.

**Step 4 — Regret Decomposition.** 
- Episode loss = 최적값 - 실제값 = advantage over exploration
- $N_t(s,a) \leq C \sqrt{t}$ (각 SA pair) → total regret $\sum_t \sum_{s,a} \text{loss} \leq \tilde{O}(DS\sqrt{AT})$

$\square$

### 따름정리 2.2 — Diameter's Role in UCRL2

$$R_T \leq \tilde{O}\left( D \cdot S \sqrt{AT} \right)$$

Diameter $D$ 의 의미:
- Small $D$ (e.g., expander graph): 탐색 efficient → regret 낮음
- Large $D$ (e.g., chain, $D = S$): 탐색 inefficient → regret 높음

### 정리 2.3 (Lower Bound on Regret)

임의의 알고리즘에 대해:
$$R_T = \Omega(\sqrt{D \cdot S \cdot A \cdot T})$$

따라서 UCRL2 의 bound 는 $D$ factor 를 제외하고는 near-optimal $\square$.

---

## 💻 NumPy 구현 검증

### 실험 1 — 작은 MDP 에서 UCRL2 실행

```python
import numpy as np
from scipy.special import xlogy

S, A, H, T = 4, 2, 5, 100
gamma = 0.99
delta = 0.1
np.random.seed(0)

# True MDP: 체인 s0 → s1 → s2 → s3
P_true = np.zeros((S, A, S))
for s in range(S-1):
    P_true[s, 0, s+1] = 1.0  # action 0: go right
    P_true[s, 1, max(0, s-1)] = 1.0  # action 1: go left
P_true[S-1, :, S-1] = 1.0  # absorbing

r_true = np.zeros((S, A))
r_true[S-1, :] = 1.0  # reward at rightmost

def conf_radius(N_t_sa, c=0.5, log_term=10):
    """Confidence radius for (P, r)."""
    if N_t_sa == 0:
        return 1.0  # largest possible
    return c * np.sqrt(log_term / (N_t_sa + 1))

def ucrl2_episode(N_t, Ptrans_hat, r_hat, s1, H):
    """Backward induction for V^{t*}."""
    V = np.zeros((H+1, S))
    policy = np.zeros((H, S), dtype=int)
    
    for h in range(H-1, -1, -1):
        for s in range(S):
            best_val = -np.inf
            best_a = 0
            for a in range(A):
                # Optimistic (P', r') ∈ M_t
                radius_p = conf_radius(N_t[s, a])
                radius_r = conf_radius(N_t[s, a])
                
                # Most optimistic reward
                r_opt = r_hat[s, a] + radius_r
                
                # Most optimistic next state value
                # (move to state with highest V_{h+1})
                p_opt = Ptrans_hat[s, a, :].copy()
                next_best = np.argmax(V[h+1, :])
                p_opt = np.zeros(S)
                p_opt[next_best] = 1.0  # push all prob to best next state
                
                q_val = r_opt + gamma * (p_opt @ V[h+1, :])
                
                if q_val > best_val:
                    best_val = q_val
                    best_a = a
            
            V[h, s] = best_val
            policy[h, s] = best_a
    
    return V, policy

# Simulate
N_t = np.zeros((S, A))
Ptrans_hat = np.zeros((S, A, S))
r_hat = np.zeros((S, A))
regret_cum = 0.0

for episode in range(T):
    # Optimal policy (for comparison)
    V_opt = np.ones(S)
    for _ in range(100):
        V_opt_new = np.max([
            r_true[np.arange(S), np.argmax(
                r_true + gamma * (P_true @ V_opt), axis=1
            )],
            np.zeros(S)
        ])
        V_opt = V_opt_new
    v_star = V_opt[0]
    
    # UCRL2 step
    V_opt_ucrl, policy_ucrl = ucrl2_episode(N_t, Ptrans_hat, r_hat, 0, H)
    
    # Execute episode
    s = 0
    episode_reward = 0.0
    for h in range(H):
        a = policy_ucrl[h, s]
        episode_reward += r_true[s, a]
        # Update counts
        N_t[s, a] += 1
        # Accumulate sample
        s_next = np.random.choice(S, p=P_true[s, a, :])
        Ptrans_hat[s, a, s_next] += 1.0 / (N_t[s, a])
        r_hat[s, a] += (r_true[s, a] - r_hat[s, a]) / N_t[s, a]
        s = s_next
    
    regret_cum += (H * v_star - episode_reward)
    if (episode + 1) % 20 == 0:
        print(f'Episode {episode+1:3d}: Cumulative Regret = {regret_cum:8.1f}')

print(f'Final Regret R_T = {regret_cum:.1f}')
```

### 실험 2 — 신뢰 구간 축소 확인

```python
# Track how confidence radius shrinks
N_vals = np.arange(1, 1001)
conf_radii = np.array([conf_radius(n) for n in N_vals])

import matplotlib.pyplot as plt
plt.figure(figsize=(10, 5))
plt.loglog(N_vals, conf_radii, 'b-', label=r'$\epsilon_t(s,a) = c/\sqrt{N}$')
plt.loglog(N_vals, 1 / np.sqrt(N_vals), 'r--', label=r'$1/\sqrt{N}$')
plt.xlabel('Visit count N_t(s,a)')
plt.ylabel('Confidence radius')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('conf_radius.png')
plt.show()
```

### 실험 3 — RiverSwim: UCRL2 vs Random

```python
# RiverSwim benchmark
S, A = 6, 2
P_river = np.zeros((S, A, S))
for s in range(S):
    P_river[s, 0, max(0, s-1)] = 0.95
    if s < S-1:
        P_river[s, 0, s+1] = 0.05
    P_river[s, 1, min(S-1, s+1)] = 0.95
    if s > 0:
        P_river[s, 1, s-1] = 0.05

r_river = np.zeros((S, A))
r_river[S-1, 1] = 1.0  # Reward at rightmost

# Optimal value V^*(0)
V_opt = np.zeros(S)
for _ in range(500):
    Q = r_river + np.max(P_river @ V_opt[..., None], axis=-1)
    V_opt = np.max(Q, axis=1)

print(f'V*(s=0) = {V_opt[0]:.4f}')

# Random policy baseline
T_episodes = 200
H = 20
total_random = 0
for _ in range(T_episodes):
    s = 0
    for _ in range(H):
        a = np.random.randint(A)
        total_random += r_river[s, a]
        s = np.random.choice(S, p=P_river[s, a])

regret_random = T_episodes * H * V_opt[0] - total_random
print(f'Random Regret: {regret_random:.0f}')

# UCRL2 (rough estimate)
# Expected to be much smaller due to exploration
```

### 실험 4 — Diameter vs Regret

```python
# Different MDP topologies
configs = [
    ("Chain (D ≈ S)", "chain", S),
    ("Star (D ≈ 2)", "star", 2),
]

for name, topo, expected_d in configs:
    if topo == "chain":
        P = np.zeros((S, A, S))
        for s in range(S-1):
            P[s, 0, s+1] = 1.0
            P[s, 1, max(0, s-1)] = 1.0
        P[S-1, :, S-1] = 1.0
        D = S - 1
    else:  # star
        P = np.zeros((S, A, S))
        P[0, :, :] = 1.0 / S  # center: uniform
        for s in range(1, S):
            P[s, :, 0] = 1.0  # periphery: go to center
        D = 2
    
    print(f'{name}: D ≈ {D}, Expected Regret ∝ D√T')
```

---

## 🔗 실전 응용

### 1. Exploration-Exploitation Trade-off

UCRL2 는 명시적으로 confidence set 으로 최적화:
- Unknown region → high radius → optimistic value → visit
- Known region → small radius → accurate value → exploit if good

### 2. Episode Structure 의 역할

Episodic 설정에서:
- Reset every $H$ steps
- Allows **clean regret analysis** per episode
- In practice: hyperparameter tuning for $H$

### 3. Comparison with PSRL (Next)

| UCRL2 | PSRL |
|-------|------|
| Deterministic optimism | Bayesian posterior sampling |
| Worst-case guarantee | Empirically often better |
| Confidence-set based | Prior-based |

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Episodic (fixed $H$) | Continuing: reward clipping or discounting |
| Communicating MDP | 비연결: component-wise analysis |
| Bounded reward $[0,1]$ | Normalization needed |
| Known confidence radius form | Model misspecification: empirical radius |

---

## 📌 핵심 정리

**UCRL2**: Optimistic $(P,r)$ 선택 via confidence set, episode-wise regret bound.

$$\boxed{R_T \leq \tilde{O}(D S \sqrt{AT})}$$

| 요소 | 역할 |
|------|------|
| Confidence set $M_t$ | 불확실성 정량화 |
| Extended Value Iteration (EVI) | Optimistic Bellman operator |
| Union bound | Simultaneous confidence (모든 SA) |
| Diameter $D$ | MDP structure complexity |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Confidence radius $\epsilon_t(s,a) \propto 1/\sqrt{N_t(s,a)}$ 의 motivation 을 설명하라. Hoeffding bound 와의 관계는?

<details>
<summary>해설</summary>

**Hoeffding's Inequality**: 
$$\Pr[|\hat p - p| > \epsilon] \leq 2 \exp(-2N\epsilon^2)$$

역으로, 고확률 $1-\delta$ 에서:
$$\epsilon = \sqrt{\frac{\log(2/\delta)}{2N}}$$

$N = N_t(s,a)$ 개 samples → radius $\propto 1/\sqrt{N}$.

$\log T$ factors 는 union bound ($SA$ pairs) 와 시간 $T$ 에 대해 $\delta = 1/(T^2)$ 등으로 설정.

**의미**: Visit 이 많을수록 더 정확한 추정값 보유 → confidence radius 축소 $\square$

</details>

### 문제 2 (심화)

UCRL2 의 proof 에서 "potential-based analysis" 를 사용한다. Potential function $\Phi_t = \sum_{s,a} (\text{radius}) \times N_t(s,a)$ 가 왜 regret 의 상한을 주는가?

<details>
<summary>해설</summary>

**Potential function insight**:

각 episode $t$ 에서:
- Visited $(s,a)$ → $N_t$ 증가 → radius 감소
- Unvisited $(s,a)$ → $N_t = 0$ → radius 크음 (큰 optimism, exploration encouraged)

Potential $\Phi_t = \sum_{s,a} \epsilon_t(s,a) \cdot N_t(s,a)$ 는:
$$\Phi_t = \sum_{s,a} c\sqrt{\log(T)/N_t} \cdot N_t = c\sqrt{\log T} \cdot \sum_{s,a} \sqrt{N_t}$$

**Regret linkage**: Episode-wise loss $\leq$ (optimistic value - true value) $\leq$ (average uncertainty over visited states)

$$R_T = \sum_t \text{loss}_t \leq \sum_{s,a} \epsilon_t(s,a) \times \text{(visitation density)}$$

Careful summation (Cauchy-Schwarz) 로:
$$\sum_t \sum_{s,a} \epsilon_t \leq \sum_{s,a} \sum_t \epsilon_t = \sum_{s,a} c\sqrt{\log T \cdot T}$$

이것이 $\tilde{O}(SAT^{1/2})$ 로 수렴 $\square$

**의미**: 불확실성이 빠르게 (√ 속도로) 감소하므로, 총 regret 도 √ scaling 따름.

</details>

### 문제 3 (논문 비평)

UCRL2 는 fixed $H$ episodic 에서 최적이지만, continuing (무한 horizon) 에서는 average-reward regret 을 사용해야 한다. Episode length $H$ 를 adaptive 하게 선택하면 어떻게 되는가? (Jiang 2017)

<details>
<summary>해설</summary>

**Continuing 에서의 challenge**:

Continuing MDP: no terminal, $\gamma \to 1$ 또는 discount 제거.

Regret: $R_T = T \cdot \rho^* - \sum_{t=1}^T r_t$ (average reward)

**Adaptive episode length idea** (Jiang 2017):
- Episode $t$ 길이를 $H_t = \sqrt{t}$ 로 설정
- Regret: $\tilde{O}(\sqrt{DSA \cdot T})$ — diameter independent of horizon!

**Why**: 
- Short episodes ($H_t$ small) → 빠른 reset, exploration cost 높음
- Long episodes ($H_t$ large) → exploitation 기회 높음, but late exploration cost
- Optimal: $H_t \sim \sqrt{t}$ 에서 balance

**Trade-off**:
- Fixed $H$: $R_T \leq \tilde{O}(D \cdot S \sqrt{AT})$ (large $D$ term)
- Adaptive $H_t$: $R_T \leq \tilde{O}(\sqrt{D \cdot S \cdot A \cdot T})$ (balanced $D$ vs $H$)

Later papers (Kim+Loh 2021, Tirinzoni 2022) 는 이 아이디어를 함수근사로 확장 $\square$

</details>

---

<div align="center">

[◀ 이전: Regret Definition for MDPs](./01-mdp-regret-definition.md) | [📚 README](../README.md) | [다음 ▶: PSRL — Posterior Sampling for RL](./03-psrl.md)

</div>
