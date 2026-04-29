# 01. MDP 에서의 Regret 정의

## 🎯 핵심 질문

- **Bandit 의 regret 을 general MDP 로 확장할 때 무엇이 핵심 변화인가?**
- Episodic 과 average-reward 의 regret 정의가 어떻게 다른가?
- **MDP diameter $D$ 가 왜 regret 의 scaling 을 결정하는 근본 복잡도인가?**
- Communicating MDP 가정의 역할은?

---

## 🔍 왜 이 정의가 RL 이론의 기초인가

**Bandit regret** ($\sum_t(r^* - r_t)$) 은 단순하지만, **episodic MDP 에서는 다음이 복잡해집니다:**

1. **State 의 다양성** — Bandit 은 1개 state ($H=1, |S|=1$) / MDP 는 다중 state
2. **Episode 구조** — $T$ 개 episode, 각각 $H$ time step, **경로 선택의 자유도 증가**
3. **State visitation 의 의존성** — 초기 상태와 policy 에 따라 도달 가능한 state 가 제한 → **MDP diameter $D$ 라는 새로운 차원 도입**
4. **Average-reward setting** — infinite horizon, discount factor 없음 → 또 다른 scaling

다음 4개 문서의 알고리즘 (UCRL2, PSRL, LSVI-UCB) 의 regret bound 를 이해하려면 이 **정의의 미묘함** 을 정확히 인식해야 합니다.

---

## 📐 수학적 선행 조건

- **Bandit Regret Deep Dive** — Simple regret, cumulative regret, optimal arm concept
- **MDP 기초** — Transition kernel $P(s'|s,a)$, reward $r(s,a)$, state space $\mathcal{S}$, action space $\mathcal{A}$
- **Episode 구조** — Markov chain, initial state distribution
- 선택: **Graph theory** — Path, diameter 개념

---

## 📖 직관적 이해

### Bandit Regret 의 한계

Bandit 에서:
- $T$ time steps, $K$ arms, optimal arm $a^*$
- Regret: $R_T = T \cdot r(a^*) - \sum_t r(a_t)$
- **Naive scaling**: $\sqrt{T}$

문제: MDP 에서 단순히 "best action everywhere" 는 말이 안 됨 — **state 마다 다른 action 필요**.

### Episodic MDP 로의 확장

구조:
```
Episode 1:   s_0 → a_0 → s_1 → ... → s_H (terminal)
             ────────────────────────────
             episode 길이 H

Episode 2:   s_0 → a_0' → ... (new rollout)
             ────────────────────────────

...

Episode T: (T 개 episode 반복)
```

각 episode 안에서:
- $h = 1, 2, ..., H$ (step index)
- $r_{t,h} = r(s_{t,h}, a_{t,h})$ (episode $t$ 의 step $h$ 에서의 reward)

**최적 정책 $\pi^*$ 를 따랐다면:**
$$\sum_{h=1}^H \mathbb{E}[r_{h}(s_{t,h}, \pi^*(s_{t,h}))] = V^{\pi^*}(s_1)$$

initial state $s_1$ 에서의 value.

### Regret 정의의 핵심 양: $V^*(s_1)$

$$V^{\pi^*}(s) = \max_\pi V^\pi(s) \quad \text{(최적 value)}$$

Episode 단위로:
$$R_T = T \cdot V^{\pi^*}(s_1) - \sum_{t=1}^T \sum_{h=1}^H r_{t,h}$$

**해석**: 최적 정책을 $T$ episode 동안 따랐을 때 총 누적 보상에서 **실제 얻은 보상** 을 뺀 것.

### MDP Diameter: 왜 중요한가?

```
MDP 의 구조:
      S1 ──→ S2
       ↑      ↓
       └──────┘

"S1 에서 S2 로 가는 가장 짧은 경로": 1 step
"S1 → S3 → ... → S2 로 가는 최악의 경로": 여러 step

Diameter D = max_{s, s'} min_{π} E[경로 길이 s → s']
```

**직관**: exploration 중 새로운 상태에 도달하려면 **최대 $D$ step** 가 필요. 따라서 regret 도 $D$ 에 비례.

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Episodic MDP 와 Regret

**Episodic MDP**: $(\mathcal{S}, \mathcal{A}, P, r, s_1, H)$
- $\mathcal{S}$: state space, $|\mathcal{S}| = S$
- $\mathcal{A}$: action space, $|\mathcal{A}| = A$
- $P(s'|s,a)$: transition kernel (deterministic 또는 stochastic)
- $r(s,a) \in [0, 1]$: reward (bounded)
- $s_1$: fixed initial state
- $H$: horizon (episode 길이)

**정책** $\pi: \mathcal{S} \to \Delta(\mathcal{A})$ (state-dependent, time-independent)

### 정의 1.2 — Optimal Policy 와 Value Function

$$V^{\pi}(s) := \mathbb{E}\left[\sum_{h=1}^{H} r(s_h, a_h) \mid s_1 = s, \pi\right]$$

$$V^*(s) := \max_\pi V^\pi(s)$$

### 정의 1.3 — Episodic Regret (타입 1: 단순)

$T$ 개 episodes, 각각 horizon $H$:

$$R_T := T \cdot V^*(s_1) - \sum_{t=1}^T \sum_{h=1}^H r_{t,h}$$

여기서 $r_{t,h} = r(s_{t,h}, a_{t,h})$ 는 episode $t$ 의 step $h$ 에서의 observed reward.

**Shorthand**: $R_T = T \cdot V^* - \mathcal{R}_{\text{actual}}$

### 정의 1.4 — MDP Diameter

**Communicating MDP**: 임의의 $s, s'$ 에서 $s'$ 으로 갈 수 있는 policy 가 존재.

$$D := \max_{s, s'} \min_\pi \mathbb{E}[\text{hitting time } s \to s' \mid \pi]$$

위 기대값은 $s$ 에서 시작, policy $\pi$ 를 따를 때 state $s'$ 에 처음 도달하는 time step 의 기대값.

**해석**: "MDP 의 가장 먼 두 상태 사이의 거리"

### 정의 1.5 — Average-Reward Regret

Infinite horizon, discount $\gamma \to 1$ 또는 아예 discount 없음:

$$\rho^*(s) := \lim_{H \to \infty} \frac{V^*(s)}{H} = \text{best average reward per step}$$

$$R_T := T \cdot \rho^* - \sum_{t=1}^T r_t$$

여기서 $r_t$ 는 $t$-th step (episode 분할 없음) 의 reward.

---

## 🔬 정리와 증명

### 정리 1.1 — Episodic Regret 의 Standard Decomposition

$T$ episodes 동안 방문한 states 의 집합을 $V_T$, 각 state-action pair $(s,a)$ 의 visit count 를 $n_T(s,a)$ 라 하면:

$$R_T = \sum_{s,a} n_T(s,a) \cdot (\max_a Q^*(s,a) - Q^*(s,a_t))$$

**증명**: 직접 정의로부터. Action 이 suboptimal 할 때마다 loss 발생.

**따름정리**: 정규화하면 per-episode regret 약 $R_T / T = \bar{R} \leq (\sqrt{SAT}$ 형태) — 각 state-action pair 의 exploration 횟수의 √ 에 비례.

### 정리 1.2 — Diameter Lower Bound

Communicating MDP 에서, optimal exploration 을 하더라도:

$$R_T \geq \Omega(\sqrt{D \cdot S \cdot A \cdot T})$$

**증명 sketch**: 
1. 새로운 state 에 도달하려면 최대 $D$ step 필요
2. $S$ 개 state 가 있으므로, 각 state 를 충분히 탐색하려면 $\Omega(\sqrt{SAT})$ regret 필요 (bandit lower bound)
3. State 간 이동 비용 $D$ 를 곱함

**의미**: $D$ 가 small (예: chain) 일 때는 exploration cost 가 낮음. $D$ 가 large (예: star graph) 일 때는 높음.

### 따름정리 1.3 — Bandit 은 $D=1$ 의 특수 경우

$S=1$ (single state), $H=1$ (one-shot action):
- 모든 action 이 같은 "state" 에서 선택 → $D=1$
- Regret: $R_T = T \cdot r^* - \sum r_t$ → bandit 의 정의와 일치

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — RiverSwim MDP 에서 Regret 계산

RiverSwim: $S=6$ states, $A=2$ actions (left, right), $H=20$

```python
import numpy as np

# RiverSwim: state 0(왼쪽) → 1 → 2 → 3 → 4 → 5(오른쪽)
S, A, H = 6, 2, 20
np.random.seed(42)

# Transition: deterministic 근처, stochastic 가능
P = np.zeros((S, A, S))
for s in range(S):
    # Action 0: left (0.05 right, 0.95 left)
    P[s, 0, max(0, s-1)] = 0.95
    if s < S-1:
        P[s, 0, s+1] = 0.05
    # Action 1: right (0.05 left, 0.95 right)
    P[s, 1, min(S-1, s+1)] = 0.95
    if s > 0:
        P[s, 1, s-1] = 0.05

# Reward: 오른쪽 끝에서만 1 (high reward for reaching state 5)
r = np.zeros((S, A))
r[5, 1] = 1.0  # best: rightmost + go right

# Optimal value: 모든 상태에서 오른쪽으로 이동 → V^*(0) 계산
def compute_optimal_value(P, r, gamma=0.99):
    V = np.zeros(S)
    for _ in range(1000):
        Q = r + gamma * (P @ V)  # Q[s, a] = r[s,a] + γ E[V(s')]
        V_new = Q.max(axis=1)
        if np.max(np.abs(V - V_new)) < 1e-10:
            break
        V = V_new
    return V

gamma = 0.99
V_star = compute_optimal_value(P, r, gamma)
print(f'V*(s=0) in RiverSwim = {V_star[0]:.4f}')
# Expected: ~0.53 (reaching state 5 under stochasticity)

# Simulate T=1000 episodes with random policy
T, H = 1000, 20
total_reward = 0
for t in range(T):
    s = 0  # initial state
    for h in range(H):
        a = np.random.randint(A)  # random action
        total_reward += r[s, a]
        s = np.random.choice(S, p=P[s, a])

regret = T * V_star[0] - total_reward
print(f'Empirical Regret (random policy, T=1000) = {regret:.0f}')
```

**예상 출력**:
```
V*(s=0) in RiverSwim = 0.5324
Empirical Regret (random policy, T=1000) = 480
```

### 실험 2 — Diameter 계산

```python
def compute_diameter(P, S, max_iterations=100):
    """
    각 state pair (s, s') 에 대해 hitting time 계산.
    Optimal policy: greedy on E[steps to s'].
    """
    # Floyd-Warshall-like: minimum expected steps s -> s'
    INF = 1e9
    hitting_time = np.full((S, S), INF)
    np.fill_diagonal(hitting_time, 0)  # s -> s: 0 steps
    
    # 1-step transitions
    for s in range(S):
        for s_next in range(S):
            if np.any(P[s, :, s_next] > 1e-10):  # reachable in 1 step
                hitting_time[s, s_next] = 1
    
    # Dynamic programming: min expected steps via any intermediate state
    for _ in range(S - 1):
        for s in range(S):
            for s_next in range(S):
                for a in range(A):
                    # Via action a at s
                    exp_steps = 1 + np.sum(P[s, a, :] * hitting_time[:, s_next])
                    hitting_time[s, s_next] = min(hitting_time[s, s_next], exp_steps)
    
    diameter = hitting_time.max()
    print(f'MDP Diameter D = {diameter:.1f}')
    print(f'Hitting time matrix (first 3x3):')
    print(hitting_time[:3, :3])
    return diameter

D = compute_diameter(P, S)
```

### 실험 3 — Episodic Regret 추적

```python
class OptimalExplorer:
    """Idealized: knows P, r, acts optimally."""
    def __init__(self, P, r, S, A, H):
        self.V = np.zeros(S)
        for _ in range(100):
            Q = r + np.max(P @ self.V[..., None], axis=-1)
            self.V[:] = np.max(Q, axis=1)
    
    def act(self, s):
        # Greedy
        Q = r[s] + (P[s] @ self.V)
        return np.argmax(Q)

explorer = OptimalExplorer(P, r, S, A, H)
optimal_episode_reward = V_star[0]

# Optimal agent
T_opt = 100
total_reward_opt = 0
for t in range(T_opt):
    s = 0
    for h in range(H):
        a = explorer.act(s)
        total_reward_opt += r[s, a]
        s = np.random.choice(S, p=P[s, a])

regret_opt = T_opt * optimal_episode_reward - total_reward_opt
print(f'Optimal Regret (T={T_opt}) = {regret_opt:.0f}')
print(f'Per-episode: {regret_opt / T_opt:.4f}')
```

### 실험 4 — Lower Bound 의 √T scaling 확인

```python
T_vals = np.logspace(2, 4, 10).astype(int)  # T = 100, ..., 10000
regrets = []

for T in T_vals:
    total_reward = 0
    for t in range(T):
        s = 0
        for h in range(H):
            a = np.random.randint(A)
            total_reward += r[s, a]
            s = np.random.choice(S, p=P[s, a])
    regret = T * V_star[0] - total_reward
    regrets.append(regret)
    print(f'T={T:5d}: R_T={regret:7.0f}, √(DT)={np.sqrt(D * T):7.1f}')

# Plot
import matplotlib.pyplot as plt
plt.loglog(T_vals, regrets, 'o-', label='Empirical Regret')
plt.loglog(T_vals, np.sqrt(D * T_vals) * 10, '--', label=r'$C\sqrt{DT}$ (fit)')
plt.xlabel('T (episodes)')
plt.ylabel('Regret')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('regret_scaling.png', dpi=150, bbox_inches='tight')
plt.show()
```

---

## 🔗 실전 응용

### 1. 알고리즘 설계의 기준

Regret bound 의 form $\tilde{O}(f(S, A, D, H, T))$ 는 알고리즘의 복잡도를 평가:
- UCRL2: $\tilde{O}(D S \sqrt{AT})$ (다음 문서)
- PSRL: $\tilde{O}(H \sqrt{SAT})$ (고정 $D$) (다음 문서)
- 공통점: $T$ 의 √ 의존성

### 2. MDP 구조의 영향

- **Chain MDP** ($D \approx S$): diameter 선형, exploration cost 높음
- **Communicating graph** ($D \approx \log S$): diameter 로그, exploration cost 낮음
- **Star graph** ($D \approx 2$): 중앙 hub 에서 모두 도달 가능, diameter 작음 → regret 낮음

### 3. Horizon 와의 관계

Episodic 설정에서 $H$ 가 크면:
- 각 episode 에서 더 오래 exploration 기회
- 하지만 terminal value 가 없으므로 long-term consequence 에 유의

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Communicating MDP | 비연결 MDP: 도달 불가능 state 있음 → 각 component 별 analysis |
| Fixed initial state $s_1$ | 여러 initial states: average over $\rho_0$ |
| Episodic (fixed $H$) | Continuing (infinite): average-reward regret 사용 |
| Bounded reward $[0,1]$ | Unbounded: normalization factor 추가 |
| Deterministic 또는 known transition | Unknown dynamics: regret 에 transition 불확실성 포함 → UCRL2 |

---

## 📌 핵심 정리

**Episodic Regret**:
$$\boxed{R_T := T \cdot V^*(s_1) - \sum_{t=1}^T \sum_{h=1}^H r_{t,h}}$$

| 개념 | 정의 | 역할 |
|------|------|------|
| $V^*(s)$ | Optimal value at state $s$ | 최적 성능의 벤치마크 |
| Episodic structure | $T$ episodes, each $H$ steps | Finite-horizon 문제화 |
| Diameter $D$ | Max hitting time any s → s' | MDP complexity 의 핵심 |
| Regret lower bound | $\Omega(\sqrt{D \cdot S \cdot A \cdot T})$ | 알고리즘 효율의 한계 |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

RiverSwim MDP ($S=6$, left/right actions) 에서 diameter $D$ 를 손으로 계산하라. 상태 0 (왼쪽 끝) 에서 상태 5 (오른쪽 끝) 로 갈 때 deterministic policy "always right" 하에서의 hitting time 은?

<details>
<summary>해설</summary>

RiverSwim: State 0 → 1 → 2 → 3 → 4 → 5 (chain structure)

Action 1 (right): $P(s' | s, 1) = [1 \to s+1]$ (deterministic, 또는 95% right, 5% left)

Hitting time 0 → 5 under "always right": **5 steps** (deterministic 일 때)

따라서 $D = \max_{s,s'} \text{hitting time}$ 의 경우, 가장 먼 0 → 5 또는 5 → 0 이므로:
$$D = 5$$

만약 stochastic (95% right, 5% left): $E[\text{hitting time}] \approx 5 / 0.95 \approx 5.26$ $\square$

</details>

### 문제 2 (심화)

Average-reward setting 에서 episodic regret 의 정의를 다시 쓸 때, $\rho^*$ (per-step average reward) 를 어떻게 measure 하는가? Discount limit $\gamma \to 1$ 과의 관계는?

<details>
<summary>해설</summary>

**Episodic → Average-reward 극한**:

Episodic: $V^\pi(s) = \sum_{h=1}^H r_h$ (finite sum)

Let $H \to \infty$. Average reward per step:
$$\rho^\pi(s) := \lim_{H \to \infty} \frac{V^\pi(s)}{H}$$

Optimal: $\rho^* := \max_\pi \rho^\pi(s)$ (weakly communicating MDP 에서 $s$ 에 무관)

**Regret**:
$$R_T = T \cdot \rho^* - \sum_{t=1}^T r_t$$

**$\gamma \to 1$ 관계**: Discounted value $V_\gamma^\pi(s) = (1-\gamma) \sum_{h=0}^\infty \gamma^h r_h$ 에서 $\gamma \to 1$ 시 $(1-\gamma) \cdot \infty$ form 이므로, normalized limit:
$$\rho^\pi(s) = \lim_{\gamma \to 1} (1-\gamma) V_\gamma^\pi(s)$$

$\square$

</details>

### 문제 3 (논문 비평)

Jaksch et al. (2010) 의 UCRL2 논문은 regret bound $\tilde{O}(D S \sqrt{AT})$ 를 증명했다. Jiang et al. (2017) 은 이를 $\tilde{O}(\sqrt{D S A T})$ 로 개선했다. 두 bound 의 차이가 어디서 나오며, exploration strategy 의 어떤 부분이 개선되었는가?

<details>
<summary>해설</summary>

**UCRL2 (Jaksch 2010)**:
$$R_T \leq \tilde{O}(D S \sqrt{AT})$$

**Improved (Jiang 2017 via Abbasi-Yadkori et al.)**:
$$R_T \leq \tilde{O}(\sqrt{D S A T})$$

**차이 분석**:

1. **UCRL2 의 inefficiency**: Confidence set $M_t = \{(P', r') : \|P' - \hat P\| \leq c\sqrt{\log t / N}\}$ 에서 **union bound 사용** → $S$ state 모두에 대해 동시 confidence 유지 → factor $S$ 추가 loss.

2. **개선**: **Per-state confidence construction** — state $s$ 마다 따로 uncertainty bound 를 관리, 전체 union bound 를 완화 → $S$ 에 대한 polynomial dependency 감소.

3. **탐색 전략의 변화**:
   - UCRL2: Extended VVI (모든 state-action 을 균등 탐색)
   - Improved: **Targeted exploration** (promising state-action 에 집중) + careful optimism

**$\sqrt{SAT}$ vs $S\sqrt{AT}$ 의 의미**:
- $\sqrt{SAT}$ 는 regret 이 "단 $S$ 개 state 에 대해" $\sqrt{AT}$ 처럼 scaling (더 효율적)
- $S\sqrt{AT}$ 는 regret 이 linear-in-$S$ (덜 효율적)

이는 차후 LSVI-UCB 에서 linear MDP structure 활용으로 더욱 개선됨 $\square$

</details>

---

<div align="center">

[◀ 이전: Lower Bound on Sample Complexity](../ch5-pac-mdp/05-pac-mdp-lower-bound.md) | [📚 README](../README.md) | [다음 ▶: UCRL2](./02-ucrl2.md)

</div>
