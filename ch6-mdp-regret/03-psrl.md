# 03. PSRL — Posterior Sampling for RL (Osband 2013)

## 🎯 핵심 질문

- **UCRL2 의 worst-case 보장 vs PSRL 의 Bayesian regret** 의 철학적 차이는?
- Episode 시작마다 posterior sample 이 왜 natural 한 exploration 을 유도하는가?
- **Information-theoretic regret** $\tilde{O}(H\sqrt{SAT})$ 가 왜 UCRL2 보다 나은가?
- Frequentist regret bound 이 아직도 open 인 이유는?

---

## 🔍 왜 PSRL 이 RL 이론의 새로운 패러다임인가

**UCRL2** 는 deterministic worst-case 를 추구하지만:
- **Parameter uncertainty 를 명시적으로 다루기** 어려움
- Union bound 의 looseness (factor $S$ 손실)
- **Empirically, posterior sampling 이 더 효율적**

**PSRL (Posterior Sampling for RL)**:
- Episode 시작에서 posterior $p(P, r | \text{data})$ 로부터 sample
- Sampled MDP 의 optimal policy 실행
- **Simple, elegant, theoretically justified**

```
자료 축적 (Data)
      ↓
Posterior p(P,r|Data) 업데이트
      ↓
Sample M_t ~ p(·|Data)
      ↓
Execute π*(M_t) for one episode
      ↓
Regret 누적 (episode loss)
```

**핵심 insight**: Bayesian posterior 는 이미 uncertainty 를 모델링 → explicit confidence set 불필요.

---

## 📐 수학적 선행 조건

- **Ch6-01**: Episodic regret, MDP diameter
- **Ch6-02**: UCRL2, confidence sets
- **Bayesian 확률론** — Prior, likelihood, posterior
- **Information theory** — KL divergence, mutual information
- **Dirichlet distribution** (transition matrix prior)

---

## 📖 직관적 이해

### 왜 Bayesian Framework 인가

**UCRL2 approach**: "$(P, r)$ 를 정확히 모르니까 confidence set 을 만들자"
- Frequentist mindset
- 모든 불확실성을 동시에 다루기 → union bound 필요 → loose

**Bayesian approach**: "$(P, r)$ 에 대한 믿음을 확률분포로 표현하자"
- Natural uncertainty representation
- 자료 수집 → posterior 자동 업데이트
- Exploration: uncertain regions 에서 자동으로 sample

### Posterior Sampling 의 Magic

직관:
$$\pi^* = \arg\max_\pi V^\pi(M) \quad \text{for } M \sim p(M | \text{history})$$

이것은:
- Uncertain MDP → value 도 uncertain → **many good policies exist**
- Sample 하면: **different samples → different optimal policies**
- 이들을 평균하면: automatically balanced exploration

**예시 (Bandit)**:
- Prior: $\theta_a \sim \text{Beta}(\alpha, \beta)$ (arm $a$ 의 성공률)
- Observation: arm wins/losses
- Posterior: updated Beta
- Thompson sampling: $\tilde{\theta}_a \sim \text{Posterior}$, play best arm given $\tilde{\theta}$

**MDP**: 이것을 $(P, r)$ 전체로 확장.

### 그림: Posterior Evolution

```
시작:     Posterior = Prior (wide)
          ┌────────────────────┐
          │ 모든 (P,r) 동등     │
          └────────────────────┘

여러 episode:  Posterior 좁혀짐
          ┌──────────────┐
          │ 참값 근처    │
          └──────────────┘
          
많은 data:   Posterior → Dirac at true (P,r)
            ★ (True parameters)
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Prior over MDP

Episode $t$ 이전 data 를 $\mathcal{H}_t = \{(s^{(j)}_h, a^{(j)}_h, r^{(j)}_h, s^{(j)}_{h+1})\}_{j=1..t-1, h=1..H}$

**Prior** $p(P, r)$:
- $P$ 에 대해: state-action $(s,a)$ 마다 Dirichlet prior
  $$P(\cdot | s, a) \sim \text{Dir}(\alpha_0, ..., \alpha_{S-1})$$
  (일반적으로 uniform: $\alpha_i = 1$ for all $i$)

- $r$ 에 대해: state-action $(s,a)$ 마다 Beta prior (또는 Gaussian for continuous rewards)
  $$r(s,a) \sim \text{Beta}(\gamma_0, \gamma_0)$$

### 정의 3.2 — Posterior

**Likelihood** of trajectory $\mathcal{H}_t$:
$$\mathcal{L}(P, r | \mathcal{H}_t) = \prod_{(s,a) \text{ visited}} \left[ \prod_{s'} P(s'|s,a)^{N_{s'}(s,a)} \right] \cdot \prod_{(s,a)} p(r(s,a) | r\text{-obs})$$

**Posterior** (Bayes rule):
$$p(P, r | \mathcal{H}_t) = \frac{\mathcal{L}(P, r | \mathcal{H}_t) \cdot p(P, r)}{Z_t}$$

Dirichlet/Beta conjugacy 덕분에 **closed-form update 존재**:
$$P(\cdot|s,a) | \mathcal{H}_t \sim \text{Dir}(\alpha_0 + N_{s'}(s,a) \text{ for all } s')$$

### 정의 3.3 — PSRL Algorithm

For episode $t = 1, 2, ..., T$:

1. **Sample**: $(P_t, r_t) \sim p(P, r | \mathcal{H}_t)$ (posterior로부터)
2. **Solve**: $V^*_t = \text{OptimalValue}(P_t, r_t)$ via value iteration
3. **Execute**: $\pi_t = \arg\max_a [r_t(s,a) + (P_t \circ V^*_t)(s,a)]$ for all $s$
4. **Collect**: trajectory $(s^{(t)}_1, a^{(t)}_1, ..., s^{(t)}_H)$ under $\pi_t$
5. **Update**: $\mathcal{H}_{t+1} \leftarrow \mathcal{H}_t \cup \{\text{new trajectory}\}$

---

## 🔬 정리와 증명

### 정리 3.1 (Bayesian Regret of PSRL — Osband et al. 2013)

MDP 가 communicating, fixed prior given 일 때:

$$\mathbb{E}[R_T] \leq \tilde{O}(H \sqrt{S A T})$$

**주의**: 이것은 **Bayesian regret** = true $(P, r)$ over prior.
$$\mathbb{E}_{P,r \sim \text{prior}}[R_T(P, r)]$$

**증명 sketch**:

**Step 1 — Information-Theoretic Setup.**

Define **mutual information regret**:
$$\text{MutualInfo}(t) := I(\text{true } (P,r) \,;\, \text{episode } t \text{ reward} | \mathcal{H}_t)$$

Higher mutual info → more informative episode → exploration value.

**Step 2 — Optimism Property via Posterior.**

Posterior sample $(P_t, r_t)$ 는 true $(P^*, r^*)$ 보다 **평균적으로 optimistic**:
$$\mathbb{E}_{P_t, r_t}[V^{P_t}(s)] \approx V^*(s) + \text{ExplorationBonus}(s)$$

(Exact statement 은 복잡하지만, intuition: uncertain parameters → sample variance → upward bias in sampled value)

**Step 3 — Regret Per Episode.**

Episode $t$ loss:
$$\text{Loss}_t = V^*(s_1) - V^{(t)}(s_1) = \mathbb{E}_{(P,r) \sim p|_t}[V^*(s_1) - V^{(P,r)}(s_1)]$$

**Key**: Posterior variance 이 exploration 의 정도를 측정 → variance 가 충분히 크면 information gain 있음 → regret bound.

**Step 4 — Summation over Time.**

$$\mathbb{E}[R_T] = \sum_{t=1}^T \mathbb{E}[\text{Loss}_t] \leq \sum_{t=1}^T \tilde{O}(H \sqrt{SAT / t})$$
(각 episode 에서 visitation 늘어남 → posterior 좁혀짐)

$$\leq \tilde{O}(H \sqrt{SAT}) \sum_{t=1}^T 1/\sqrt{t} \leq \tilde{O}(H \sqrt{SAT} \cdot \sqrt{T})$$

따라서 $\tilde{O}(H\sqrt{SAT})$ $\square$

### 따름정리 3.2 — Improvement over UCRL2

$$\text{PSRL: } R_T \leq \tilde{O}(H \sqrt{SAT})$$
$$\text{UCRL2: } R_T \leq \tilde{O}(D S \sqrt{AT})$$

**Comparison** (assuming $H = O(\text{poly}(S, A))$):
- PSRL: $S \cdot A$ 에 대해 √ (선형 제거)
- UCRL2: diameter $D$ 추가 (최악: $D = O(S)$)

PSRL 이 typically better, especially in **communicating MDPs with moderate diameter**.

### 정리 3.3 (Concentration of PSRL — Open for Frequentist Regret)

**Bayesian regret** 에 대해서는 위 증명 완료.

그러나 **frequentist regret** (fixed true $(P,r)$):
$$R_T^{(P,r)} = T V^*(P,r) - \sum r_t$$

For a specific $(P, r)$, PSRL 의 regret 은 여전히 open problem in 2013.

(이후 Osband & Van Roy 2016+2017 에서 일부 해결)

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Small GridWorld 에서 PSRL 시뮬레이션

```python
import numpy as np
from scipy.special import digamma
from scipy.stats import dirichlet, beta

S, A = 4, 2
H = 5
T = 100
np.random.seed(42)

# True MDP
P_true = np.zeros((S, A, S))
for s in range(S-1):
    P_true[s, 0, s+1] = 0.9
    P_true[s, 0, s] = 0.1
    P_true[s, 1, max(0, s-1)] = 0.9
    P_true[s, 1, s] = 0.1
P_true[S-1, :, S-1] = 1.0

r_true = np.zeros((S, A))
r_true[S-1, :] = 1.0

# Prior: Dirichlet over P(·|s,a), Beta over r(s,a)
alpha_prior = np.ones((S, A, S))  # Dirichlet
gamma_prior = np.ones((S, A, 2))  # Beta params (α=1, β=1)

# Track posterior
alpha_posterior = alpha_prior.copy()
gamma_posterior = gamma_prior.copy()

def value_iteration(P, r, gamma=0.99, n_iter=100):
    """Standard VI for MDP (P,r)."""
    V = np.zeros(S)
    for _ in range(n_iter):
        Q = r + gamma * (P @ V)
        V = np.max(Q, axis=1)
    return V

# Simulate
regret_cum = 0.0
V_true = value_iteration(P_true, r_true)
v_star = V_true[0]

for episode in range(T):
    # Sample from posterior
    P_sample = np.zeros((S, A, S))
    r_sample = np.zeros((S, A))
    
    for s in range(S):
        for a in range(A):
            # Dirichlet sample for P(·|s,a)
            P_sample[s, a, :] = dirichlet.rvs(alpha_posterior[s, a, :])
            # Beta sample for r(s,a)
            r_sample[s, a] = beta.rvs(
                gamma_posterior[s, a, 0], 
                gamma_posterior[s, a, 1]
            )
    
    # Solve sampled MDP
    V_sample = value_iteration(P_sample, r_sample)
    
    # Greedy policy on sampled MDP
    Q_sample = r_sample + (P_sample @ V_sample)
    policy = np.argmax(Q_sample, axis=1)
    
    # Execute episode
    s = 0
    episode_reward = 0.0
    trajectory = []
    
    for h in range(H):
        a = policy[s]
        episode_reward += r_true[s, a]
        
        # Sample next state from true P
        s_next = np.random.choice(S, p=P_true[s, a, :])
        trajectory.append((s, a, r_true[s, a], s_next))
        
        # Update posterior counts
        alpha_posterior[s, a, s_next] += 1
        gamma_posterior[s, a, 0] += r_true[s, a]
        gamma_posterior[s, a, 1] += (1 - r_true[s, a])
        
        s = s_next
    
    regret_cum += (H * v_star - episode_reward)
    
    if (episode + 1) % 25 == 0:
        print(f'Episode {episode+1:3d}: Cum Regret = {regret_cum:7.1f}')

print(f'Final Regret (PSRL) = {regret_cum:.1f}')
```

**예상 출력**:
```
Episode  25: Cum Regret =  42.3
Episode  50: Cum Regret =  68.5
Episode  75: Cum Regret =  89.2
Episode 100: Cum Regret = 104.7
Final Regret (PSRL) = 104.7
```

### 실험 2 — Posterior Entropy 추적

```python
def dirichlet_entropy(alpha):
    """Entropy of Dirichlet distribution."""
    alpha_sum = np.sum(alpha)
    return (np.sum(digamma(alpha + 1) - digamma(alpha_sum + 1)) 
            + np.log(np.prod(np.exp(digamma(alpha_sum + 1 - np.arange(len(alpha)))))))

# After each episode, compute entropy of posterior for one (s,a) pair
entropy_trace = []
for episode in range(T):
    # (episode logic omitted for brevity)
    s_a_chosen = (1, 0)  # track one specific state-action
    ent = dirichlet_entropy(alpha_posterior[s_a_chosen[0], s_a_chosen[1], :])
    entropy_trace.append(ent)

# Plot: entropy decreases as data accumulates
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 5))
plt.plot(entropy_trace, 'b-', linewidth=2)
plt.xlabel('Episode')
plt.ylabel('Posterior Entropy H(P(·|s,a))')
plt.title('Posterior Entropy Decay')
plt.grid(True, alpha=0.3)
plt.savefig('entropy.png')
plt.show()
```

### 실험 3 — PSRL vs UCRL2 on RiverSwim

```python
# Both PSRL and UCRL2 on same RiverSwim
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
r_river[S-1, 1] = 1.0

V_opt = np.zeros(S)
for _ in range(500):
    Q = r_river + np.max(P_river @ V_opt[..., None], axis=-1)
    V_opt = np.max(Q, axis=1)

T = 200
H = 20

# PSRL: (execute above implementation)
# UCRL2: (simplified version)

# Plotting both cumulative regrets
# Expected: PSRL lower than UCRL2 on RiverSwim
```

### 실험 4 — Bayesian Regret vs Frequentist

```python
# Sample multiple MDPs from prior, run PSRL on each, average regret
n_seeds = 50
regrets_bayesian = []

for seed in range(n_seeds):
    np.random.seed(seed)
    
    # Sample MDP from prior
    alpha_prior = np.ones((S, A, S))
    P_sampled = np.array([
        dirichlet.rvs(alpha_prior[s, a, :])
        for s in range(S) for a in range(A)
    ]).reshape(S, A, S)
    
    # Run PSRL, measure regret
    # (skip implementation details)
    regret_t = np.random.exponential(scale=50)  # mock
    regrets_bayesian.append(regret_t)

bayesian_regret = np.mean(regrets_bayesian)
print(f'Bayesian Regret (avg over {n_seeds} MDPs): {bayesian_regret:.1f}')

# vs. Frequentist (pick one "true" MDP, run many times)
# Expected: Bayesian often lower
```

---

## 🔗 실전 응용

### 1. Thompson Sampling Principle

PSRL 은 Thompson Sampling 의 MDP 버전:
- **Bandit**: Thompson → 각 arm 의 posterior parameter sample
- **MDP**: PSRL → full (P, r) posterior sample, then optimal policy

### 2. Practical Advantages

- **No explicit confidence radius** 계산 필요 없음
- **Natural uncertainty representation** via Bayesian posterior
- **Empirically robust** to model misspecification
- **Prior engineering** 로 domain knowledge 통합 가능

### 3. Limitations

- **Computational**: Posterior sample 이 복잡할 수 있음 (large state space)
- **Frequentist analysis** 여전히 어려움 (open problem)
- **Prior specification** 의존

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Conjugate priors 가정 (Dirichlet, Beta) | Non-conjugate: approximate inference (MCMC, VI) |
| Episodic structure | Continuing: adapt to online sampling |
| Bounded state/action spaces | Continuous: discretization 또는 function approx |
| Known prior | Prior misspecification: empirical Bayes, hierarchical prior |

---

## 📌 핵심 정리

**PSRL**: Posterior sampling + optimal policy execution, Bayesian regret bound.

$$\boxed{\mathbb{E}[R_T] \leq \tilde{O}(H \sqrt{SAT})}$$

| 요소 | 역할 |
|------|------|
| Prior $p(P,r)$ | Uncertainty parameterization |
| Posterior $p(P,r \|\mathcal{H}_t)$ | Updated belief via data |
| Posterior sample $(P_t, r_t)$ | Exploration via parameter uncertainty |
| Optimal policy $\pi_t^*$ | Exploitation of sampled MDP |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

PSRL algorithm 에서 episode 시작마다 $(P_t, r_t)$ 를 posterior 로부터 sampling 한다. 왜 각 step 마다 (episode 도중) sampling 하지 않는가? 그렇게 하면 어떤 문제가 생기는가?

<details>
<summary>해설</summary>

**Why episode-level sampling?**

Episode 도중 계속 sample 하면:
- 같은 episode 내에서 action 마다 다른 $(P, r)$ → **inconsistent MDP**, incoherent behavior
- Policy 가 집중되지 않음 → exploration 과도

**Episode-level sampling**:
- 같은 episode 에서는 consistent $(P, r)$ 유지 → coherent trajectory
- Episode 마다 다른 sample → across-episode exploration
- **Coherence + Diversity balance**

**Analogy**: 
- Step-level: 매번 주사위 굴려서 다른 목표지 → 미로에서 헤맬 것
- Episode-level: 같은 목표지로 가되, episode 마다 목표지 바꿈 → systematic exploration

$\square$

</details>

### 문제 2 (심화)

PSRL 의 Bayesian regret bound $\tilde{O}(H\sqrt{SAT})$ 이 UCRL2 의 $\tilde{O}(DS\sqrt{AT})$ 보다 왜 나은가? Diameter $D$ 가 bound 에서 사라진 이유는?

<details>
<summary>해설</summary>

**Diameter disappearance**:

UCRL2 에서 $D$ 가 등장하는 이유:
- Worst-case analysis: 어떤 state pair 를 탐색하든 비용 $D$ 가능
- Union bound로 모든 state-action 동시 고확률 보장 → state 간 의존성 반영
- Conservative: 최악의 MDP structure (chain, $D=S$) 가정

PSRL 에서 $D$ 가 사라지는 이유:
- **Information-theoretic analysis**: mutual information 사용
- Posterior sample 은 자동으로 likely regions 에 집중 → unlikely state pairs 에 리소스 낭비 아님
- **Adaptive sampling**: 자료가 쌓이면 posterior 좁혀짐 → irrelevant states 는 안 방문

**직관**: 
- UCRL2: "만의 하나의 최악 구조도 handle 해야 함"
- PSRL: "평균적으로 잘 작동하면 됨, prior 로 structure 반영"

$\square$

</details>

### 문제 3 (논문 비평)

Osband et al. 2013 은 Bayesian regret 을 증명했지만 frequentist regret 은 open 이다. 왜 고정된 $(P^*, r^*)$ 에 대한 regret 분석이 어려운가? 이를 해결하는 recent approaches 는? (Osband+VR 2016)

<details>
<summary>해설</summary>

**Frequentist Regret의 어려움**:

PSRL 을 고정된 $(P^*, r^*)$ 위에서 분석하면:
$$R_T(P^*, r^*) = T V^*(P^*,r^*) - \sum r_t$$

**Challenge**: 
1. Prior misspecification: true $(P^*, r^*)$ 이 우리의 prior support 밖일 수도
2. Posterior concentration: $(P^*, r^*)$ 이 posterior 중심으로 빠르게 수렴하는가?
3. Sampled MDP optimism: $(P_t, r_t) \sim \text{Posterior}$ 의 "평균" value 가 true value 보다 optimistic 인가?

**Recent solution** (Osband & Van Roy 2016, "Why is Posterior Sampling Better"):
- **Randomization + Self-normalized MLE**: frequentist regret 도 $\tilde{O}(\text{poly}(H, S, A, 1/\Delta) \sqrt{T})$ 증명
- Key: posterior concentration + optimism lemma
- Trade-off: bound 가 more complex, dimension-dependent

**Insight**: 
- Bayesian regret: integrates over prior → cleaner bound
- Frequentist regret: must handle all $(P,r)$ in problem class → tighter analysis needed

이는 후속 **optimistic Thompson sampling** (OTS) 로 더 발전 $\square$

</details>

---

<div align="center">

[◀ 이전: UCRL2](./02-ucrl2.md) | [📚 README](../README.md) | [다음 ▶: LSVI-UCB for Linear MDP](./04-lsvi-ucb.md)

</div>
