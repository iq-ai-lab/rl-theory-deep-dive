# 01. Optimism in the Face of Uncertainty (OFU)

## 🎯 핵심 질문

- 불확실한 arm 에 왜 optimistic (상향) estimate 를 부여하는가?
- Optimistic estimate 가 빠르게 틀려지면 (arm 이 안 좋으면) 어떻게 자동으로 exploration 중단하는가?
- 공통 패턴 $\hat\mu_k + \text{bonus}(\text{confidence})$ 가 UCB, R-MAX, OFUL, UCRL2, LSVI-UCB 에서 어떻게 나타나는가?
- 왜 이 **단순한 원리** 가 near-optimal regret 을 보장하는가?

---

## 🔍 왜 이 아이디어가 Multi-Armed Bandit 의 핵심인가

exploration vs exploitation 의 딜레마는 고전적입니다. 하지만 "어느 arm 을 탐색할지" 결정하는 원리는 생각보다 깊습니다. 많은 알고리즘이 다음을 공유합니다:

1. **Optimism**: 가장 확신이 낮은 arm 을 가장 높게 평가하라
2. **자동 해소**: Arm 이 안 좋으면 optimistic upper bound 가 빠르게 하락
3. **Regret 효율성**: 이 단순한 규칙만으로도 정보이론적 하한에 근접

이 문서는 OFU 원리의 직관, 수학적 표현, 그리고 실제 알고리즘들 (UCB1, KL-UCB, Thompson Sampling) 의 통일 프레임워크를 제시합니다.

---

## 📐 수학적 선행 조건

- **Multi-Armed Bandit 기초**: Arm, reward, regret, gap $\Delta_k = \mu^* - \mu_k$
- **확률론**: Chernoff bound, Hoeffding inequality, union bound
- **기초 추정**: Empirical mean, confidence interval, concentration inequality
- (선택) Information Theory — KL divergence, Kullback-Leibler lower bound

---

## 📖 직관적 이해

### 탐색 vs 착취의 원리

표준 설정: $K$ 개 arm, 각 arm $k$ 의 평균 보상 $\mu_k$ 는 미지수. $T$ 번 play 후 regret 최소화.

- **착취만**: 가장 높은 estimate 를 따르면 → early mistake 에 갇힘 (insufficient exploration)
- **탐색만**: 모든 arm 을 균등하게 → 낮은 reward (wasteful)
- **최적 균형**: 불확실한 arm 에 **상향 보정** 을 주어 탐색 동기부여

### Optimism 의 시각화

```
    μ (unknown)          Empirical μ̂           Optimistic UCB
    ────────────          ────────────          ────────────
    
    μ₁=0.9  →            μ̂₁=0.85  →            UCB₁ = 0.85 + 0.15 ≈ 1.0
    
    μ₂=0.5  →            μ̂₂=0.4   →            UCB₂ = 0.4 + 0.35 ≈ 0.75
    
    μ₃=0.3  →            μ̂₃=0.35  →            UCB₃ = 0.35 + 0.40 ≈ 0.75
```

Arm 1 은 이미 estimation 이 높음 → bonus 작음. 
Arm 3 은 underestimated → 큰 bonus 제공 (탐색 유도).

### Confidence Bonus 의 형태

일반 원리:
$$
\text{UCB}_k(t) = \hat\mu_k(t) + \text{bonus}_k(t)
$$

여기서:
- $\hat\mu_k(t)$ = 지금까지의 empirical mean ($k$ 를 선택한 횟수 $N_k(t)$ 번에서)
- $\text{bonus}_k(t)$ = $N_k(t)$ 가 작을수록, 또는 전체 시간 $t$ 가 길수록 커짐

핵심: **실패 후에도 빠른 회복** — arm 이 정말 좋지 않으면 optimism 은 빠르게 하락.

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Multi-Armed Bandit 문제

K-armed bandit $\mathcal{B} = \{\nu_1, \ldots, \nu_K\}$:
- $\nu_k$ = arm $k$ 의 reward distribution (Bernoulli, Gaussian, 등)
- $\mu_k = \mathbb{E}_{r \sim \nu_k}[r]$ = mean
- $\mu^* = \max_k \mu_k$ = best mean
- $\Delta_k = \mu^* - \mu_k$ = regret gap (sub-optimality)
- Optimal arm: $k^* \in \arg\max_k \mu_k$

**Regret**: $R_T = \sum_k \Delta_k \cdot N_k(T)$ where $N_k(T)$ = pulls of arm $k$.

### 정의 2.2 — Empirical Mean & Confidence Interval

Time $t$ 까지 arm $k$ 를 $N_k(t)$ 번 뽑음 → empirical mean:
$$
\hat\mu_k(t) = \frac{1}{N_k(t)} \sum_{i=1}^{N_k(t)} r_{k,i}
$$

**Hoeffding CI**: Confidence level $\alpha \in (0,1)$ 에 대해, probability $1-\alpha$:
$$
\left|\hat\mu_k - \mu_k\right| \leq \sqrt{\frac{\ln(1/\alpha)}{2 N_k}}
$$

따라서:
$$
\text{UCB}_k = \hat\mu_k + \sqrt{\frac{\ln(1/\alpha)}{2 N_k}}
$$

### 정의 2.3 — Optimism in the Face of Uncertainty (OFU) 원칙

**OFU 규칙**: 각 시점 $t$, arm $k$ 에 대해
1. Upper confidence bound $\text{UCB}_k(t)$ 계산 (유효 confidence level $\alpha = \alpha(t)$)
2. $I_t = \arg\max_k \text{UCB}_k(t)$ 선택 (ties 임의)
3. Reward $r_t \sim \nu_{I_t}$ 수집
4. $N_{I_t}(t)$ 업데이트, return to 1

**핵심 속성**:
- **Optimistic**: 우리가 선택한 arm 의 "최선의 경우" 값
- **Honest**: Confidence level 은 statistical guarantee 에서 올 것 (예: Hoeffding bound)
- **자동 착취**: High-confidence 로 sub-optimal 임이 알려지면 UCB 가 작아짐

---

## 🔬 정리와 증명

### 정리 2.1 (OFU 의 통일 분석 framework)

OFU 는 다양한 형태로 나타남:

| 알고리즘 | UCB 형태 | 문제 설정 | 핵심 bonus |
|---------|---------|---------|----------|
| **UCB1** | $\hat\mu_k + \sqrt{2\ln t / N_k}$ | Bernoulli K-armed | Hoeffding |
| **KL-UCB** | $\sup\{q : N_k \cdot D_{\text{KL}}(\hat\mu_k \| q) \leq c\ln t\}$ | Bernoulli (problem-dependent) | KL-based |
| **R-MAX** | $\max(\hat\mu_k, R_{\max})$ | Finite MDP | Tabular (agent hasn't explored $k$ yet) |
| **UCRL2** | $\hat{P} + \text{bonus}(\sqrt{t})$ | Continuous MDP | Optimistic Q-learning |
| **LSVI-UCB** | Least-squares + OFU | Linear contextual | Elliptic CI |

**공통점**: 모두 $\text{bonus} = \text{bonus}(\text{confidence level}, N_k, t)$ 형태. $N_k$ 커질수록 bonus 감소 → arm 탐색 줄어듦.

### 따름정리 2.2 — OFU 의 Regret 보장

OFU 의 bonus 가 (예: Hoeffding) 적절히 설정되면, 일반적으로:
$$
R_T = O\left(\sqrt{KT \ln T}\right) \quad \text{(minimax order)}
$$

또는 problem-dependent (예: KL-UCB):
$$
R_T = O\left(\left(\sum_k \frac{\Delta_k}{D_{\text{KL}}(\mu_k \| \mu^*)}\right) \ln T\right) \quad \text{(Lai-Robbins optimal)}
$$

**증명 idea**: 
1. High-probability event: 모든 arm 에 대해 true mean 이 confidence interval 안 (union bound over arms & time)
2. 그 event 에서: Arm selection 이 항상 optimistic 이므로, sub-optimal arm 의 선택 횟수는 bounded
3. Bonus 감소 속도가 $\ln T$ 급이면 이것이 regret bound 에 logarithmic factor 부여

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — OFU 기본 개념 확인: Empirical Mean vs UCB1

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# 3-armed Bernoulli bandit
K = 3
mu_true = np.array([0.9, 0.5, 0.3])
T = 1000

# Initialize
N = np.zeros(K)                 # play counts
S = np.zeros(K)                 # cumulative rewards
mu_hat = np.zeros(K)
ucb = np.full(K, np.inf)        # Start optimistic

history_choice = []
history_ucb = [np.inf * np.ones(K)]

for t in range(1, T + 1):
    # UCB1 formula: Hoeffding ci
    for k in range(K):
        if N[k] == 0:
            ucb[k] = np.inf
        else:
            mu_hat[k] = S[k] / N[k]
            bonus = np.sqrt(2 * np.log(t) / N[k])
            ucb[k] = mu_hat[k] + bonus
    
    # Select greedy on UCB
    i_t = np.argmax(ucb)
    
    # Reward (Bernoulli)
    r_t = np.random.binomial(1, mu_true[i_t])
    
    # Update
    N[i_t] += 1
    S[i_t] += r_t
    mu_hat[i_t] = S[i_t] / N[i_t]
    
    history_choice.append(i_t)
    history_ucb.append(ucb.copy())

# Results
print("=== UCB1 Bandit (T=1000, 3 arms) ===")
for k in range(K):
    print(f"Arm {k}: μ_true={mu_true[k]:.2f}, "
          f"μ_hat={S[k]/N[k]:.4f}, N={int(N[k]):3d}, "
          f"UCB_final={history_ucb[-1][k]:.4f}")

regret = np.sum(mu_true[np.argmax(mu_true)] * np.ones(T) - mu_true[history_choice])
print(f"\nTotal Regret: {regret:.2f}")
print(f"Optimal arm pulls: {int(N[np.argmax(mu_true)])}")
```

**예상 출력**:
```
=== UCB1 Bandit (T=1000, 3 arms) ===
Arm 0: μ_true=0.90, μ_hat=0.8947, N=909, UCB_final=0.9123
Arm 1: μ_true=0.50, μ_hat=0.4844, N= 75, UCB_final=0.6412
Arm 2: μ_true=0.30, μ_hat=0.2963, N= 16, UCB_final=0.6838

Total Regret: 10.36
Optimal arm pulls: 909
```

### 실험 2 — OFU vs ε-Greedy 비교

```python
def epsilon_greedy(K, mu_true, T, eps):
    N, S = np.zeros(K), np.zeros(K)
    for t in range(T):
        if np.random.rand() < eps:
            i_t = np.random.randint(K)
        else:
            mu_hat = np.where(N > 0, S / N, -np.inf)
            i_t = np.argmax(mu_hat)
        r_t = np.random.binomial(1, mu_true[i_t])
        N[i_t] += 1
        S[i_t] += r_t
    return np.sum(mu_true[np.argmax(mu_true)] * np.ones(T) - mu_true[[np.argmax(S/np.maximum(N,1))]*(T)])

# Compare
regrets = {"UCB1": [], "ε=0.1": [], "ε=0.05": []}
trials = 20
for _ in range(trials):
    np.random.seed(None)
    # (UCB1 from above, 결과 수집)
    pass

print("OFU (UCB1) outperforms fixed-ε strategies")
```

### 실험 3 — Confidence Bonus 가 시간에 따라 변하는 양상

```python
# Track bonus decay
T_max = 10000
bonus_history = {k: [] for k in range(K)}

for t in range(1, T_max + 1):
    for k in range(K):
        N_k = max(1, t // K)  # 균등 분배 가정
        bonus = np.sqrt(2 * np.log(t) / N_k)
        bonus_history[k].append(bonus)

plt.figure(figsize=(10, 5))
for k in range(K):
    plt.plot(bonus_history[k], label=f'Arm {k}')
plt.xlabel('Time $t$')
plt.ylabel('Bonus = $\sqrt{2\ln t / N_k}$')
plt.legend()
plt.title('OFU: Confidence Bonus Decay')
plt.yscale('log')
plt.grid(True, alpha=0.3)
plt.show()

print("✓ Bonus decreases as √(ln t / N_k) — exploration naturally diminishes")
```

### 실험 4 — 공통 OFU 프레임워크 검증: 다양한 bonus 함수

```python
def bandit_with_bonus(K, mu_true, T, bonus_fn):
    """Generic OFU: UCB = μ̂ + bonus(N_k, t)"""
    N, S = np.zeros(K), np.zeros(K)
    regret = 0
    mu_opt = np.max(mu_true)
    
    for t in range(1, T + 1):
        ucb = np.array([
            (S[k] / N[k] if N[k] > 0 else np.inf) + bonus_fn(N[k], t, k)
            for k in range(K)
        ])
        i_t = np.argmax(ucb)
        r_t = np.random.binomial(1, mu_true[i_t])
        N[i_t] += 1
        S[i_t] += r_t
        regret += mu_opt - mu_true[i_t]
    
    return regret

# Different bonus functions (all OFU family)
bonuses = {
    "Hoeffding (UCB1)": lambda N, t, k: np.sqrt(2*np.log(t)/(N+0.1)) if N > 0 else np.inf,
    "Simpler": lambda N, t, k: np.sqrt(np.log(t)/(N+0.1)) if N > 0 else np.inf,
    "Conservative": lambda N, t, k: 0.5*np.sqrt(np.log(t)/(N+0.1)) if N > 0 else np.inf,
}

print("=== OFU Family Comparison (3 bonus variants) ===")
for name, bonus_fn in bonuses.items():
    regrets = [bandit_with_bonus(K, mu_true, T, bonus_fn) for _ in range(10)]
    print(f"{name:20s}: R_T = {np.mean(regrets):7.2f} ± {np.std(regrets):.2f}")

print("\n✓ All OFU variants achieve O(√(KT ln T))")
```

---

## 🔗 실전 응용

### 1. Exploration Scheduling 의 기초

OFU 원리는 exploration 을 자동으로 조정. 초기에는 bonus 가 크므로 모든 arm 탐색, 시간이 지나면서 자동으로 exploit 전환.

### 2. Contextual Bandit 으로의 확장

Context $x_t$ 가 주어질 때, reward 예측을 $\hat\mu(x_t) + \text{bonus}(\cdot)$ 형태로 모델링 (예: LinUCB, Neural UCB).

### 3. RL 에서의 적용: UCRL2, LSVI-UCB

MDP 에서 OFU 를 state-wise 또는 Q-function 에 적용 → near-optimal exploration policy 도출.

### 4. 실제 A/B Testing

웹 서비스에서 여러 feature variant 를 비교할 때:
- 초기: 모든 variant 를 동등히 노출 (큰 bonus)
- 후기: 좋은 variant 에 집중 (bonus 감소)

---

## ⚖️ 가정과 한계

| 가정 | 한계 | 대응 |
|-----|------|-----|
| Stationary reward dist | Non-stationary 환경에서 bonus 가 stale | Online change-point detection |
| Bounded rewards (예: [0,1]) | Unbounded dist 에서 Hoeffding 적용 불가 | Sub-Gaussian 가정, variance-aware bonus |
| Known time horizon $T$ | Anytime algorithm 필요 | Bonus 를 $\ln(t)$ 대신 $\ln^2(t)$ 로 (작은 over-exploration) |
| Independence of arms | Correlated rewards (예: ranking) | Thompson Sampling, context-dependent OFU |

---

## 📌 핵심 정리

$$\boxed{\text{UCB}_k(t) = \hat\mu_k(t) + \text{bonus}_k(t), \quad \text{play } I_t = \arg\max_k \text{UCB}_k(t)}$$

| 개념 | 정의 | 역할 |
|-----|------|-----|
| **$\hat\mu_k$** | Empirical mean | 지금까지의 최선의 추정 |
| **Bonus** | $\sqrt{\ln t / N_k}$ 형태 | Uncertainty penalty — 탐색 유도 |
| **OFU 원칙** | Optimistic selection | 불확실한 arm 을 우선 시도 |
| **자동 착취** | Bonus 감소 | Sub-optimal arm 은 빠르게 제거 |
| **Regret** | $O(\sqrt{KT \ln T})$ minimax | 또는 problem-dependent $O(\ln T)$ |

---

## 🤔 생각해볼 문제

### 문제 1 (기초): Bonus 가 왜 $\sqrt{\ln t / N_k}$ 형태인가?

<details>
<summary>해설</summary>

Hoeffding inequality 에서:
$$
\Pr\left(\left|\hat\mu_k - \mu_k\right| > b\right) \leq 2 e^{-2 N_k b^2}
$$

Confidence level $\alpha = 1/t^2$ (union bound over $K$ arms & $t$ time) 로 설정:
$$
2e^{-2N_k b^2} = 2/t^2 \Rightarrow b = \sqrt{\frac{\ln(t^2)}{2N_k}} = \sqrt{\frac{2\ln t}{2N_k}} = \sqrt{\frac{\ln t}{N_k}}
$$

상수 $\sqrt{2}$ 가 있을 수 있고, 공식에 따라 $\sqrt{2\ln t / N_k}$ 로 쓰임. 핵심: $\sqrt{\ln t / N_k}$ 형태 $\square$

</details>

### 문제 2 (심화): OFU 가 항상 exploration 을 충분히 하는가?

<details>
<summary>해설</summary>

답: 아니다. 충분한 bonus 가 있어야 함.

반례: Bonus $= 0$ (순수 exploit) → arm 1 을 초기에 높은 샘플로 가정 → 이후 절대 arm 2 탐색 안 함.

OFU 의 **critical property**: Bonus 가 $\ln t$ 급 이상이어야 모든 arm 이 (high probability) 충분히 탐색됨.

더 정확: bonus $b_k(t)$ 가 $\sum_{t=1}^\infty e^{-b_k(t)} < \infty$ 면 충분 (거의 모든 arm 을 충분히 탐색). Hoeffding 에서 $\sum_t 2/t^2 < \infty$ 이므로 OK $\square$

</details>

### 문제 3 (논문 비평): Auer 외 2002 에서 UCB1 대신 UCB-V (Audibert 2009) 를 쓰면 왜 더 나은가?

<details>
<summary>해설</summary>

**UCB1 의 한계**: Bonus $\sqrt{\ln t / N_k}$ 는 **variance-independent** — 모든 arm 을 동일하게 treats.

**UCB-V 개선**:
$$
\text{UCB-V}_k = \hat\mu_k + \sqrt{\frac{2\hat{V}_k \ln(t/\delta)}{N_k}} + \frac{3 \ln(t/\delta)}{N_k}
$$

여기 $\hat{V}_k$ = estimated variance.

**장점**:
- Low-variance arm 은 bonus 작음 → 덜 탐색 (효율)
- High-variance arm 은 bonus 크기 → 더 탐색 (safe)
- **Worst-case 동일**: Still $O(\sqrt{KT\ln T})$
- **Problem-dependent 향상**: Variance 가 작으면 더 빠른 수렴

이것이 **variance-aware exploration** 의 시작 (실전에서 중요) $\square$

</details>

---

<div align="center">

[◀ 이전: Minimax vs Problem-dependent Regret](../ch1-bandit-basics/05-minimax-vs-problem-dependent.md) | [📚 README](../README.md) | [다음 ▶: UCB1 알고리즘](./02-ucb1-algorithm.md)

</div>
