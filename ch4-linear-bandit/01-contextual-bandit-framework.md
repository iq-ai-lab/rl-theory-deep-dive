# 01. Contextual Bandit Framework

## 🎯 핵심 질문

- 매 step 에서 context 를 관측한 후 action 을 선택하는 문제를 어떻게 정식화하는가?
- 왜 reward 가 context 와 action 의 함수이고, 이것이 MAB 의 자연스러운 일반화인가?
- Contextual bandit 의 regret 을 어떻게 정의하고, 최적 action 이 state-dependent 일 때 얼마나 다르게 분석되는가?
- Yahoo! 추천, Netflix 개인화, clinical trial 같은 실전 응용에서 context 의 역할은 무엇인가?

---

## 🔍 왜 이 Contextual Bandit 이 Bandit Theory 의 넘어서기인가

**Multi-Armed Bandit (MAB)** 에서 우리는 $K$ 개 arm 중 하나를 선택하고, 고정된 arm-dependent reward 분포를 따릅니다. 예를 들어:
- 약 $A$ 와 약 $B$ 의 효과는 모든 환자에게 동일한 분포
- 광고 $1, \ldots, K$ 의 클릭률도 모든 user 에게 고정

그러나 현실은 다릅니다:
1. **User context 변한다** — 같은 광고도 사용자의 나이, 검색 기록, 지역에 따라 클릭률이 다름
2. **Treatment heterogeneity** — 같은 약도 환자의 genetics, comorbidity 에 따라 효과가 다름
3. **Personalization 필요** — 개인화된 추천은 action-per-context 구조

**Contextual bandit** 은 이를 수식화합니다:
- **매 step** $t$ 에서 context $x_t \in \mathcal{X}$ 관측
- **action** $a_t \in \mathcal{A}$ 선택
- **reward** $r_t = \mu(x_t, a_t) + \eta_t$ 관측 (stochastic noise)

이는 MAB 와 full RL (MDP) 의 중간 지점입니다. MAB 보다 정보가 풍부하고, MDP 보다 state transition 이 없어 단순합니다.

---

## 📐 수학적 선행 조건

- **MAB Deep Dive**: UCB, Thompson Sampling, regret 개념
- **기본 확률론**: 조건부 기대값, concentration inequality
- **최적화 기초**: gradient descent, online learning
- (선택) Kernel methods — non-parametric contextual bandit

---

## 📖 직관적 이해

### Context 의 역할

```
Step t:  Observe x_t (user profile, patient info, etc.)
         ↓
         Choose arm a_t ∈ A (ad, treatment, recommendation)
         ↓
         Observe reward r_t ~ D(x_t, a_t)
         ↓
         Learn that arm a 가 context x 에서 좋은가 나쁜가
```

각 $(x, a)$ 쌍은 **다른 분포**를 가집니다. 따라서:
- $(x, a)$ pair 전체는 $|\mathcal{X}| \times |\mathcal{A}|$ 개
- Context 공간이 무한하면 (e.g., 연속 피처) **function approximation** 필수

### 최적 action 의 context 의존성

MAB: $a^* = \arg\max_a \mu_a$ (고정)

Contextual: $a^*(x) = \arg\max_a \mu(x, a)$ (context 마다 다름)

따라서 regret 은:
$$R_T = \sum_{t=1}^T [\mu(x_t, a^*(x_t)) - \mu(x_t, a_t)]$$

context 변화에 따라 optimal action 도 변하므로, 통상적인 MAB regret 과 다름.

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Contextual Bandit Problem

$$\mathcal{CB} = (\mathcal{X}, \mathcal{A}, P_X, \mu, \sigma^2_{\max})$$

- $\mathcal{X}$: context space (예: $\mathbb{R}^d$, 이산, 일반 측도공간)
- $\mathcal{A}$: action space, $|\mathcal{A}| = K$ (유한, 또는 $K = |\mathcal{A}|$ 무한)
- $P_X$: context 분포 (i.i.d. 또는 stationary)
- $\mu: \mathcal{X} \times \mathcal{A} \to [0, 1]$: mean reward function
- $\sigma^2_{\max}$: 모든 $(x, a)$ 쌍에서 bounded variance

### 정의 1.2 — Learning Protocol (T step)

시간 $t = 1, \ldots, T$:
1. 알고리즘이 context $x_t$ 관측 ($P_X$ 로부터)
2. action $a_t$ 선택 (지금까지의 정보 $\mathcal{F}_{t-1}$ 기반)
3. reward $r_t = \mu(x_t, a_t) + \eta_t$ 관측, $\mathbb{E}[\eta_t \mid x_t, a_t] = 0$

### 정의 1.3 — Regret (Instance-dependent)

$$R_T := \mathbb{E}\left[\sum_{t=1}^T [\mu(x_t, a^*(x_t)) - \mu(x_t, a_t)]\right]$$

where $a^*(x) = \arg\max_a \mu(x, a)$.

**On-policy**: context 는 자신이 선택한 action 에 독립적 (bandit 의 특징).

---

## 🔬 정리와 증명

### 정리 1.1 (Contextual vs Non-contextual Regret)

Contextual bandit 에서 context $x_t$ 가 고정되면 (e.g., 모든 $x_t = x$) regret 은 MAB 로 환원됨.

**증명**: 모든 $t$ 에 대해 $x_t = x_0$ (고정)이면,
$$R_T = \sum_t [\mu(x_0, a^*(x_0)) - \mu(x_0, a_t)] = T \cdot \mu(x_0, a^*) - \sum_t \mu(x_0, a_t)$$

이는 $K$-armed bandit 의 regret 정의와 동일 $\square$.

### 정리 1.2 — 최적 Regret Rate (Fully adaptive policy)

$|\mathcal{A}| = K$ 유한, context dimension $d$ (필요 시) 일 때:

$$R_T^* = \Theta\left(\sqrt{T} \text{ or } O(d \sqrt{T})\right)$$

- **Infinite arm**: $|\mathcal{A}| = \infty$ → function approximation 필요 (다음 장)
- **Tabular** ($K$ 유한): $O(\sqrt{KT \log T})$ 가능 (context 당 MAB 처럼)

**증명 sketch**: 각 context $x$ 마다 별도의 subproblem 으로 보면, context distribution 에 가중 평균 → total regret $\leq \sum_x P_X(x) \cdot R_T^{(x)} \leq \sum_x P_X(x) \cdot \sqrt{T \log K}$ 로 경향.

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Contextual 환경 시뮬레이션 (4-arm, 2D context)

```python
import numpy as np

# 4-arm contextual bandit: context 는 [0,1]^2
K = 4
d_context = 2
T = 1000

np.random.seed(42)

# Mean reward: μ(x,a) = <φ(x), θ_a>
# φ(x) = [x_1, x_2, 1] (features)
theta_arms = np.random.randn(d_context + 1, K)  # (3, 4)

def reward_fn(x, a):
    """Mean reward for context x and arm a."""
    phi = np.hstack([x, 1.0])
    return np.dot(phi, theta_arms[:, a])

def optimal_arm(x):
    """a^*(x) = argmax_a μ(x,a)."""
    means = np.array([reward_fn(x, a) for a in range(K)])
    return np.argmax(means)

# Generate context sequence (uniformly)
contexts = np.random.uniform(0, 1, (T, d_context))
optimal_arms = np.array([optimal_arm(x) for x in contexts])

# Uniform policy 추종
chosen_arms = np.random.randint(0, K, T)
rewards = np.array([
    reward_fn(contexts[t], chosen_arms[t]) + np.random.randn() * 0.1
    for t in range(T)
])

# Regret 계산
regret = 0.0
for t in range(T):
    optimal_reward = reward_fn(contexts[t], optimal_arms[t])
    actual_reward = reward_fn(contexts[t], chosen_arms[t])
    regret += optimal_reward - actual_reward

print(f'Uniform policy regret (T={T}): {regret:.2f}')
print(f'Expected sqrt(T): {np.sqrt(T):.2f}')
```

### 실험 2 — Optimal arm selection 분포 (context 따라 변함)

```python
# 각 context 에서 optimal arm 의 분포
arm_counts = np.zeros(K)
for x in contexts:
    arm_counts[optimal_arm(x)] += 1

print('Optimal arm selection distribution:')
for a in range(K):
    print(f'  Arm {a}: {arm_counts[a]/T:.3f}')

# 만약 uniform context 라면 모든 arm 이 거의 동일하게 선택됨
# → context 가 비균형이면 어떤 arm 은 자주, 어떤 arm 은 드물게
```

### 실험 3 — Context-dependent regret decomposition

```python
# Context x 별로 regret 을 decompose
# R_T = Σ_x P_X(x) · regret(x)

# Discretize context space
n_bins = 5
bins = np.linspace(0, 1, n_bins + 1)
x1_indices = np.digitize(contexts[:, 0], bins) - 1
x2_indices = np.digitize(contexts[:, 1], bins) - 1

regret_by_context = {}
for i1 in range(n_bins):
    for i2 in range(n_bins):
        mask = (x1_indices == i1) & (x2_indices == i2)
        if not mask.any():
            continue
        optimal_reward = np.array([
            reward_fn(contexts[t], optimal_arms[t]) 
            for t in range(T) if mask[t]
        ]).sum()
        actual_reward = np.array([
            reward_fn(contexts[t], chosen_arms[t]) 
            for t in range(T) if mask[t]
        ]).sum()
        regret_by_context[(i1, i2)] = optimal_reward - actual_reward

print('Regret by context bin:')
for (i1, i2), r in list(regret_by_context.items())[:5]:
    print(f'  Context bin ({i1},{i2}): {r:.2f}')
```

### 실험 4 — UCB-style exploration (preview of next doc)

```python
# 간단한 UCB in context-dependent 환경
# 각 (discretized x, a) pair 의 empirical mean 과 UCB 를 추적

visited_count = np.zeros((n_bins, n_bins, K))
estimated_mean = np.zeros((n_bins, n_bins, K))

for t in range(T):
    x1_bin = min(x1_indices[t], n_bins - 1)
    x2_bin = min(x2_indices[t], n_bins - 1)
    
    # UCB 계산
    ucb = estimated_mean[x1_bin, x2_bin, :] + np.sqrt(
        2 * np.log(t + 1) / (visited_count[x1_bin, x2_bin, :] + 1)
    )
    
    # 고정: arm 선택 (여기서는 uniform for now)
    a = np.random.randint(0, K)
    
    # 업데이트
    visited_count[x1_bin, x2_bin, a] += 1
    r = reward_fn(contexts[t], a) + np.random.randn() * 0.1
    estimated_mean[x1_bin, x2_bin, a] = (
        (visited_count[x1_bin, x2_bin, a] - 1) * estimated_mean[x1_bin, x2_bin, a] + r
    ) / visited_count[x1_bin, x2_bin, a]

print('UCB exploration: visited count snapshot')
print(visited_count[:3, :3, 0])
```

---

## 🔗 실전 응용

### 1. **Yahoo! 뉴스 추천** (Li et al. 2010 — 원래 LinUCB 논문)

Context: user 의 article click history, 지역, 시간대
Action: K 개 후보 기사
Reward: user 가 클릭했는가 (1/0)

각 user context 마다 다른 기사가 최적. Contextual bandit 이 Yahoo! 의 개인화 엔진 기반.

### 2. **Netflix / Spotify 추천** (offline context)

Context: user profile (나이, 선호장르, 시청기록)
Action: recommendation slate
Reward: engagement (시청 시간, skip rate)

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Context 는 독립적 | Temporal dependence (non-stationary) → non-stationary contextual bandit, online learning |
| Action independent of context | 실제로는 action set 자체도 context 에 따라 바뀜 (e.g., OOS) |
| Bounded reward, finite context | Unbounded, infinite action → function approx., linear model (다음 장) |
| Stochastic reward | Adversarial feedback (robust contextual bandit, minimax regret) |

---

## 📌 핵심 정리

**Contextual Bandit** 은 매 step 에서:
1. **Context** $x_t$ 관측
2. **Action** $a_t$ 선택
3. **Reward** $r_t \sim D(x_t, a_t)$ 관측

$$\text{Regret} = \sum_t [\mu(x_t, a^*(x_t)) - \mu(x_t, a_t)]$$

Context 가 추가되면 problem 이 **personalized** 됩니다. 하지만 action space 가 무한하면 (다음 장) **linear model** 이 필요합니다.

---


$$\boxed{\,R_T = \sum_{t=1}^T\!\left[\mu(x_t, a^*(x_t)) - \mu(x_t, a_t)\right]\,}$$

Context 가 매 step 변할 때 **per-context optimal arm** 과의 차이 누적이 contextual regret 의 정의.

## 🤔 생각해볼 문제

### 문제 1 (기초)

Context 가 고정된 경우 ($x_t = x$ 모든 $t$) contextual bandit 이 MAB 로 환원되는가? Regret rate 는 동일한가?

<details>
<summary>해설</summary>

**YES.** 모든 $t$ 에 $x_t = x$ 이면:

$$R_T = \sum_t [\mu(x, a^*(x)) - \mu(x, a_t)] = T \cdot \mu^*(x) - \sum_t \mu(x, a_t)$$

이는 단일 context 에 대한 MAB regret. Regret rate 는 $\Theta(\sqrt{KT \log T})$ (UCB 적용 시).

**의미**: contextual 구조가 없으면 context-dependent 최적화도 불필요.

</details>

### 문제 2 (심화)

만약 context distribution 이 action $a_t$ 에 의존하면 (e.g., user 가 클릭 후 이동하는 context) bandit feedback 가정이 위반되는가?

<details>
<summary>해설</summary>

**위반된다.** Contextual bandit 의 정의:

- **Bandit assumption**: $(r_t \mid x_t, a_t)$ 만 제공, 다른 arm 의 reward $r_t(a' \neq a_t)$ 는 미관측
- **On-policy**: context $x_t$ 는 자신이 선택한 action $a_t$ 와 독립

만약 $P_X(x_{t+1} \mid a_t)$ 이 non-trivial 이면, state transition 이 발생 → **RL / MDP** 영역.

이를 **contextual MDP** 또는 **partially observable MDP** 라 부름. (Ch5 이상)

</details>

### 문제 3 (논문 비평)

Li et al. (2010) LinUCB 는 $\mu(x,a) = \langle\phi(x), \theta_a\rangle$ 로 가정하는데, 이 선형성이 부족하면? 비선형 context 의존성이 있으면?

<details>
<summary>해설</summary>

**선형성 한계**: 
- Kernelized bandit (Valko et al. 2013) — RBF, polynomial kernel 로 확장
- Neural contextual bandit (Zhou et al. 2019) — deep NN feature learner
- 그래도 regret bound 를 지속적으로 달성하려면 function approximation 이론 (Besbes & Google Brain 2015~) 필수

**현재 상태**: linear CB 는 well-understood, non-linear CB 는 empirical 중심.

</details>

---

<div align="center">

[◀ 이전: Information Directed Sampling](../ch3-thompson/05-information-directed-sampling.md) | [📚 README](../README.md) | [다음 ▶: Linear Bandit 모델](./02-linear-bandit-model.md)

</div>
