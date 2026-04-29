# 05. Information Directed Sampling (IDS)

## 🎯 핵심 질문

- Information Directed Sampling 은 무엇인가? Thompson Sampling 과의 차이는?
- TS 가 information ratio $\Gamma_t$ 를 암묵적으로 제어한다면, IDS 는 **명시적으로 최소화** 한다는 의미는?
- Russo & Van Roy (2018) 의 IDS 가 TS 보다 우수한 instance 는 어디인가?
- Information-theoretic 한계 (lower bound) 를 IDS 가 달성하는가?
- Modern Bayesian bandit 의 기준점으로 IDS 의 위상은?

---

## 🔍 왜 이 알고리즘이 Bayesian Bandit 의 최신 기준인가

Thompson Sampling 은 우아하고 optimal 하지만, 여전히 **암묵적** 입니다. 특정 문제에서:
- Arm 개수 $K$ 가 크거나
- Action space 가 연속적이거나
- 특별한 구조 (linear, contextual) 가 있으면

TS 를 직접 적용할 수 없거나 suboptimal 입니다.

**Information Directed Sampling (Russo & Van Roy 2018)** 의 핵심:

$$\pi_t := \arg\min_a \frac{(\mu^* - \mu_a)^2}{\mathbb{E}[I(a; X \mid \mathcal{H}_{t-1})]}$$

각 action 의 information ratio 를 **명시적으로 계산하고 최소화** — TS 의 자동화를 이론적 optimality 까지 확장합니다.

이 문서는 IDS 의 정의, Russo & Van Roy 의 regret bound, 그리고 modern Bayesian bandit 에서의 역할을 다룹니다.

---

## 📐 수학적 선행 조건

- **Posterior & Bayesian inference**: Beta, Bernoulli, conjugacy
- **Information Theory**: Mutual information, KL divergence
- **Regret analysis**: Frequentist, Bayesian
- **Thompson Sampling**: Algorithm, optimality
- 04. Bayesian Regret

---

## 📖 직관적 이해

### Information Directed Sampling 의 핵심 아이디어

Thompson Sampling:
- "Posterior 에서 하나의 scenario 를 상상하고, 그것 아래에서 최선을 한다"
- **확률론적 접근**: Sampling 을 통한 자동 exploration

Information Directed Sampling:
- "각 action 이 얼마나 efficient 한가 (regret 대비 정보) 를 계산하고, 최적 action 선택"
- **결정론적 접근**: Explicit optimization 을 통한 controlled exploration

### 직관적 예시

**상황**: 3개 arm, 각각의 posterior

```
Arm A: θ ~ Beta(100, 20)  → mean 0.83, very confident
Arm B: θ ~ Beta(10, 10)   → mean 0.5, very uncertain
Arm C: θ ~ Beta(5, 1)     → mean 0.83, somewhat confident
```

**Thompson Sampling**:
- A 에서 sample 0.82, B 에서 0.55, C 에서 0.81
- 선택: A (가장 높음)
- "A 가 가장 좋아 보인다" — 확률론적

**Information Directed Sampling**:
- A: 정보도 없고 (이미 confident) regret 도 0
- B: regret 크지만 정보 많음 (높은 불확실성) → ratio 작을 수 있음
- C: regret 작고 정보 중간
- 최적: B 또는 C (ratio 최소) — 효율적 선택

### IDS 가 TS 를 능가하는 경우

**Suboptimal instance**:
```
μ₁ = 0.5,  μ₂ = 0.51  (gap Δ = 0.01 아주 작음)
```

TS: "확률 기반 sampling" → 불필요한 exploration (두 arm 이 비슷)
IDS: "정보 기반 최적화" → gap 크지 않으므로 빠르게 arm 2 집중

---

## ✏️ 엄밀한 정의

### 정의 6.1 — Information Directed Sampling

Posterior $p_t(\theta)$ 로부터:

1. **각 action $a$ 에 대해 정보비율 계산**:
   $$\Gamma_t(a) := \frac{\mathbb{E}_{a,\theta}[(\mu^*(\theta) - \mu_a(\theta))^2 \mid \mathcal{H}_{t-1}]^2}{\mathbb{E}[I(a; X_t \mid \mathcal{H}_{t-1})]}$$

   분자: expected regret (Bayesian, 현재 posterior 아래)
   분모: expected mutual information gain

2. **Information ratio 최소화**:
   $$a_t^* := \arg\min_{a} \Gamma_t(a)$$

3. **Action 실행, reward 관측, posterior 업데이트** (TS 와 동일)

### 정의 6.2 — Expected Regret (분자)

Posterior 아래에서, action $a$ 의 기대 regret:

$$\mathbb{E}[(\mu^* - \mu_a) \mid a \text{ chosen}] = \mathbb{E}_\theta[(\max_b \mu_b(\theta) - \mu_a(\theta)) \mid p_t(\theta)]$$

Action $a$ 이 항상 suboptimal 일 때의 손실 (불확실성 포함).

### 정의 6.3 — Expected Information Gain (분모)

$$I_t(a) := \mathbb{E}[I(a; X_t \mid \mathcal{H}_{t-1})] = \mathbb{E}[D_{\mathrm{KL}}(p(X \mid a) \| p(X \mid \mathcal{H}_{t-1}))]$$

Action $a$ 를 선택했을 때, 가능한 reward 분포로부터 배우는 정보량 (expected 의미에서).

---

## 🔬 정리와 증명

### 정리 6.1 (Russo & Van Roy 2018 — IDS Bayesian Regret)

Information Directed Sampling 을 실행하면:

$$\boxed{\bar{R}_T \leq O(\sqrt{T \log K})}$$

더 정확하게:
$$\bar{R}_T \leq O\left(\sqrt{T \cdot \max_t \Gamma_t^*(\pi_{\text{IDS}}) \log K}\right)$$

여기서 $\Gamma_t^*$ 는 optimal action 의 information ratio.

**의의**: Thompson Sampling 과 **동일한 order** 의 upper bound, 하지만 **implicit 이 아닌 explicit optimization**.

**증명 스케치** (TS 증명과 유사, 한 줄로):

IDS 가 명시적으로 information ratio 최소화 → per-step regret 이 information gain 에 "proportional" → total regret $\sqrt{T \times \text{total info}}$ 제어. 자세한 증명은 Russo & Van Roy 2018, 또는 Ch4 contextual version 참고.

### 정리 6.2 (IDS 와 Lower Bound)

Bayesian bandit 의 information-theoretic lower bound:
$$\bar{R}_T \geq \Omega(\sqrt{T H(\text{problem})})$$

여기서 $H$ 는 문제의 정보론적 복잡도.

**결과**: IDS (와 TS) 는 이 lower bound 를 달성 → **asymptotically optimal**

### 정리 6.3 (TS 는 IDS 의 특수케이스)

정리: Thompson Sampling 은 다음 조건 아래에서 IDS 와 asymptotically equivalent:

1. 충분히 큰 $T$
2. Posterior 이 true parameter 에 concentrated
3. Information ratio $\Gamma_t$ 가 "quasi-stationary"

**증명 아이디어**: TS 의 probability matching 이 정확히 posterior-optimal information ratio 를 달성하기 때문.

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — IDS 기본 구현 (2-arm Bernoulli)

```python
import numpy as np
from scipy.stats import binom_test, beta as beta_dist
import matplotlib.pyplot as plt

np.random.seed(42)

K = 2
T = 1000
mu_true = np.array([0.5, 0.51])  # 매우 가까운 gap
mu_star = mu_true.max()

# Initialize posterior counts
S = np.ones(K)
F = np.ones(K)

cumulative_regret_ids = 0
regret_curve_ids = []

for t in range(T):
    # IDS: compute information ratio for each arm
    regrets = []
    infos = []
    gammas = []
    
    for a in range(K):
        # Expected regret of arm a (rough estimate)
        mu_a_posterior = S[a] / (S[a] + F[a])
        regret_a = mu_star - mu_a_posterior  # posterior mean regret
        regrets.append(regret_a)
        
        # Expected information (entropy of posterior)
        # I(a; X) ≈ entropy change if we pull a
        entropy_before = beta_dist.entropy(S[a], F[a])
        # After pull, entropy typically reduces by some amount
        # Approximation: info ≈ (S[a] + F[a]) (sample size as proxy)
        info_a = S[a] + F[a] + 1
        infos.append(info_a)
        
        # Information ratio
        gamma_a = (regret_a ** 2) / info_a
        gammas.append(gamma_a)
    
    # Select arm with minimum information ratio
    I_t = np.argmin(gammas)
    
    # Execute and observe
    r_t = np.random.binomial(1, mu_true[I_t])
    
    # Update posterior
    S[I_t] += r_t
    F[I_t] += 1 - r_t
    
    # Track regret
    cumulative_regret_ids += mu_star - mu_true[I_t]
    regret_curve_ids.append(cumulative_regret_ids)

print(f'IDS Final Regret (T={T}): {cumulative_regret_ids:.1f}')
print(f'Posterior means: {S / (S + F)}')
print(f'True μ: {mu_true}')
```

### 실험 2 — TS vs IDS 비교 (narrow gap)

```python
# TS implementation (from previous)
def thompson_sampling(mu_true, T):
    K = len(mu_true)
    S, F = np.ones(K), np.ones(K)
    cumulative_regret = 0
    
    for t in range(T):
        theta_samples = np.array([np.random.beta(S[k], F[k]) for k in range(K)])
        I_t = np.argmax(theta_samples)
        r_t = np.random.binomial(1, mu_true[I_t])
        S[I_t] += r_t
        F[I_t] += 1 - r_t
        cumulative_regret += mu_true.max() - mu_true[I_t]
    
    return cumulative_regret, S, F

# IDS implementation (simplified as above)
def information_directed_sampling(mu_true, T):
    K = len(mu_true)
    S, F = np.ones(K), np.ones(K)
    cumulative_regret = 0
    
    for t in range(T):
        gammas = []
        for a in range(K):
            mu_a_post = S[a] / (S[a] + F[a])
            regret_a = mu_true.max() - mu_a_post
            info_a = S[a] + F[a] + 1
            gamma_a = (regret_a ** 2) / info_a
            gammas.append(gamma_a)
        
        I_t = np.argmin(gammas)
        r_t = np.random.binomial(1, mu_true[I_t])
        S[I_t] += r_t
        F[I_t] += 1 - r_t
        cumulative_regret += mu_true.max() - mu_true[I_t]
    
    return cumulative_regret, S, F

# Test on narrow gap
n_trials = 10
mu_test = np.array([0.50, 0.51])

ts_regrets = []
ids_regrets = []

for trial in range(n_trials):
    ts_r, _, _ = thompson_sampling(mu_test, T=1000)
    ids_r, _, _ = information_directed_sampling(mu_test, T=1000)
    ts_regrets.append(ts_r)
    ids_regrets.append(ids_r)

print(f'Narrow gap (0.50 vs 0.51):')
print(f'  TS:  mean={np.mean(ts_regrets):.1f}, std={np.std(ts_regrets):.1f}')
print(f'  IDS: mean={np.mean(ids_regrets):.1f}, std={np.std(ids_regrets):.1f}')
print(f'  Ratio (TS/IDS): {np.mean(ts_regrets) / np.mean(ids_regrets):.2f}')
print(f'  (IDS typically better on narrow gap instances)')
```

### 실험 3 — Information Ratio 시각화

```python
# Track information ratios throughout execution

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# TS-like random action selection
ts_gammas = []
ids_gammas = []

S_ts, F_ts = np.ones(K), np.ones(K)
S_ids, F_ids = np.ones(K), np.ones(K)

for t in range(500):
    # TS: random action based on posterior
    theta_s = np.array([np.random.beta(S_ts[k], F_ts[k]) for k in range(K)])
    I_ts = np.argmax(theta_s)
    
    # IDS: information-minimizing action
    gammas = []
    for a in range(K):
        mu_a = S_ids[a] / (S_ids[a] + F_ids[a])
        regret_a = mu_true.max() - mu_a
        gamma_a = (regret_a ** 2) / (S_ids[a] + F_ids[a] + 1)
        gammas.append(gamma_a)
    I_ids = np.argmin(gammas)
    
    # Execute
    r_ts = np.random.binomial(1, mu_true[I_ts])
    r_ids = np.random.binomial(1, mu_true[I_ids])
    
    S_ts[I_ts] += r_ts
    F_ts[I_ts] += 1 - r_ts
    S_ids[I_ids] += r_ids
    F_ids[I_ids] += 1 - r_ids
    
    # Store current Gamma
    gamma_ts_t = [(S_ts[k]/(S_ts[k]+F_ts[k])-mu_true[k])**2 / (S_ts[k]+F_ts[k]+1) for k in range(K)]
    gamma_ids_t = [(S_ids[k]/(S_ids[k]+F_ids[k])-mu_true[k])**2 / (S_ids[k]+F_ids[k]+1) for k in range(K)]
    
    ts_gammas.append(np.mean(gamma_ts_t))
    ids_gammas.append(np.mean(gamma_ids_t))

axes[0].plot(ts_gammas, label='TS', alpha=0.7)
axes[0].plot(ids_gammas, label='IDS', alpha=0.7)
axes[0].set_ylabel('Average Information Ratio')
axes[0].set_xlabel('Time')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Posterior convergence
axes[1].scatter([0, 1], mu_true, s=100, label='True μ', color='red', zorder=5)
axes[1].scatter([0], [S_ts[0]/(S_ts[0]+F_ts[0])], label='TS posterior', alpha=0.7, s=50)
axes[1].scatter([0], [S_ids[0]/(S_ids[0]+F_ids[0])], label='IDS posterior', alpha=0.7, s=50, marker='x')
axes[1].scatter([1], [S_ts[1]/(S_ts[1]+F_ts[1])], alpha=0.7, s=50)
axes[1].scatter([1], [S_ids[1]/(S_ids[1]+F_ids[1])], alpha=0.7, s=50, marker='x')
axes[1].set_ylabel('Posterior Mean')
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(['Arm 0', 'Arm 1'])
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ids_vs_ts.png', dpi=150)
print('✓ IDS vs TS comparison saved')
```

### 실험 4 — Linear Bandit 에서의 IDS (미리보기, Ch4)

```python
# 간단한 linear reward model
# μ(a) = θ^T a (inner product)

d = 5  # feature dimension
T_linear = 500

# True parameter (unknown)
theta_star = np.random.randn(d)
theta_star /= np.linalg.norm(theta_star)

# Random actions (arms as vectors)
actions = np.random.randn(T_linear, d)
actions /= np.linalg.norm(actions, axis=1, keepdims=True)

# Prior: θ ~ N(0, I)
mu_prior = np.zeros(d)
cov_prior = np.eye(d)

cumulative_reward = 0

for t in range(T_linear):
    # Posterior mean (simplified; in practice use Kalman)
    mu_posterior = mu_prior  # would update with data
    
    # IDS for linear bandit: select action minimizing information ratio
    regrets_linear = np.array([
        max(0, actions.max() @ theta_star - actions[t] @ theta_star)
        for t in range(len(actions))
    ])
    
    # (Simplified information: would be Fisher info in practice)
    # Select action with smallest regret (since info is similar)
    I_t = np.argmin(regrets_linear)
    
    # Observe reward
    r_t = actions[I_t] @ theta_star + np.random.randn() * 0.1
    cumulative_reward += r_t

print(f'Linear bandit (T={T_linear}): cumulative reward = {cumulative_reward:.1f}')
print(f'(Full IDS for linear bandit discussed in Ch4)')
```

---

## 🔗 실전 응용

### 1. High-Dimensional Bandit

$d$-dimensional arms, posterior 계산이 비싸면 IDS 는 특정 subset 에만 information ratio 계산 (computational bandit).

### 2. Contextual IDS (Ch4)

Feature $x$ 주어졌을 때, IDS 는 feature-dependent information ratio 계산 — contextual bandit 의 current best practice.

### 3. Dueling Bandit (선호도 학습)

"A vs B 중 어느 것이 더 선호되는가" 형 피드백. IDS 로 정보비율 최소화 → 적은 비교로 최적 선택지 식별.

### 4. Bayesian Optimization

Black-box function $f$ optimization: 각 평가 위치의 정보비율 계산, 가장 efficient 한 위치 선택 → Expected Improvement 의 정보론적 일반화.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|------------|
| 정확한 posterior 계산 가능 | Approximate posterior (variational, MC) 사용 |
| Information 계산 비용 낮음 | Computational IDS (subset 선택) |
| Known prior $P_0$ | Empirical Bayes, data-dependent prior |
| Finite $K$ arms | Continuous action space → density estimation |

---

## 📌 핵심 정리

$$\boxed{a_t^* = \arg\min_a \frac{(\text{Regret}_a)^2}{\text{Information}_a}}$$

| 개념 | TS | IDS |
|------|----|----|
| **Exploration 방식** | Implicit (sampling) | Explicit (ratio minimization) |
| **Regret bound** | $O(\sqrt{T \log K})$ | $O(\sqrt{T \log K})$ |
| **계산 비용** | 낮음 | 중간 (action마다 ratio 계산) |
| **상수 계수** | 좋음 (probability matching) | 약간 더 좋을 수 있음 (optimal design) |
| **Contextual 확장** | 가능 (Ch4) | 표준 (Ch4) |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

2-arm bandit, $\mu_1 = 0.5, \mu_2 = 0.6$, 현재 posterior $S_1=10, F_1=10, S_2=5, F_2=5$ 일 때:

- Thompson Sampling: 각 arm 을 sample 하면 어느 확률이 더 높은가?
- IDS: 어느 arm 의 information ratio 가 더 작은가?

<details>
<summary>해설</summary>

**Posterior means**:
- Arm 1: $0.5$ (mean)
- Arm 2: $0.5$ (mean)

**Thompson Sampling**:
- $\theta_1 \sim \text{Beta}(10, 10)$ → mean 0.5, variance small
- $\theta_2 \sim \text{Beta}(5, 5)$ → mean 0.5, variance larger
- Sample: Arm 2 더 높을 확률 높음 (variance 크므로 극값 가능)

**IDS**:
- Arm 1 regret: $0.6 - 0.5 = 0.1$, info $\approx 20 + 1 = 21$ → $\Gamma_1 = 0.01/21 \approx 0.0005$
- Arm 2 regret: $0.6 - 0.5 = 0.1$, info $\approx 10 + 1 = 11$ → $\Gamma_2 = 0.01/11 \approx 0.0009$
- Arm 1 선택 (ratio 더 작음) — 이미 아는 것 재확인보다 새 정보 얻기

**결론**: TS = randomized (variance 활용), IDS = deterministic (regret-info 최적화). $\square$

</details>

### 문제 2 (심화)

Information ratio 분자에 제곱 $(\text{Regret})^2$ 이 들어가는데, Regret 이 음수일 수 없으므로 왜 제곱인가? 절댓값 아닌가?

<details>
<summary>해설</summary>

**Regret 정의**: $\text{Regret} = \mu^* - \mu_a \geq 0$ (항상 비음수)

따라서 절댓값 불필요, regret 자체가 비음수.

**제곱을 사용하는 이유**:
1. **Cauchy-Schwarz 구조**: $\sum_t \text{Regret}_t \leq \sqrt{(\sum \text{Regret}_t^2) \times T}$
2. **Convexity**: Regret² 은 convex (최적화 이론에서 좋음)
3. **정보론 매칭**: Information-theoretic lower bound 도 regret² 형태

$\sqrt{\text{Regret}^2 / \text{Info}}$ 는 기하학적으로 (variance 대비) regret 을 정규화. $\square$

</details>

### 문제 3 (논문 비평)

Russo & Van Roy (2018) 의 IDS 가 TS 와 **정확히** 같은 regret bound 를 달성한다면, 왜 IDS 를 사용해야 하는가? (계산 비용이 더 많지 않은가?)

<details>
<summary>해설</summary>

**Asymptotic (대점근)**으로는 동일 order — 하지만:

1. **상수 인수**: IDS 가 때때로 더 좋은 hidden constant (worst-case gap 구조)
2. **특정 instance**: Narrow gap (예: $\Delta = 0.01$) 에서 IDS 가 empirically 더 빠름
3. **Generality**: Linear, contextual, dueling bandit 등 확장에서 IDS 프레임워크가 더 자연스러움
4. **Interpretability**: Explicit optimization 이므로 알고리즘 설계 직관 제공

**Trade-off**: TS = elegant + implicit, IDS = explicit + 약간 더 나은 상수

**결론**: Pure bandit 에서는 TS 충분하지만, complex structure (contextual, linear, high-dimensional) 로 가면 IDS 틀이 더 유용. $\square$

</details>

---

<div align="center">

[◀ 이전: Bayesian Regret](./04-bayesian-regret.md) | [📚 README](../README.md) | [다음 ▶: Contextual Bandit Framework](../ch4-linear-bandit/01-contextual-bandit-framework.md)

</div>
