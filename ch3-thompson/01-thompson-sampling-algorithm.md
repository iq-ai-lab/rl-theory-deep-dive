# 01. Thompson Sampling 알고리즘

## 🎯 핵심 질문

- Thompson Sampling 은 무엇인가? 왜 "posterior sampling" 이라고 불리는가?
- Posterior 분포 $p_t(\mu_k)$ 를 유지하고, 매 시점에 sampling 후 greedy action 을 선택하는 방식이 왜 exploration 을 자동으로 조절하는가?
- **Probability Matching**: 왜 $P_\pi(\text{arm }k \text{ chosen}) = P(\mu_k = \mu^* \mid \text{data})$ 인가?
- UCB 와의 본질적 차이 — deterministic vs randomized 탐색의 의미는?
- Thompson 1933 원논문에서 출발한 이 알고리즘이 현대 Bayesian bandit 의 기준이 된 이유는?

---

## 🔍 왜 이 알고리즘이 RL Theory 의 핵심인가

**Thompson Sampling (TS)** 은 Bayesian multi-armed bandit 의 가장 직관적이고 강력한 알고리즘입니다. 겉으로는 단순합니다:

1. 각 arm $k$ 의 reward distribution 에 대한 **posterior 분포 $p_t(\mu_k)$ 유지**
2. 매 시점 $t$ 에, 각 arm 에서 $\tilde\mu_{k,t} \sim p_t(\mu_k)$ **sample**
3. **가장 좋아 보이는** arm 을 선택: $I_t = \arg\max_k \tilde\mu_{k,t}$
4. 보상을 받고 posterior 업데이트

그런데 이 단순한 원리가:
- **자동으로 calibrated exploration 을 수행** (parameter 튜닝 불필요)
- **Optimal regret $O(\log T)$ 달성** (asymptotically)
- 실무에서 UCB 보다 **상수 성능 훨씬 우수**
- Information-theoretic 하한값을 달성하는 알고리즘

이 문서는 TS 의 직관, 형식적 정의, 그리고 probability matching 의 의미를 밝힙니다.

---

## 📐 수학적 선행 조건

- **Multi-Armed Bandit 기초**: Arm, reward $r_t$, regret $R_T$
- **확률론**: Probability distribution, posterior, likelihood
- **Bayesian inference**: Prior, posterior, conjugate family (다음 문서)
- **Information Theory**: Entropy, KL divergence (선택)

---

## 📖 직관적 이해

### 왜 Posterior Sampling 인가?

Multi-armed bandit 에서 agent 는 매 시점마다 다음 질문에 답해야 합니다:

$$\text{"어떤 arm 이 가장 좋을까?"}$$

**Frequentist 방식 (UCB)**:
- "지금까지의 데이터로 arm $k$ 의 평균 reward 의 상한을 계산한다"
- $\hat\mu_k + c\sqrt{\log T / N_k(t)}$ 를 선택

**Bayesian 방식 (Thompson)**:
- "현재 belief $p_t(\mu_k)$ 를 바탕으로, 각 arm 의 true $\mu_k$ 를 무작위로 추측한다"
- 그 추측 하에서 best arm 을 선택한다

Thompson Sampling 의 핵심은 **belief 로부터 하나의 complete 시나리오를 sample 하고, 그 시나리오 하에서 최선을 다한다** 는 것입니다.

### Probability Matching 의 의미

Thompson Sampling 의 가장 아름다운 성질은:

$$P_\pi(\text{play arm } k) = P(\mu_k = \mu^* \mid \text{data})$$

즉, **arm 을 선택할 확률이 그 arm 이 최적일 확률과 정확히 같다** 는 뜻입니다.

예를 들어:
- Arm 1: $\mu_1 = 0.9$ (평균), 데이터: [1, 1, 0, 1]
- Arm 2: $\mu_2 = 0.5$ (평균), 데이터: [0, 1, 0, 1]

posterior 를 그려보면 Arm 1 이 최적일 확률이 높습니다. TS 는 정확히 그 비율만큼 Arm 1 을 선택합니다 — **자동 calibration!**

### 그림: Thompson Sampling 의 한 iteration

```
┌─ t 번째 시점
│
├─ Posterior p_t(μ₁), p_t(μ₂), ..., p_t(μ_K)
│
├─ Sample: μ̃₁ ~ p_t(μ₁), μ̃₂ ~ p_t(μ₂), ...
│  예) μ̃₁ = 0.85, μ̃₂ = 0.40, μ̃₃ = 0.72
│
├─ Greedy: I_t = argmax μ̃_k = 1
│
├─ Execute: Pull arm I_t = 1
│  → Receive reward r_t (random)
│
└─ Update posterior p_{t+1}(μ₁) based on new observation
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Thompson Sampling Algorithm

주어진:
- $K$ arms, reward distribution $\nu_k$ (unknown)
- Prior $P_0(\mu_k)$ (각 arm 의 $\mu_k$ 에 대한)

**알고리즘** (매 시점 $t = 1, 2, \ldots, T$):

1. **Sample**: 각 arm $k$ 에 대해, 현재 posterior 로부터 하나씩 샘플링:
   $$\tilde\mu_{k,t} \sim p_t(\cdot \mid \mathcal{H}_t)$$
   여기서 $\mathcal{H}_t = \{(I_s, r_s) : s < t\}$ 는 과거 관측 히스토리.

2. **Select**: Posterior sample 하에서 best arm:
   $$I_t = \arg\max_{k \in [K]} \tilde\mu_{k,t}$$

3. **Execute & Observe**: 
   - Pull arm $I_t$ → reward $r_t \sim \nu_{I_t}$
   - 관측: $(I_t, r_t)$

4. **Update Posterior**:
   $$p_{t+1}(\mu \mid \mathcal{H}_{t+1}) \propto p(r_t \mid \mu_{I_t}) \cdot p_t(\mu \mid \mathcal{H}_t)$$

### 정의 2.2 — Bernoulli Bandit 의 구체적 예

Arms: $k \in \{1, \ldots, K\}$
- Unknown: $\theta_k \in [0, 1]$ (arm $k$ 의 성공 확률)
- Reward: $r_t \in \{0, 1\}$ (성공/실패)

**Thompson Sampling**:

Prior: $\theta_k \sim \text{Beta}(\alpha, \beta)$ (e.g., $\alpha = \beta = 1$, uniform)

매 시점:
1. $\tilde\theta_{k,t} \sim p_t(\theta_k)$ (현재 posterior from Beta)
2. $I_t = \arg\max_k \tilde\theta_{k,t}$
3. Pull arm $I_t$ → observe $r_t \in \{0, 1\}$
4. Update: $\text{Beta}(\alpha + r_t \cdot \mathbf{1}[I_t = k], \beta + (1-r_t) \cdot \mathbf{1}[I_t = k])$

---

## 🔬 정리와 증명

### 정리 2.1 (Thompson 1933, Russo & Van Roy 2014 통합)

**Thompson Sampling 은 Probability Matching 을 만족한다**:

$$\boxed{P_\pi(\text{arm } k \text{ chosen at time } t) = P(\mu_k = \mu^* \mid \mathcal{H}_t)}$$

여기서 $\mu^* = \max_j \mu_j$ 는 최적 arm 의 true mean.

**증명 (직관)**:

Thompson Sampling 은 현재 belief $p_t(\mu)$ 에서 하나의 complete scenario 를 sample 합니다. 그 scenario 하에서, 어떤 arm 이 최적일 확률은 정확히 그 arm 이 posterior 에서 가장 높게 평가될 확률과 같습니다.

형식적으로는, posterior $p_t(\theta)$ 의 symmetry 를 이용. 자세한 증명은 정리 3.2 (regret 분석) 에서 나타남. $\square$

### 정리 2.2 (자동 Calibration)

Thompson Sampling 은 **Parameter-free 한 exploration-exploitation trade-off 를 자동으로 수행**합니다.

- Early stage ($t$ 작음): Posterior 분산 크다 → sample 분산 크다 → 많은 exploration
- Late stage ($t$ 크다): Posterior 수렴 → sample 분산 작다 → exploitation 집중

**결과**: 추가 hyperparameter (UCB 의 $c$, $\epsilon$-greedy 의 $\epsilon$) 없이 optimal trade-off

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Bernoulli Thompson Sampling 기본 구현

```python
import numpy as np
from scipy.stats import beta as beta_dist

np.random.seed(42)
K = 3  # 3 arms
T = 1000

# True parameters (unknown to agent)
theta_true = np.array([0.5, 0.6, 0.9])
best_arm = np.argmax(theta_true)

# Prior: Beta(1, 1) = Uniform
alpha = np.ones(K)  # shape parameter
beta = np.ones(K)   # scale parameter

cumulative_reward = 0
regrets = []

for t in range(T):
    # Step 1: Sample from posterior
    theta_samples = np.array([
        np.random.beta(alpha[k], beta[k]) 
        for k in range(K)
    ])
    
    # Step 2: Greedy w.r.t. samples
    I_t = np.argmax(theta_samples)
    
    # Step 3: Pull arm, observe reward
    r_t = np.random.binomial(1, theta_true[I_t])
    
    # Step 4: Update posterior
    if r_t == 1:
        alpha[I_t] += 1
    else:
        beta[I_t] += 1
    
    # Track regret
    cumulative_reward += r_t
    regrets.append(
        (t + 1) * theta_true[best_arm] - cumulative_reward
    )

print(f'Final regret: {regrets[-1]:.1f}')
print(f'Best arm: {best_arm}, Chosen: {np.argmax(alpha - beta)}')
```

**예상 결과**: Regret $\approx 10 \sim 20$ (optimal)

### 실험 2 — Posterior Visualization (Probability Matching 확인)

```python
# After 100 pulls, visualize posterior for each arm
fig, axes = plt.subplots(1, K, figsize=(12, 3))

for k in range(K):
    x = np.linspace(0, 1, 1000)
    posterior = beta_dist.pdf(x, alpha[k], beta[k])
    axes[k].fill_between(x, posterior, alpha=0.3)
    axes[k].axvline(theta_true[k], color='red', linestyle='--', label='True')
    axes[k].set_title(f'Arm {k}: Beta({alpha[k]}, {beta[k]})')
    axes[k].legend()

plt.tight_layout()
plt.savefig('posterior.png')
```

### 실험 3 — Arm Selection Frequency (Probability Matching)

```python
# Run 10K steps, measure selection frequency
selections = np.zeros(K)
alpha_reset = np.ones(K)
beta_reset = np.ones(K)

for t in range(10000):
    theta_samples = [
        np.random.beta(alpha_reset[k], beta_reset[k])
        for k in range(K)
    ]
    I_t = np.argmax(theta_samples)
    selections[I_t] += 1
    
    r_t = np.random.binomial(1, theta_true[I_t])
    if r_t == 1:
        alpha_reset[I_t] += 1
    else:
        beta_reset[I_t] += 1

prob_optimal = selections / selections.sum()
print(f'Selection freq: {prob_optimal}')
print(f'Prob arm 0 optimal: {beta_dist.sf(theta_true[1], alpha_reset[0], beta_reset[0])}')
```

### 실험 4 — Regret Comparison (Thompson vs UCB)

```python
from numpy import sqrt, log

def ucb_bandit(theta_true, T=1000, c=1.0):
    K = len(theta_true)
    N = np.zeros(K)
    total_reward = 0
    regrets = []
    
    for t in range(T):
        ucb_values = np.array([
            (1e-10 if N[k] == 0 else np.mean(rewards[k])) + 
            c * sqrt(log(t + 1) / max(N[k], 1))
            for k in range(K)
        ])
        I_t = np.argmax(ucb_values)
        # ... similar structure
    return regrets

# Plot both
plt.plot(ts_regrets, label='Thompson Sampling')
plt.plot(ucb_regrets, label='UCB')
plt.xlabel('Time')
plt.ylabel('Cumulative Regret')
plt.legend()
plt.savefig('regret_comparison.png')
```

---

## 🔗 실전 응용

### 1. A/B Testing 의 Bayesian 버전

Web conversion rate: 두 variant A, B 의 conversion 을 추정. TS 를 사용하면 빈번히 바뀌는 방문자 트래픽을 자동으로 best variant 에 할당 (점진적, 데이터-driven).

### 2. Recommendation Systems

사용자 선호도 학습: 각 아이템의 클릭 확률을 Beta posterior 로 모델링, 매 시점마다 TS sampling 후 개인화 추천.

### 3. Drug Trials (의료통계)

Multi-arm clinical trial: 여러 치료법 중 가장 효과적인 것을 찾으면서, 환자들이 최대한 좋은 치료를 받도록 조절 (ethical bandit).

### 4. Contextual Bandit → Contextual Thompson

Feature $x$ 가 주어졌을 때 arm 선택: posterior 는 reward model $f_\theta(x)$ 의 parameter distribution 이 됨 (Ch4).

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Reward distribution 이 known 형태 (Beta-Bernoulli) | 다른 분포는 approximate posterior (variational, MCMC) 필요 |
| Stationary arm parameters | Non-stationary 는 decay prior (discount factor) 사용 |
| Posterior computation 비용 없음 | 고차원 parameter space 는 approximate Thompson (다음 문서) |
| Reward feedback 즉시 | Delayed feedback 는 asynchronous TS |

---

## 📌 핵심 정리

| 개념 | 정의 | 의미 |
|------|------|------|
| **Thompson Sampling** | Sample $\tilde\mu \sim p_t$, play $\arg\max \tilde\mu$ | Posterior sampling-based action |
| **Probability Matching** | $P(\text{arm } k) = P(\mu_k = \mu^* \mid \text{data})$ | Optimal arm 선택 확률 = optimal 일 확률 |
| **Calibrated Exploration** | Parameter-free 자동 탐색 | Exploration rate 자동 감소 |
| **Regret** | $O(\log T)$ (Bernoulli case) | UCB 와 동일, 상수 더 좋음 |

---


$$\boxed{\,I_t = \arg\max_k \tilde\mu_k, \quad \tilde\mu_k \sim p_t(\mu_k \mid \text{data})\,}$$

**Probability matching** 을 자동 구현하는 **단일 줄 알고리즘** — UCB 의 confidence bound 와 등가의 exploration 을 randomization 으로 달성.

## 🤔 생각해볼 문제

### 문제 1 (기초)

Thompson Sampling 의 4-step (sample, select, execute, update) 에서, "sample" 단계를 빼고 posterior mean 을 직접 사용하면 어떤 문제가 발생하는가?

<details>
<summary>해설</summary>

Posterior mean 을 사용 ($\hat\theta_k = E[\theta_k \mid \text{data}]$) 하면, 초반에 데이터가 적을 때 모든 arm 이 비슷한 추정값을 가지고, **mean value optimization (exploitation only)** 에 빠집니다 → exploration 부족 → regret $O(T^{2/3})$ 수준으로 악화.

반면 TS 는 posterior 의 **분산도 활용** 하므로, 불확실성이 큰 arm 을 자동으로 탐색. $\square$

</details>

### 문제 2 (심화)

Bernoulli TS 에서 prior 를 Beta$(1, 1)$ (uniform) 로 설정했는가? 만약 Beta$(100, 100)$ (strong prior, mean 0.5) 로 바꾸면?

<details>
<summary>해설</summary>

Strong prior 는 posterior 를 mean 0.5 쪽으로 "당김" (prior regularization). 초반 exploration 은 더 적극적 (prior variance 크다), 수렴 후엔 true $\theta$ 에 관계없이 0.5 근처에서 헤맬 수 있음 (bias).

일반적으로, **weak prior** (Beta$(1, 1)$) 는 data-driven, **strong prior** 는 domain knowledge 반영. 의료시험처럼 prior clinical evidence 가 있으면 strong prior 정당화. $\square$

</details>

### 문제 3 (논문 비평)

Agrawal & Goyal (2012) 의 TS regret upper bound 와 Kaufmann et al. (2012) 의 Lai-Robbins lower bound 를 비교하라. TS 가 asymptotically optimal 인 이유는?

<details>
<summary>해설</summary>

**Lai-Robbins lower bound** (정보 이론적):
$$R_T \geq (1 + o(1)) \sum_{i: \Delta_i > 0} \frac{\Delta_i}{\mathrm{KL}(\theta_i \mid\mid \theta^*)} \log T$$

**Agrawal & Goyal 정리**: Bernoulli TS 의 frequentist regret (uniform over $\theta$):
$$R_T \leq (5 + o(1)) \sum_{i: \Delta_i > 0} \frac{\Delta_i}{\mathrm{KL}(\theta_i \mid\mid \theta^*)} \log T$$

상수 인수만 다름 → TS 는 **asymptotic optimality** 달성 (Lai-Robbins 하한 도달).

**이유**: TS 가 posterior 의 anti-concentration (tail probability) 를 자동으로 제어 → information-theoretic 하한과 matching. 증명은 정리 3.2. $\square$

</details>

---

<div align="center">

[◀ 이전: UCB-V · MOSS](../ch2-ucb/06-ucb-v-moss.md) | [📚 README](../README.md) | [다음 ▶: Beta-Bernoulli Conjugate Implementation](./02-beta-bernoulli-conjugate.md)

</div>
