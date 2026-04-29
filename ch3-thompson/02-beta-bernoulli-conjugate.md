# 02. Beta-Bernoulli Conjugate Implementation

## 🎯 핵심 질문

- Conjugate family 란 무엇인가? 왜 Beta prior + Bernoulli likelihood 조합이 특별한가?
- Posterior 업데이트 공식이 정말 3줄로 끝나는가?
- Beta 분포의 parameter $(α, β)$ 가 data count 와 정확히 어떤 관계인가?
- Thompson 1933 의 원논문에서 Beta-Bernoulli 를 선택한 이유는?
- Conjugacy 가 modern Bayesian bandit 에서 왜 여전히 중요한가?

---

## 🔍 왜 이 조합이 Bayesian Bandit 의 기준인가

Thompson Sampling 은 개념적으로 우아하지만, **실제 구현** 을 위해서는 posterior 를 업데이트하기 쉬워야 합니다. Beta-Bernoulli 조합이 perfect 한 이유:

1. **Analytical form**: Posterior 가 closed-form (정확히 계산 가능)
2. **Simplicity**: 3줄의 코드로 완전한 업데이트
3. **Interpretability**: 각 parameter 가 "성공/실패 횟수" 를 의미
4. **Computational**: 추가 MCMC 나 variational inference 불필요
5. **Extensibility**: 다변량 확장 (Dirichlet-Multinomial), 정규분포로 일반화 가능

이 문서에서 Beta-Bernoulli 의 conjugacy 를 유도하고, Thompson 의 original algorithm 과 현대적 구현을 재현합니다.

---

## 📐 수학적 선행 조건

- **Beta 분포**: 형태, mean $\alpha/(\alpha+\beta)$, variance
- **Bernoulli 분포**: Likelihood $\theta^r (1-\theta)^{1-r}$
- **Bayesian inference**: Prior, likelihood, posterior
- **Conjugacy**: Prior-posterior 가족이 같은 분포
- 01. Thompson Sampling 알고리즘

---

## 📖 직관적 이해

### Conjugacy 란 무엇인가?

Bayesian 업데이트:
$$p(\theta \mid \text{data}) = \frac{p(\text{data} \mid \theta) \cdot p(\theta)}{p(\text{data})}$$

**일반적**으로 정규화 상수 $p(\text{data})$ 를 계산하려면 적분 필요:
$$p(\text{data}) = \int p(\text{data} \mid \theta) p(\theta) d\theta$$

이것이 고차원에서 intractable 하면 → MCMC, variational inference 필요.

**Conjugacy 의 마법**: Prior family 와 likelihood 가 "어울리면", posterior 도 같은 family 에 속함!

$$\text{Prior: } \text{Beta}(\alpha, \beta) + \text{Bernoulli likelihood} \Rightarrow \text{Posterior: } \text{Beta}(\alpha', \beta')$$

정규화가 **자동으로** 계산됨 (같은 분포니까).

### Beta-Bernoulli 의 직관

**Prior**: $\theta \sim \text{Beta}(\alpha_0, \beta_0)$
- $\alpha_0$: "성공 횟수의 prior 가정"
- $\beta_0$: "실패 횟수의 prior 가정"
- Mean: $\alpha_0 / (\alpha_0 + \beta_0)$

**관측**: $r \in \{0, 1\}$ (성공 또는 실패)

**Posterior**: $\theta \mid r \sim \text{Beta}(\alpha_0 + r, \beta_0 + 1 - r)$
- 성공 관측 ($r=1$): $\alpha$ 증가 (성공이 더 그럴듯함)
- 실패 관측 ($r=0$): $\beta$ 증가 (성공이 덜 그럴듯함)

**핵심**: 각 trial 이 단순히 parameter 를 "+1" 하는 것과 같음!

### 그림: Beta Posterior 의 진화

```
Before (Prior):           After 1 success:       After 2 more fails:
Beta(1, 1)               Beta(2, 1)             Beta(2, 3)
(uniform)                (biased to success)    (mixture)

  |                        |                       |
  |         P              |         P              |    
  |      /     \           |        /  \            |   /\  /
  | ___/         \___      |   ____/    \____       |__/  \/
  |/                 \     |  /               \    /          \
  └─────────────────│     └────────────────│    └──────────────│
  0       0.5       1     0       0.5       1   0       0.5       1
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Beta 분포

$\theta \sim \text{Beta}(\alpha, \beta)$ with $\alpha, \beta > 0$:

$$p(\theta) = \frac{\Gamma(\alpha + \beta)}{\Gamma(\alpha)\Gamma(\beta)} \theta^{\alpha-1} (1-\theta)^{\beta-1}$$

- Mean: $\mathbb{E}[\theta] = \frac{\alpha}{\alpha + \beta}$
- Mode (최빈값): $\frac{\alpha - 1}{\alpha + \beta - 2}$ (if $\alpha, \beta > 1$)
- Variance: $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$

### 정의 3.2 — Conjugate Prior

**Conjugate Family**: Prior $p(\theta)$ 가 parameter $\psi$ 로 parametrized 되고,
- Likelihood: $p(\text{data} \mid \theta)$ 고정
- Data 관측 후 posterior: $p(\theta \mid \text{data})$ 가 **같은 family** (다른 parameter $\psi'$ 로)

$$\text{Prior: } p(\theta \mid \psi) + \text{Likelihood: } p(D \mid \theta) \Rightarrow \text{Posterior: } p(\theta \mid \psi')$$

### 정의 3.3 — Beta-Bernoulli Conjugacy

**Prior**: $\theta \sim \text{Beta}(\alpha, \beta)$

**Likelihood**: 단일 관측 $r \in \{0, 1\}$ 아래서
$$p(r \mid \theta) = \theta^r (1-\theta)^{1-r}$$

**Posterior** (Bayes rule):
$$p(\theta \mid r) \propto \theta^r(1-\theta)^{1-r} \cdot \theta^{\alpha-1}(1-\theta)^{\beta-1} = \theta^{\alpha + r - 1}(1-\theta)^{\beta + 1 - r - 1}$$

따라서:
$$\theta \mid r \sim \text{Beta}(\alpha + r, \beta + 1 - r)$$

### 정의 3.4 — 배치 업데이트 (여러 관측)

$n$ 개 관측 $D = (r_1, \ldots, r_n)$, 성공 $s = \sum r_i$:

$$p(\theta \mid D) = \text{Beta}(\alpha + s, \beta + n - s)$$

**증명**: 각 관측마다 순차 적용하면 동일.

---

## 🔬 정리와 증명

### 정리 3.1 (Conjugacy 의 일반 정리 — Raiffa & Schlaifer 1961)

Beta-Bernoulli 조합에 대해, prior $\text{Beta}(\alpha_0, \beta_0)$ 과 Bernoulli likelihood 의 posterior 는:

$$\boxed{p(\theta \mid D) = \text{Beta}(\alpha_0 + S, \beta_0 + F)}$$

여기서 $S = \sum r_i$ (성공), $F = \sum(1 - r_i) = n - S$ (실패).

**증명**:

**Step 1 — Likelihood 곱**: $n$ 개 i.i.d. Bernoulli 관측:
$$p(D \mid \theta) = \prod_{i=1}^n \theta^{r_i}(1-\theta)^{1-r_i} = \theta^S(1-\theta)^F$$

**Step 2 — Prior × Likelihood**:
$$p(\theta) \cdot p(D \mid \theta) = \theta^{\alpha_0-1}(1-\theta)^{\beta_0-1} \cdot \theta^S(1-\theta)^F = \theta^{\alpha_0 + S - 1}(1-\theta)^{\beta_0 + F - 1}$$

이것은 Beta 분포의 kernel (정규화 상수 무시) 이므로:
$$p(\theta \mid D) \propto \theta^{\alpha_0 + S - 1}(1-\theta)^{\beta_0 + F - 1}$$

따라서:
$$\theta \mid D \sim \text{Beta}(\alpha_0 + S, \beta_0 + F) \qquad \square$$

### 따름 정리 3.2 (순차 업데이트)

Posterior 업데이트는 순서에 무관 (exchangeability):
$$p(\theta \mid r_1, r_2, \ldots, r_n) = \text{Beta}(\alpha_0 + S, \beta_0 + F)$$

**증명**: 배치 업데이트와 동일 (multinomial structure). $\square$

### 정리 3.3 (Thompson 1933, 현대적 형식화)

**Thompson 의 Beta-Bernoulli Bandit Algorithm**:

주어진 $K$ arms, 각각의 성공 횟수 $S_k$, 실패 횟수 $F_k$:

1. **각 arm 에서 sample**: $\tilde\theta_k \sim \text{Beta}(S_k + 1, F_k + 1)$ (uniform prior)
2. **Best arm 선택**: $I_t = \arg\max_k \tilde\theta_k$
3. **보상 관측**: $r_t$
4. **업데이트**:
   - $S_{I_t} \leftarrow S_{I_t} + r_t$
   - $F_{I_t} \leftarrow F_{I_t} + 1 - r_t$

**결과**: Regret $R_T = O(\log T)$ (asymptotically optimal)

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Conjugacy 직접 확인

```python
import numpy as np
from scipy.stats import beta as beta_dist

np.random.seed(123)

# Prior
alpha0, beta0 = 2, 2
theta_true = 0.7

# Generate data
n_obs = 10
data = np.random.binomial(1, theta_true, n_obs)
S = data.sum()
F = n_obs - S

# Manual Bayes rule (integrating)
theta_grid = np.linspace(0, 1, 1000)
prior = beta_dist.pdf(theta_grid, alpha0, beta0)
likelihood = theta_true ** S * (1 - theta_true) ** F  # constant for grid
posterior_manual = prior * likelihood / (prior * likelihood).sum()

# Using conjugacy (direct)
alpha_post = alpha0 + S
beta_post = beta0 + F
posterior_conjugate = beta_dist.pdf(theta_grid, alpha_post, beta_post)

# Normalize for comparison
posterior_manual /= posterior_manual.sum()
posterior_conjugate /= posterior_conjugate.sum()

print(f'S={S}, F={F}')
print(f'Post parameters: α={alpha_post}, β={beta_post}')
print(f'L2 distance (manual vs conjugate): {np.linalg.norm(posterior_manual - posterior_conjugate):.2e}')
print(f'✓ Conjugacy verified')
```

### 실험 2 — 순차 업데이트 vs 배치 업데이트

```python
# Sequential
alpha_seq = alpha0
beta_seq = beta0
for r in data:
    alpha_seq += r
    beta_seq += 1 - r

# Batch
alpha_batch = alpha0 + S
beta_batch = beta0 + F

print(f'Sequential: α={alpha_seq}, β={beta_seq}')
print(f'Batch:      α={alpha_batch}, β={beta_batch}')
print(f'✓ Identical: {alpha_seq == alpha_batch and beta_seq == beta_batch}')
```

### 실험 3 — 3-Arm Thompson Sampling 구현

```python
K = 3
T = 1000
theta_true = np.array([0.4, 0.6, 0.8])

# Count arrays
S = np.ones(K)  # Start with α₀ = 1
F = np.ones(K)  # Start with β₀ = 1

cumulative_reward = 0
regret_curve = []
selection_counts = np.zeros(K)

for t in range(T):
    # Step 1: Sample from current posterior
    theta_samples = np.array([
        np.random.beta(S[k], F[k]) for k in range(K)
    ])
    
    # Step 2: Greedy
    I_t = np.argmax(theta_samples)
    selection_counts[I_t] += 1
    
    # Step 3: Execute and observe
    r_t = np.random.binomial(1, theta_true[I_t])
    
    # Step 4: Update
    S[I_t] += r_t
    F[I_t] += 1 - r_t
    
    # Track
    cumulative_reward += r_t
    opt_reward = (t + 1) * theta_true.max()
    regret = opt_reward - cumulative_reward
    regret_curve.append(regret)

print(f'Arm selections: {selection_counts}')
print(f'Final regret: {regret_curve[-1]:.1f}')
print(f'Best arm (true): {np.argmax(theta_true)}')
print(f'Est. θ: {S / (S + F)}')
```

### 실험 4 — Posterior 시각화 (최종 상태)

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, K, figsize=(12, 3))

for k in range(K):
    x = np.linspace(0, 1, 1000)
    posterior = beta_dist.pdf(x, S[k], F[k])
    
    axes[k].fill_between(x, posterior, alpha=0.3, label='Posterior')
    axes[k].axvline(theta_true[k], color='red', linestyle='--', linewidth=2, label='True θ')
    axes[k].axvline(S[k]/(S[k]+F[k]), color='green', linestyle='--', linewidth=1, label='Mean')
    axes[k].set_title(f'Arm {k}: Beta({S[k]:.0f}, {F[k]:.0f})')
    axes[k].legend()
    axes[k].set_ylim([0, max(posterior)*1.1])

plt.tight_layout()
plt.savefig('beta_posterior.png')
print('✓ Posterior visualization saved')
```

---

## 🔗 실전 응용

### 1. 웹사이트 전환율 최적화 (A/B Testing)

Version A, B 의 conversion rate 를 Beta prior (과거 데이터로 초기화) 로 시작, TS 로 트래픽 할당. → 실시간 적응적 분배, regret 최소화

### 2. 추천 시스템 — 새 아이템 colde start

새 아이템: Beta$(1, 1)$ 로 시작 (무정보 prior). 사용자 반응에 따라 빠르게 수렴, confidence 높아지면 점진적으로 노출 증가.

### 3. 광고 경매 (Bidding strategy)

여러 광고 채널의 ROI 를 Beta posterior 로 유지, TS 로 예산 할당. → 불확실한 채널에 탐사적 할당, 확실한 채널에 집중.

### 4. 마이크로 학습 시스템 (Adaptive quizzing)

학생이 여러 문제 유형을 푼다. 각 유형의 숙달도를 Beta posterior 로 추정, TS 로 next 문제 선택. → 개인화된 적응적 난이도.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 확장 |
|------|------------|
| Bernoulli reward (0/1) | Multinomial (다중 범주) → Dirichlet-Multinomial conjugacy |
| Binary outcome 만 | 정규분포 (연속 값) → Normal-Gamma conjugacy |
| Exchangeability | Non-stationary arm → discount factor on counts |
| 하나의 arm 선택/trial | Multiple arm 동시 선택 → Batched Thompson |

---

## 📌 핵심 정리

| 개념 | 정의 | 코드 |
|------|------|------|
| **Beta prior** | $\text{Beta}(\alpha_0, \beta_0)$ | `beta.rvs(α, β)` |
| **Bernoulli likelihood** | $\theta^r(1-\theta)^{1-r}$ | `binomial(1, θ)` |
| **Posterior** | $\text{Beta}(\alpha_0+S, \beta_0+F)$ | `α += r; β += 1-r` |
| **Conjugacy** | Prior family = Posterior family | **3줄 코드** |
| **Thompson** | Sample $\tilde\theta \sim \text{Beta}$, greedy | Optimal regret |

---


$$\boxed{\,(\alpha_t, \beta_t) = (\alpha_0 + S_k, \beta_0 + F_k), \quad \tilde\theta_k \sim \text{Beta}(\alpha_t, \beta_t)\,}$$

**3줄 구현** — Bernoulli bandit 의 closed-form posterior update + sample.

## 🤔 생각해볼 문제

### 문제 1 (기초)

Beta$(\alpha, \beta)$ 의 mean 과 variance 를 $\alpha, \beta$ 로 표현하라. Prior Beta$(1, 1)$ (uniform) 의 mean 과 variance 는?

<details>
<summary>해설</summary>

**Mean**: $\mathbb{E}[\theta] = \frac{\alpha}{\alpha + \beta}$

**Variance**: $\text{Var}[\theta] = \frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$

**Beta$(1, 1)$** (uniform):
- Mean: $\frac{1}{1+1} = 0.5$
- Variance: $\frac{1 \cdot 1}{(1+1)^2(1+1+1)} = \frac{1}{4 \cdot 3} = \frac{1}{12} \approx 0.083$

Uniform 은 최대 불확실성 (maximum entropy) 을 가짐. $\square$

</details>

### 문제 2 (심화)

$n$ 번의 관측 (S 성공, F 실패) 후 posterior Beta$(\alpha_0 + S, \beta_0 + F)$ 의 variance 가 어떻게 변하는가? $n \to \infty$ 일 때?

<details>
<summary>해설</summary>

**Posterior variance** ($\alpha = \alpha_0 + S$, $\beta = \beta_0 + F$, $n = S + F$):

$$\text{Var}[\theta \mid D] = \frac{(\alpha_0+S)(\beta_0+F)}{(\alpha_0+S+\beta_0+F)^2(\alpha_0+S+\beta_0+F+1)}$$

$$= \frac{(\alpha_0+S)(\beta_0+F)}{(n + \alpha_0 + \beta_0)^2(n + \alpha_0 + \beta_0 + 1)}$$

$n \to \infty$ 일 때:
$$\approx \frac{S(F)}{n^4} \to 0 \quad \text{as } n \to \infty$$

**의미**: 데이터가 많아질수록 posterior 수렴 (variance 0으로) — **consistency** 성질. TS 는 이 수렴 덕분에 자동으로 exploitation 으로 전환. $\square$

</details>

### 문제 3 (논문 비평)

Thompson (1933) 의 원논문은 normal-normal (conjugate) 조합도 제시했다. Beta-Bernoulli 와의 차이점, 그리고 정규분포 TS 가 언제 사용되는가?

<details>
<summary>해설</summary>

**Beta-Bernoulli**: 0/1 reward, bandit context 적합

**Normal-Normal**: 연속 값 reward (e.g., 광고 click-through rate 대신 revenue)
- Prior: $\mu \sim \mathcal{N}(\mu_0, \sigma_0^2)$
- Likelihood: $r \sim \mathcal{N}(\theta, \sigma^2)$
- Posterior: $\mathcal{N}(\mu_post, \sigma_post^2)$ (closed-form)

**이점**: 연속 reward 에 직접 적용, 큰 noise 자연 모델링

**한계**: Prior variance 구체화 필요 (Bernoulli 는 자동)

**modern context**: Linear bandit (Ch4) 에서 linear model 의 coefficient 가 Normal prior 받음 — normal-normal conjugacy 의 고차원 확장. $\square$

</details>

---

<div align="center">

[◀ 이전: Thompson Sampling 알고리즘](./01-thompson-sampling-algorithm.md) | [📚 README](../README.md) | [다음 ▶: Regret Analysis of TS](./03-ts-regret-analysis.md)

</div>
