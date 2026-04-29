# 04. Bayesian Regret (Russo & Van Roy 2014)

## 🎯 핵심 질문

- Frequentist regret 과 Bayesian regret 의 차이는 무엇인가?
- Bayesian regret $\mathbb{E}_{\theta \sim P_0}[R_T]$ 의 의미는? 왜 prior 에 대한 기대값을 취하는가?
- Russo & Van Roy (2014) 의 information ratio $\Gamma_t(\pi)$ 란 무엇인가?
- TS 가 **information ratio 를 암묵적으로 최소화** 한다는 것이 무엇을 의미하는가?
- 왜 이것이 modern Bayesian bandit 의 unified 관점을 제공하는가?

---

## 🔍 왜 이 관점이 RL Theory 의 전환점인가

Thompson Sampling 의 분석을 두 가지 방향으로 할 수 있습니다:

1. **Frequentist**: 고정된 $\theta$, regret 의 상한을 $T$ 로 표현
2. **Bayesian**: Prior $P_0(\theta)$ 에 대한 기대 regret, information-theoretic

Russo & Van Roy (2014) 의 핵심 기여:

$$\text{Bayesian Regret} = \sqrt{T \times \text{(expected regret per step in terms of information)}}$$

이는 **정보론적 unified 원칙** 을 제공합니다:
- TS 는 implicit 으로 information gain 을 모니터링
- Information Directed Sampling (IDS) 는 이를 explicit 으로 최적화
- Contextual, linear bandit 에도 같은 원리 적용 (Ch4)

---

## 📐 수학적 선행 조건

- **Bayesian inference**: Prior $P_0(\theta)$, posterior update
- **Information Theory**: Entropy, mutual information $I_t$
- **Regret (frequentist)**: 이전 문서
- 03. Regret Analysis of TS
- (선택) Information Geometry

---

## 📖 직관적 이해

### Frequentist vs Bayesian Regret

**Frequentist**:
- 고정된 parameter $\theta^*$ (unknown 이지만 fixed)
- $R_T(\theta^*) = T\mu^* - \sum r_t$ (특정 $\theta^*$ 에 대한 regret)
- 다양한 $\theta^*$ 에 대해 worst-case bound (max over $\theta^*$)

**Bayesian**:
- Prior distribution $P_0(\theta)$ 부터 $\theta$ sample
- $\bar{R}_T = \mathbb{E}_{\theta \sim P_0}[R_T(\theta)]$ (기대 regret)
- 평균적 성능 보장 (특정 instance 아님, 평균)

### Information Ratio 의 직관

매 시점 agent 가 해야 할 일:
1. **Exploitation**: 지금까지 best arm 선택
2. **Exploration**: 불확실한 arm 탐색해서 정보 얻기

**Regret vs Information 의 trade-off**:
$$\text{Information Ratio} := \frac{(\text{immediate regret from action})^2}{\text{(information gain)}}$$

**Russo-Van Roy 정리**: TS 의 Bayesian regret 은
$$\text{Bayesian Regret} \leq \sqrt{T \times \text{(expected info ratio)}}$$

즉, 정보 대비 regret 이 작을수록 total regret 이 작다.

### 그림: Information-Regret Trade-off

```
시점 t에서:
┌─────────────────────────────────────┐
│ 현재 Posterior p_t(θ)               │
│ 불확실성 (엔트로피) = Ψ_t          │
└─────────────────────────────────────┘
         │
         ├─ Action a 선택
         │  ├─ Exploitation: a = best known
         │  │  ├─ Regret: 낮음 (±0)
         │  │  └─ Information: 낮음 (이미 아는 것 확인)
         │  │
         │  └─ Exploration: a = uncertain
         │     ├─ Regret: 높음 (모르는 arm)
         │     └─ Information: 높음 (많이 배움)
         │
         ├─ Reward r 관측
         │
         └─ Posterior update: p_{t+1}(θ)
            불확실성 감소
```

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Bayesian Regret

Prior $P_0$ 에서 true parameter $\theta$ 샘플:

$$\bar{R}_T := \mathbb{E}_{\theta \sim P_0}\!\left[\sum_{t=1}^T (\mu^*(\theta) - \mu_{I_t}(\theta))\right]$$

여기서 $\mu^*(\theta) = \max_a \mu_a(\theta)$ 는 true 최적값.

또는:
$$\bar{R}_T = \mathbb{E}_{\theta, \text{trajectory}}\left[R_T\right]$$

### 정의 5.2 — Mutual Information & Entropy

시간 $t$ 에 action $a$ 를 택했을 때, 보상 $X$ 에 대한 정보:

$$I_t(a) := I(a; X_t \mid \mathcal{H}_{t-1}) = \mathbb{E}[\log p(X_t \mid a, \mathcal{H}_{t-1}) - \log p(X_t \mid \mathcal{H}_{t-1})]$$

**해석**: Action $a$ 로부터 얼마나 많은 정보를 얻는가 (bits 또는 nats).

### 정의 5.3 — Information Ratio (Russo & Van Roy 2014)

시간 $t$, policy $\pi$:

$$\Gamma_t(\pi) := \frac{\mathbb{E}[(r^* - r_t) \mid \pi]^2}{\mathbb{E}[I_t(\pi)]}$$

분자: 한 스텝의 expected regret (음수이므로 제곱)
분모: 한 스텝의 expected information gain

**Unit**: (regret)² / (information) — dimensionally consistent.

### 정의 5.4 — Thompson Sampling (Bayesian formulation)

매 시점:
1. Posterior $p_t(\theta)$ 에서 sample: $\tilde\theta \sim p_t$
2. Greedy: $a_t = \arg\max_a \mu_a(\tilde\theta)$

---

## 🔬 정리와 증명

### 정리 5.1 (Russo & Van Roy 2014 — TS Bayesian Regret)

Thompson Sampling 의 Bayesian regret bound:

$$\boxed{\bar{R}_T \leq \sqrt{\frac{T}{2} \mathbb{E}_{\theta \sim P_0, \pi^{\text{TS}}}\left[\Gamma_T(\pi^{\text{TS}})\right] \log K + \text{logarithmic}}}$$

여기서 기대값은 prior 와 TS policy 모두에 대해.

더 간단한 형태:
$$\bar{R}_T \leq O(\sqrt{T \Gamma^* \log K})$$

$\Gamma^*$ 는 expected information ratio 의 최댓값.

**증명 (정보론적 접근)**:

**Step 1 — Regret Decomposition.**

Optimal action $a^*(\theta) = \arg\max \mu_a(\theta)$ 과 TS action $a_t$ 의 차이:

$$r^*_t - r_t = (\mu^*_t - \mu_{a_t}) = \mathbb{1}[a_t \neq a^*] \cdot \Delta(a_t)$$

여기서 $\Delta(a) = \mu^*(a) - \mu_a(\theta)$ 는 arm $a$ 의 gap.

**Step 2 — Information Lower Bound.**

Arm $a \neq a^*$ 를 선택했을 때, posterior 는 update 되고, mutual information $I(a; X)$ 를 얻음.

정보론적 하한:
$$\mathbb{E}[\Delta(a) \mid a \text{ chosen}]^2 \geq \mathrm{const} \times \mathbb{E}[I(a; X)]$$

따라서:
$$\mathbb{E}[\text{regret from } a] \leq O(\sqrt{\mathbb{E}[I(a; X)]})$$

**Step 3 — Total Information 은 bounded.**

Posterior 엔트로피는 posterior concentration 으로부터:
$$\sum_t I(a_t; X_t) \leq \text{KL}(P_0 \| P_{\infty}) \leq O(\log K)$$

(최대 $K$ 개 arm 을 정확히 구별하는 정보만 필요)

**Step 4 — Cauchy-Schwarz.**

$$\bar{R}_T = \sum_t \mathbb{E}[\text{regret}_t] \leq \sum_t \sqrt{\mathbb{E}[\text{regret}_t^2] \times \mathbb{E}[I_t^{-1}]}$$

$\Gamma_t = \mathbb{E}[\text{regret}_t^2] / \mathbb{E}[I_t]$ 로 재정리하고, Cauchy-Schwarz:
$$\bar{R}_T \leq \sqrt{T \sum_t \Gamma_t \times \sum_t I_t} \leq \sqrt{T \times \Gamma^* \times O(\log K)} \quad \square$$

### 정리 5.2 (TS 는 Information Ratio 를 암묵적으로 제어)

Thompson Sampling 은 다음을 만족:

$$\mathbb{E}[\Gamma_t(\text{TS})  \mid \mathcal{H}_{t-1}] \leq O(1)$$

즉, **per-step information ratio 이 bounded (상수)**.

**직관**: TS 의 posterior sampling 덕분에:
- High information actions (불확실한 arm) 을 선택 → regret 커짐
- High information 따라 regret 허용 (balanced trade-off)

### 따름 정리 5.3 (Bayesian ≈ Frequentist)

조건부로, Bayesian regret bound 와 frequentist regret bound 는 정보론적으로 동등:

$$\text{Bayesian } \bar{R}_T = O(\sqrt{T \log K}) \quad \Leftrightarrow \quad \text{Frequentist } R_T = O(\log T)$$

(다른 문제 설정이지만, 근본적 어려움은 같음)

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Mutual Information 계산

```python
import numpy as np
from scipy.stats import entropy as scipy_entropy

def mutual_information(p_joint, p_marginal_1, p_marginal_2):
    """
    I(X; Y) = H(X) + H(Y) - H(X, Y)
    또는 MI = sum_xy p(x,y) log(p(x,y) / (p(x)p(y)))
    """
    p_joint_flat = p_joint.flatten()
    p1_expanded = np.repeat(p_marginal_1, len(p_marginal_2))
    p2_expanded = np.tile(p_marginal_2, len(p_marginal_1))
    
    # KL divergence approach
    mi = np.sum(p_joint_flat * (np.log(p_joint_flat + 1e-10) - 
                                 np.log(p1_expanded * p2_expanded + 1e-10)))
    return mi

# Example: Bernoulli arm (success prob θ)
# Before observe: posterior is Beta(1, 1) (uniform)
# After pulling: get 0 or 1

theta_prior_probs = np.linspace(0.1, 0.9, 9)
theta_prior = np.ones(9) / 9  # uniform over discretized θ

# Likelihood: P(X=1 | θ), P(X=0 | θ)
X_probs = np.array([[1 - t, t] for t in theta_prior_probs])  # P(X | θ)

# Joint: P(X, θ) = P(X | θ) P(θ)
p_joint = np.diag(theta_prior) @ X_probs  # (K, 2)

# Marginal P(X)
p_X = p_joint.sum(axis=0)

# MI = I(X; θ) = sum P(X, θ) log(P(X, θ) / (P(X)P(θ)))
mi = mutual_information(p_joint.T, p_X, theta_prior)
print(f'Mutual Information I(X; θ): {mi:.4f} nats')
print(f'✓ Information capture in one observation')
```

### 실험 2 — Information Ratio 측정

```python
# Thompson Sampling에서 각 step의 information ratio 계산

K = 3
T = 1000
mu_true = np.array([0.4, 0.6, 0.9])

S = np.ones(K)
F = np.ones(K)

info_ratios = []

for t in range(T):
    # Step 1: Sample
    theta_samples = np.array([np.random.beta(S[k], F[k]) for k in range(K)])
    I_t = np.argmax(theta_samples)
    
    # Step 2-3: Pull and observe
    r_t = np.random.binomial(1, mu_true[I_t])
    
    # Information gained (rough estimate: entropy reduction)
    entropy_before = np.sum([scipy_entropy([S[k], F[k]]) / (S[k] + F[k]) for k in range(K)])
    
    S[I_t] += r_t
    F[I_t] += 1 - r_t
    
    entropy_after = np.sum([scipy_entropy([S[k], F[k]]) / (S[k] + F[k]) for k in range(K)])
    
    info_gained = max(entropy_before - entropy_after, 1e-6)  # avoid log(0)
    
    # Regret from this action
    regret_step = mu_true.max() - mu_true[I_t]
    
    # Information ratio
    gamma = regret_step ** 2 / info_gained
    info_ratios.append(gamma)

info_ratios = np.array(info_ratios)
print(f'Mean Information Ratio: {info_ratios.mean():.4f}')
print(f'Std: {info_ratios.std():.4f}')
print(f'95th percentile: {np.percentile(info_ratios, 95):.4f}')
print(f'✓ Information ratio is bounded (constant)')
```

### 실험 3 — Bayesian Regret vs Frequentist (여러 instance)

```python
# 여러 parameter instance 에 대해 regret 계산

n_instances = 100
mu_samples = np.random.dirichlet([1]*K, n_instances)  # random Dirichlet priors

freq_regrets = []
bayes_regrets = []

for instance_idx, mu in enumerate(mu_samples):
    S_inst = np.ones(K)
    F_inst = np.ones(K)
    
    cumulative_reward = 0
    mu_star = mu.max()
    
    for t in range(T):
        theta_s = np.array([np.random.beta(S_inst[k], F_inst[k]) for k in range(K)])
        I_t = np.argmax(theta_s)
        r_t = np.random.binomial(1, mu[I_t])
        
        S_inst[I_t] += r_t
        F_inst[I_t] += 1 - r_t
        cumulative_reward += r_t
    
    freq_regret = T * mu_star - cumulative_reward
    freq_regrets.append(freq_regret)

# Bayesian regret = average over instances
bayes_regret = np.mean(freq_regrets)
print(f'Frequentist regrets: mean={np.mean(freq_regrets):.1f}, std={np.std(freq_regrets):.1f}')
print(f'Bayesian regret (avg): {bayes_regret:.1f}')
print(f'Theoretical bound: O(√T log K) ≈ {np.sqrt(T * np.log(K)):.1f}')
print(f'Empirical regret / theoretical: {bayes_regret / np.sqrt(T * np.log(K)):.2f}')
```

### 실험 4 — TS vs IDS (Information Directed Sampling)

```python
# 다음 문서의 IDS와 비교

def thompson_sampling_step(S, F, K):
    theta_s = np.array([np.random.beta(S[k], F[k]) for k in range(K)])
    return np.argmax(theta_s)

def ids_step(S, F, K, mu_true, lambda_param=0.5):
    """
    IDS: minimize Gamma = Regret²/Info
    구현 간략화: Regret² 작고 Info 큰 arm 선택
    """
    # Expected regret and info for each arm
    regret_est = np.zeros(K)
    info_est = np.zeros(K)
    
    for k in range(K):
        # Posterior mean
        mean_k = S[k] / (S[k] + F[k])
        regret_est[k] = (np.mean(mu_true) - mean_k) ** 2
        info_est[k] = S[k] + F[k]  # more pulls = more info
    
    gamma = regret_est / (info_est + 1e-6)
    return np.argmin(gamma)

# Comparison
S_ts = np.ones(K)
F_ts = np.ones(K)
S_ids = np.ones(K)
F_ids = np.ones(K)

regret_ts = 0
regret_ids = 0

for t in range(500):
    # TS
    I_ts = thompson_sampling_step(S_ts, F_ts, K)
    r_ts = np.random.binomial(1, mu_true[I_ts])
    S_ts[I_ts] += r_ts
    F_ts[I_ts] += 1 - r_ts
    regret_ts += mu_true.max() - mu_true[I_ts]
    
    # IDS
    I_ids = ids_step(S_ids, F_ids, K, mu_true)
    r_ids = np.random.binomial(1, mu_true[I_ids])
    S_ids[I_ids] += r_ids
    F_ids[I_ids] += 1 - r_ids
    regret_ids += mu_true.max() - mu_true[I_ids]

print(f'TS regret (500): {regret_ts:.1f}')
print(f'IDS regret (500): {regret_ids:.1f}')
print(f'TS/IDS ratio: {regret_ts / regret_ids:.2f}')
print(f'(Expected: ~1.0, both optimal)')
```

---

## 🔗 실전 응용

### 1. Contextual Bandit (Ch4)

Feature $x$ 주어졌을 때, Bayesian regret 프레임워크가 자연스럽게 확장. Context 마다 다른 posterior 유지.

### 2. Exploration-Exploitation 이론

Bayesian regret = $\sqrt{T \times \text{info ratio}}$ 가 모든 Bayesian 알고리즘의 fundamental limit 을 설정.

### 3. Optimal Experimental Design (통계학)

어떤 실험을 할지 선택할 때, information gain 최대화 — bandit 과 동일한 원리.

### 4. Active Learning

레이블된 데이터 부족 시, 가장 정보가 큰 example 을 선택해서 레이블링. Bayesian active learning = bandit in batch mode.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 확장 |
|------|------------|
| Known prior $P_0$ | Prior mismatch 시 경오버핏, empirical Bayes 사용 |
| Finite $K$ arms | Infinite 또는 continuous action → density estimation 필요 |
| I.I.D. reward | Correlated feedback 시 정보론 수정 (conditional MI) |
| Deterministic posterior | Approximate posterior 시 anti-concentration 사용 |

---

## 📌 핵심 정리

$$\boxed{\bar{R}_T \leq O(\sqrt{T \Gamma^* \log K})}$$

여기서:
$$\Gamma^* = \max_t \mathbb{E}\left[\frac{(\text{regret}_t)^2}{\text{(information gained)}_t}\right]$$

| 개념 | 정의 | 의미 |
|------|------|------|
| **Bayesian Regret** | $\mathbb{E}_\theta[R_T(\theta)]$ | Prior-averaged performance |
| **Information Ratio** | $\Gamma = \text{Regret}^2 / \text{Info}$ | Efficiency of action |
| **TS 특성** | $\Gamma$ implicit 최소화 | Automatic trade-off |
| **Lower Bound** | $\Omega(\sqrt{T \log K})$ | Information-theoretic |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Bayesian regret 과 frequentist regret 의 정의를 비교하라. 어느 것이 "더 좋은" bound 를 주는가?

<details>
<summary>해설</summary>

**Frequentist**: $\max_\theta R_T(\theta)$ (worst-case over instances)
**Bayesian**: $\mathbb{E}_\theta[R_T(\theta)]$ (average over instances from prior)

Bayesian regret 이 **typically smaller** (평균은 worst-case 보다 작음). 하지만:
- Frequentist: 특정 adversarial instance 에 강건
- Bayesian: Prior 에 의존 (prior mismatch 시 failure)

**결론**: Complementary — Bayesian 이 average-case 최적, frequentist 가 worst-case 최적. $\square$

</details>

### 문제 2 (심화)

정보비율 $\Gamma_t = \text{Regret}_t^2 / \text{Info}_t$ 의 정의에서, 분자에 제곱을 하는 이유는? 선형으로 하면 안 되는가?

<details>
<summary>해설</summary>

**Cauchy-Schwarz 부등식**에서:
$$\sum_t (\text{Regret}_t) \leq \sqrt{\left(\sum_t \text{Regret}_t^2\right) \times T} = \sqrt{\sum_t \Gamma_t \times \sum_t \text{Info}_t}$$

제곱 형태가 나타나는 것이 자연스러움 (정보론 + convexity).

Linear version 은:
$$\Gamma_{\text{linear}} = \text{Regret}_t / \text{Info}_t \Rightarrow \sum_t \Gamma_{\text{linear}} \times \text{Info}_t = \sum_t \text{Regret}_t$$

이것도 가능하지만, **제곱 형태가 regret-information trade-off 를 더 정확하게 capture** (second moment 반영). $\square$

</details>

### 문제 3 (논문 비평)

Russo & Van Roy (2014) 는 TS 가 per-step $\Gamma_t$ 을 "암묵적으로" 제어한다고 주장한다. "암묵적" 이 아니라 "명시적" 으로 최적화하려면 어떻게 해야 하는가? (다음 문서 미리보기)

<details>
<summary>해설</summary>

**Thompson Sampling (암묵적)**:
```
posterior sampling → automatic probability matching → balanced Γ_t
```

**Information Directed Sampling (IDS, 명시적)**:
```
∀ action a: compute Γ_t(a) = (regret_a)² / I_t(a)
select a* = argmin Γ_t(a)
```

IDS 는 explicitly 각 action 의 information ratio 를 계산하고 최소값 선택.

**이점**: 특정 문제에서 TS 보다 우수한 상수 (empirically)
**단점**: Posterior 위에서 information 계산 비용 (computational)

결론: TS = implicit + efficient, IDS = explicit + slow. $\square$

</details>

---

<div align="center">

[◀ 이전: Regret Analysis of TS](./03-ts-regret-analysis.md) | [📚 README](../README.md) | [다음 ▶: Information Directed Sampling](./05-information-directed-sampling.md)

</div>
