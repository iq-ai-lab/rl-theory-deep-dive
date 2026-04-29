# 02. Linear Bandit 모델

## 🎯 핵심 질문

- Linear reward model $\mu(x, a) = \langle\phi(x, a), \theta^*\rangle$ 는 어떻게 parameterize 되는가?
- Feature map $\phi: \mathcal{X} \times \mathcal{A} \to \mathbb{R}^d$ 가 known 이면, unknown parameter 는 $\theta^* \in \mathbb{R}^d$ 하나뿐인가?
- 왜 $d$ 가 작으면 action space 가 무한해도 학습이 가능한가?
- Linear bandit 과 MAB 의 관계는? Tabular contextual bandit 과의 관계는?

---

## 🔍 왜 Linear Model 이 Contextual Bandit 의 핵심인가

**Full contextual bandit** 에서 context space 가 무한하면 ($|\mathcal{X}| = \infty$), 각 context 마다 별도로 학습할 수 없습니다. 예를 들어:

- **2D continuous context** ($\mathbb{R}^2$) + **K arm** → $(x, a)$ pair 는 무한히 많음
- 일반적인 MAB-per-context 방식은 data 부족

**해결**: **함수 근사** (function approximation). 가장 단순하고 분석 가능한 경우가 **선형성**:

$$\mu(x, a) = \langle\phi(x, a), \theta^*\rangle$$

단 $K$ 개 parameter (arm 별) → $d$ 개 parameter (shared feature basis) 로 축소. 이 $d$ 는 보통 feature dimension 으로 $K \ll d$ 가능.

---

## 📐 수학적 선행 조건

- **Contextual Bandit Framework**: context, action, reward 정의
- **선형대수**: vector norm, matrix inversion, Gram matrix
- **확률론**: Gaussian, concentration inequality
- **최적화**: least squares, regularized regression

---

## 📖 직관적 이해

### Linear Parameterization 의 의미

```
Context x, Arm a
     ↓
Feature extraction: φ(x, a) ∈ ℝ^d
     ↓
Linear combination: <φ, θ> = θ^T φ
     ↓
Mean reward μ(x, a)
```

**핵심**: $\theta^*$ 는 **모든 arm 에 공유**됩니다. 따라서:
- **Exploration on one arm** → 다른 arm 의 reward 에 대한 정보도 획득 (transfer learning 효과)
- Arm 이 무한해도 parameter 는 $d$ 개 (일반적으로 훨씬 작음)

### 간단한 예제

**2-arm, 2D context:**
- Context: $x = (x_1, x_2) \in [0, 1]^2$
- Feature: $\phi(x, a) = [x_1, x_2, \mathbb{1}(a=1)] \in \mathbb{R}^3$
  - 처음 두 성분: context feature
  - 마지막: arm-specific offset
- Parameter: $\theta^* = [\theta_1^*, \theta_2^*, \theta_3^*] \in \mathbb{R}^3$
- Reward: $\mu(x, 1) = \langle\phi(x, 1), \theta^*\rangle = \theta_1^* x_1 + \theta_2^* x_2 + \theta_3^*$

**arm 1 의 feedback** → 모든 component $\theta^*$ 를 update 가능!

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Linear Bandit Problem

$(T, d, K, L, \sigma^2)$ 로 parameterize:

$$\text{LinearBandit} = (\phi, \theta^*, \sigma^2)$$

- **Feature map**: $\phi: \mathcal{X} \times \mathcal{A} \to \mathbb{R}^d$, known, bounded $\|\phi(x, a)\|_2 \leq L$
- **True parameter**: $\theta^* \in \mathbb{R}^d$, $\|\theta^*\|_2 \leq S$
- **Reward**: $r_t = \langle\phi_t, \theta^*\rangle + \eta_t$, $\eta_t$ sub-Gaussian with parameter $\sigma^2$

### 정의 1.2 — Learning Protocol

시간 $t = 1, \ldots, T$:
1. Observe context $x_t$ (또는 arm feature set)
2. Choose arm $a_t$ based on history
3. Observe reward $r_t = \langle\phi(x_t, a_t), \theta^*\rangle + \eta_t$

### 정의 1.3 — Action Selection

**두 방식**:

**(a) Contextual**: action $a \in \mathcal{A}$ 는 context $x$ 에 따라 다름
- Feature: $\phi(x, a)$ 는 context 와 action 둘 다의 함수
- 예: user profile + article ID → feature vector

**(b) Non-contextual** (pure linear bandit):
- Action: $a_1, \ldots, a_K$ 는 고정 set of arms
- Feature: $\phi(a) \in \mathbb{R}^d$ (arm 만의 함수, context 없음)
- Context 는 environment 에서 제공되지 않음

이 문서에서는 (b) focus (비교적 단순). Context + arm 결합은 (a).

### 정의 1.4 — Regret (Contextual 일 때)

$$R_T := \mathbb{E}\left[\sum_{t=1}^T \left( \max_a \langle\phi_a, \theta^*\rangle - \langle\phi_{a_t}, \theta^*\rangle \right)\right]$$

where $\phi_a := \phi(x_t, a)$ (일시적 표기).

---

## 🔬 정리와 증명

### 정리 1.1 (Linear Bandit ⊃ MAB)

$K$-armed MAB 는 linear bandit 의 특수 경우 ($d = K$, $\phi(a) = e_a$):

$$\phi(a) = e_a := (0, \ldots, 0, 1, 0, \ldots, 0) \in \mathbb{R}^K$$

(a-번째 position 만 1)

**증명**: 이 경우 $\langle\phi(a), \theta^*\rangle = \theta^*_a$ → MAB 의 arm-dependent mean. $\square$

### 정리 1.2 (Least Squares 추정의 자연성)

$T$ step 후 arm $a$ 를 $n_a$ 번 뽑았을 때, least squares estimate:

$$\hat\theta = (V_T)^{-1} \sum_{t=1}^T \phi_t r_t$$

where $V_T = \sum_{t=1}^T \phi_t \phi_t^\top$ (Gram matrix).

**증명**: $\theta^*$ 를 estimate 하는 문제 $\min_\theta \sum_t (r_t - \langle\phi_t, \theta\rangle)^2$ 의 정규방정식:

$$2 \sum_t \phi_t (\langle\phi_t, \theta\rangle - r_t) = 0 \Rightarrow V_T \theta = \sum_t \phi_t r_t \Rightarrow \theta = V_T^{-1} \sum_t \phi_t r_t \quad \square$$

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Linear bandit 기본 설정 (d=3, K=4)

```python
import numpy as np
from numpy.linalg import norm, inv

d = 3
K = 4
T = 200
sigma = 0.1

np.random.seed(0)

# True parameter
theta_true = np.array([1.0, -0.5, 0.3])

# Feature matrix: K arms, each feature vector in R^d
phi = np.random.randn(K, d)
phi = phi / norm(phi, axis=1, keepdims=True)  # normalize

# True mean rewards per arm
mu_true = phi @ theta_true
print(f"True arm means: {mu_true}")
print(f"Optimal arm: {np.argmax(mu_true)}")

# Simulate bandit: random arm selection
chosen_arms = np.random.randint(0, K, T)
rewards = np.array([
    phi[a] @ theta_true + np.random.randn() * sigma 
    for a in chosen_arms
])

# Least squares estimate
V_T = phi[chosen_arms].T @ phi[chosen_arms]  # Gram matrix
sum_phi_r = phi[chosen_arms].T @ rewards

theta_hat = inv(V_T + 1e-6 * np.eye(d)) @ sum_phi_r

print(f"\nTrue theta:      {theta_true}")
print(f"Estimated theta: {theta_hat}")
print(f"Estimation error: {norm(theta_hat - theta_true):.4f}")
```

### 실험 2 — Exploration vs Exploitation 효과

```python
# 두 전략: uniform random vs "smart" (oracle knowledge)

def linear_bandit_sim(strategy, T=200):
    """
    strategy: 'uniform' or 'oracle'
    """
    rewards_hist = []
    regret_hist = []
    
    V_t = np.eye(d) * 1e-2  # Regularization
    sum_phi_r = np.zeros(d)
    
    for t in range(T):
        if strategy == 'uniform':
            a_t = np.random.randint(0, K)
        elif strategy == 'oracle':
            # Oracle: θ^* 알 때 최적 arm
            a_t = np.argmax(phi @ theta_true)
        else:
            raise ValueError()
        
        # Reward
        r_t = phi[a_t] @ theta_true + np.random.randn() * sigma
        rewards_hist.append(r_t)
        
        # Regret
        optimal_r = np.max(phi @ theta_true)
        regret_hist.append(optimal_r - r_t)
        
        # Update
        V_t += np.outer(phi[a_t], phi[a_t])
        sum_phi_r += phi[a_t] * r_t
    
    return np.cumsum(regret_hist)

regret_uniform = linear_bandit_sim('uniform')
regret_oracle = linear_bandit_sim('oracle')

import matplotlib.pyplot as plt
plt.figure(figsize=(10, 5))
plt.plot(regret_uniform, label='Uniform exploration')
plt.plot(regret_oracle, label='Oracle (known θ*)')
plt.xlabel('Time step t')
plt.ylabel('Cumulative regret')
plt.legend()
plt.title('Linear Bandit: Uniform vs Oracle')
plt.grid(True, alpha=0.3)
plt.savefig('/tmp/linear_bandit_regret.png', dpi=100, bbox_inches='tight')
plt.close()
```

### 실험 3 — Feature dimension effect (d 변화)

```python
# d 가 커질수록 parameter space 커지고, exploration 필요 증가

dims = [2, 4, 8]
results = {}

for d_test in dims:
    theta_true_d = np.random.randn(d_test) / np.sqrt(d_test)
    phi_d = np.random.randn(K, d_test)
    phi_d = phi_d / norm(phi_d, axis=1, keepdims=True)
    
    chosen = np.random.randint(0, K, T)
    rews = np.array([
        phi_d[a] @ theta_true_d + np.random.randn() * sigma
        for a in chosen
    ])
    
    V_d = phi_d[chosen].T @ phi_d[chosen]
    sum_phi_r_d = phi_d[chosen].T @ rews
    theta_hat_d = inv(V_d + 1e-6 * np.eye(d_test)) @ sum_phi_r_d
    
    error = norm(theta_hat_d - theta_true_d)
    results[d_test] = error

print('Estimation error vs dimension:')
for d_test, error in results.items():
    print(f'  d={d_test}: error={error:.4f}')
```

### 실험 4 — Regularization 필요성 (λI 추가)

```python
# V_T = λI + Σ φ_t φ_t^T (ridge regression)

lambdas = [0, 1e-3, 1e-2, 1e-1]
errors_by_lambda = {}

for lam in lambdas:
    V_reg = np.eye(d) * lam + phi[chosen_arms].T @ phi[chosen_arms]
    theta_hat_reg = inv(V_reg) @ sum_phi_r
    error = norm(theta_hat_reg - theta_true)
    errors_by_lambda[lam] = error
    print(f'λ={lam}: error={error:.4f}')

# λ 가 너무 크면 bias, 너무 작으면 numerical instability
print('\nOptimal λ trade-off: around 1e-2 for this setting')
```

---

## 🔗 실전 응용

### 1. **Feature Engineering in Recommendations**

Context $x$ (user) + arm $a$ (item) → combined feature $\phi(x, a)$:
- User embeddings, item embeddings, interaction terms
- Result: $d \ll K$ (million items but few hundred features)

### 2. **Contextual Price Optimization**

Context: customer segment, time
Action: price tier
Feature: segment × price interaction

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| $\phi$ 는 known, fixed | Feature learning (non-linear): 별도 학습 필요 |
| Linear reward: $\mu(x,a) = \langle\phi, \theta\rangle$ | Non-linear: kernel method, NN (Ch5+) |
| Bounded feature $\|\phi\| \leq L$ | Infinite-dimensional feature space (RKHS) |
| Sub-Gaussian noise | Heavy-tailed, adversarial reward |

---

## 📌 핵심 정리

**Linear Bandit** parameterization:

$$\mu(x, a) = \langle\phi(x, a), \theta^*\rangle, \quad \phi \in \mathbb{R}^d, \quad \theta^* \in \mathbb{R}^d$$

| 성질 | 의미 |
|------|------|
| $d$ dimension | Parameter 수, 보통 $K \gg d$ (arm 수 > feature 차원) |
| Least squares | $\hat\theta = V_T^{-1} \sum \phi_t r_t$, $V_T = \sum \phi_t \phi_t^\top$ |
| **Generalization** | 한 arm의 data → 모든 arm 의 estimate improve (transfer) |
| **MAB** (특수 경우) | $d=K$, $\phi(a)=e_a$, tabular arm features |

---


$$\boxed{\,\mu(x, a) = \langle\phi(x, a),\, \theta^*\rangle,\quad \theta^* \in \mathbb{R}^d\,}$$

Action 수 $K$ 무한대도 가능 — feature dimension $d$ 만이 sample complexity 의 본질적 척도.

## 🤔 생각해볼 문제

### 문제 1 (기초)

$K=2$ arm, $d=2$ dimension, $\phi(1)=[1,0]$, $\phi(2)=[0,1]$ 일 때, linear bandit 이 MAB 와 동일한가?

<details>
<summary>해설</summary>

**YES.** 이 경우:
- $\mu(1) = \langle[1,0], [\theta_1^*, \theta_2^*]\rangle = \theta_1^*$
- $\mu(2) = \langle[0,1], [\theta_1^*, \theta_2^*]\rangle = \theta_2^*$

Arm 이 완전히 orthogonal feature → arm 1 의 data 는 arm 2 에 정보 주지 않음 = tabular MAB. $\square$

</details>

### 문제 2 (심화)

Feature $\phi$ 가 deterministic 이 아니라 random (learned from context) 이면? Model mismatch 를 어떻게 처리하는가?

<details>
<summary>해설</summary>

**Feature learning phase** 필요:
1. 초기: uniform exploration → context-feature relationship learn
2. 후기: linear bandit (learned $\phi$)

Regret bound 가 복잡해짐. Recent work (Lattimore & Li 2020+) 에서 non-parametric feature learning + linear bandit 을 함께 분석.

</details>

### 문제 3 (논문 비평)

Abbasi-Yadkori et al. (2011) 의 linear bandit 은 왜 $d$ dimension 에만 의존하고, arm count $K$ 에는 의존하지 않는가? 이것이 무한 action space 학습을 가능하게 하는가?

<details>
<summary>해설</summary>

**핵심**: Regret bound $\tilde O(d\sqrt T)$ 는 **$K$ 에 무관** (arm 이 아무리 많아도 O(1) 배수).

**이유**: 
- $V_T = \sum_t \phi_t \phi_t^\top$ 는 $d \times d$ matrix, arm count 와 무관
- Concentration 은 feature norm $\|\phi\| \leq L$ 만 의존
- Action set 이 무한해도, feature dimension $d$ 만 제어

**대가**: Feature space 가 문제 구조를 잘 capture 해야 함 (feature engineering 의존도 높음). $\square$

</details>

---

<div align="center">

[◀ 이전: Contextual Bandit Framework](./01-contextual-bandit-framework.md) | [📚 README](../README.md) | [다음 ▶: OFUL / LinUCB](./03-oful-linucb.md)

</div>
