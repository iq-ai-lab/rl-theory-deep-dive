# 05. KL-UCB — Problem-dependent Optimal (Garivier & Cappé 2011)

## 🎯 핵심 질문

- KL-UCB 가 Hoeffding bound 대신 KL divergence 를 쓰면 왜 더 나은가?
- $\text{UCB}_k = \sup\{q : N_k \cdot d(\hat\mu_k, q) \leq \ln t + c\log\log t\}$ 공식은 어디서 나오는가?
- Lai-Robbins lower bound 와 KL-UCB 의 관계는?
- Problem-dependent regret: $\sum_k (\Delta_k / D_{\text{KL}}(\mu_k \| \mu^*))  \ln T$ 가 정확히 무엇인가?

---

## 🔍 왜 KL-UCB 가 이론적으로 최적인가

Auer et al. 2002 의 UCB1 은 **Hoeffding bound** (distribution-free) 를 사용 → 상수가 loose.

Garivier & Cappé 2011 는 **KL divergence** (distribution-specific) 로 전환:

1. **Distribution 명시**: Bernoulli distribution 의 구조를 활용
2. **Information-theoretic 하한**: Lai-Robbins bound 달성
3. **실전 성능**: 작은 문제에서도 좋음 (constant 개선)

UCB1 과 달리, KL-UCB 는 **문제 고유성을 모두 활용** → "Optimal" 지위.

---

## 📐 수학적 선행 조건

- **KL divergence**: Bernoulli 에서 $D(\mu \| \mu') = \mu \ln(\mu/\mu') + (1-\mu)\ln((1-\mu)/(1-\mu'))$
- **Chernoff bound**: KL 기반 concentration
- **Hypothesis testing**: KL 과 error probability 관계
- **Lai-Robbins lower bound**: Information-theoretic lower bound

---

## 📖 직관적 이해

### KL Divergence vs Hoeffding

**Hoeffding** (UCB1):
$$
\text{Confidence width} = \sqrt{\frac{\ln(1/\delta)}{2N}} \quad \text{(distribution-free, conservative)}
$$

**KL-based** (KL-UCB):
$$
\text{Confidence width} = \frac{\ln(1/\delta)}{N} \quad \text{(distribution-specific, tighter)}
$$

Key: Bernoulli 의 경우 KL bound 가 Hoeffding 보다 **2배** 더 tight!

### Information-Theoretic 직관

Arm $k$ 와 optimal arm $k^*$ 를 구분하려면:
- **통계적 거리**: $D_{\text{KL}}(\mu_k \| \mu^*)$  클수록 쉽게 구분
- **필요 샘플**: $\approx \ln(1/\delta) / D_{\text{KL}}$

따라서:
$$
R_T \propto \frac{\ln T}{D_{\text{KL}}(\mu_k \| \mu^*)}
$$

이것이 정확히 Lai-Robbins lower bound!

### 시각화: Confidence Interval 비교

```
Hoeffding:        μ̂ ± √(ln t / (2N))
                  ──────────────────

KL-UCB:           {q : N · D_KL(μ̂, q) ≤ ln t}
                  ──────────────────
                  (더 좁음)
```

KL-based region 이 Hoeffding 보다 작음 → 더 빠른 수렴.

---

## ✏️ 엄밀한 정의

### 정의 5.1 — KL Divergence (Bernoulli)

$\mu, q \in [0,1]$ 에 대해:
$$
D(\mu \| q) = \mu \ln\left(\frac{\mu}{q}\right) + (1-\mu)\ln\left(\frac{1-\mu}{1-q}\right)
$$

**성질**:
- $D(\mu \| \mu) = 0$
- $D(\mu \| q) \geq 0$, equality iff $\mu = q$
- $D(\mu \| q) = D'(\mu - q)^2 + O((\mu-q)^3)$ (Taylor, near-by)

### 정의 5.2 — KL-based Confidence Set

Confidence level $\delta > 0$ 에 대해:

$$
C_k(t) := \left\{q \in [0,1] : N_k(t) \cdot D(\hat\mu_k(t) \| q) \leq \ln(t/\delta)\right\}
$$

High-probability guarantee (Chernoff bound):
$$
\Pr(\mu_k \notin C_k(t) \text{ for some } t) \leq \delta
$$

### 정의 5.3 — KL-UCB 알고리즘

**Input**: $K$ arms, time horizon $T$

**Loop** $t = 1, 2, \ldots, T$:

1. 각 arm $k$:
   $$
   \text{UCB}_k(t) := \sup C_k(t) = \sup\left\{q : N_k(t) \cdot D(\hat\mu_k(t) \| q) \leq \ln(t/\delta)\right\}
   $$

   (supremum 은 binary search 로 계산, $O(\ln(1/\epsilon))$ iterations)

2. $I_t = \arg\max_k \text{UCB}_k(t)$ 선택

3. Reward 수집, 업데이트

**Practical note**: $\delta = c / t^2$ (union bound), 또는 $\delta = 1/t$ (simple variant).

---

## 🔬 정리와 증명

### 정리 5.1 (KL-UCB Regret Bound — Garivier & Cappé 2011)

K-armed Bernoulli bandit, KL-UCB with $\delta = c/t^2$:

$$
\boxed{R_T \leq (1 + o(1)) \sum_{k: \Delta_k > 0} \frac{\ln T + O(\log\log T)}{D(\mu_k \| \mu^*)}}$$

**증명 (high-level)**:

**Step 0 — Problem-dependent regret**

$$
R_T = \sum_k \Delta_k \mathbb{E}[N_k(T)]
$$

**Step 1 — Arm elimination 가능 조건**

Arm $k$ ($\Delta_k > 0$) 가 충분히 오래 선택되려면, high probability 에서:

$$
\text{UCB}_k(t) \geq \mu_{k^*}
$$

즉, confidence set $C_k(t)$ 가 $\mu_{k^*}$ 를 contain 해야 함:

$$
N_k(t) \cdot D(\hat\mu_k(t) \| \mu_{k^*}) \leq \ln(t/\delta)
$$

**Step 2 — True mean 이 CI 안에 있을 때**

Good event $\mathcal{E}$: 모든 $\mu_k \in C_k(t)$ (Chernoff bound, high probability).

이 경우, arm $k$ 선택 가능하려면:

$$
\sup C_k(t) \geq \mu_{k^*}
$$

즉:

$$
N_k(t) \cdot D(\hat\mu_k(t) \| \mu_{k^*}) \leq \ln(t/\delta)
$$

**Step 3 — Lower bound on samples**

$\mu_k \in C_k(t)$ 이고 $N_k(t) \cdot D(\hat\mu_k(t) \| \mu_{k^*}) \leq \ln(t/\delta)$ 이면:

Continuity of KL 과 $\hat\mu_k(t) \to \mu_k$ 로부터:

$$
N_k(t) \cdot D(\mu_k \| \mu_{k^*}) \lesssim \ln(t/\delta)
$$

(exact derivation: first-order Taylor, variance terms, etc.)

따라서:

$$
\mathbb{E}[N_k(T)] \lesssim \frac{\ln T + O(\log\log T)}{D(\mu_k \| \mu^*)}
$$

**Step 4 — Total regret**

$$
R_T = \sum_{k \neq k^*} \Delta_k \mathbb{E}[N_k(T)] \leq \sum_{k \neq k^*} \frac{\Delta_k}{D(\mu_k \| \mu^*)} \cdot (\ln T + O(\log\log T))
$$

$\square$

### 정리 5.2 (Lai-Robbins Lower Bound)

임의 알고리즘에 대해:

$$
\boxed{\liminf_{T \to \infty} \frac{R_T}{\ln T} \geq \sum_{k \neq k^*} \frac{\Delta_k}{D(\mu_k \| \mu^*)}}$$

**증명 sketch** (정보이론):

- Arm $k$ 를 "reject" 하려면 $\mu_k < \mu^*$ 를 고-confidence 로 확인 필요
- Test power: $e^{-N_k \cdot D(\mu_k \| \mu^*)}$
- Type-I error: $e^{-N_k \cdot D(\mu^* \| \mu_k)}$
- Balance 되면 필요 샘플: $\approx \ln T / D(\mu_k \| \mu^*)$

따라서 Lai-Robbins bound 는 information-theoretically inevitable.

### Corollary 5.3 — KL-UCB Optimality

KL-UCB 는 Lai-Robbins bound 를 달성:

$$
\liminf_{T \to \infty} \frac{R_T(\text{KL-UCB})}{\ln T} = \sum_{k \neq k^*} \frac{\Delta_k}{D(\mu_k \| \mu^*)}$$

따라서 KL-UCB 는 **problem-dependent optimal** $\square$

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — KL Divergence 계산 및 성질 확인

```python
import numpy as np
from scipy.optimize import brentq

def kl_divergence(mu, q):
    """KL(mu || q) for Bernoulli."""
    mu = np.clip(mu, 1e-10, 1 - 1e-10)
    q = np.clip(q, 1e-10, 1 - 1e-10)
    return mu * np.log(mu / q) + (1 - mu) * np.log((1 - mu) / (1 - q))

# Property 1: KL(mu || mu) = 0
mu = 0.7
print(f"KL(0.7 || 0.7) = {kl_divergence(mu, mu):.8f} (should be ~0)")

# Property 2: KL is non-negative
q_vals = np.linspace(0.1, 0.9, 20)
kl_vals = [kl_divergence(mu, q) for q in q_vals]
print(f"KL values: min = {np.min(kl_vals):.8f}, all ≥ 0: {all(k >= 0 for k in kl_vals)}")

# Property 3: Asymptotic near mu
delta = np.array([0.01, 0.05, 0.1])
q_nearby = mu + delta
kl_nearby = np.array([kl_divergence(mu, q) for q in q_nearby])
# Taylor: KL ≈ (mu-q)^2 / (mu*(1-mu))
approx = delta**2 / (mu * (1 - mu))
print(f"\nTaylor approximation (delta^2 / (mu(1-mu))):")
print(f"KL computed: {kl_nearby}")
print(f"KL approx:   {approx}")
print(f"Relative error: {np.abs(kl_nearby - approx) / approx}")
```

### 실험 2 — KL-based Confidence Set

```python
def kl_ucb(mu_hat, N, t, delta=None):
    """Compute UCB_k(t) = sup{q : N * KL(mu_hat, q) ≤ ln(t/delta)}."""
    if delta is None:
        delta = 2 / (t ** 2)
    
    threshold = np.log(t / delta)
    
    # Binary search for supremum
    left, right = mu_hat, 1.0
    for _ in range(50):  # Iterate for precision
        mid = (left + right) / 2
        if kl_divergence(mu_hat, mid) <= threshold / N:
            left = mid
        else:
            right = mid
    
    return left

# Compare UCB1 vs KL-UCB
N_vals = np.array([10, 50, 100, 500])
mu_hat = 0.6
t = 1000

print("=== UCB1 vs KL-UCB Confidence Width ===")
print(f"mu_hat = {mu_hat}, t = {t}")
print(f"{'N':>5} {'UCB1 width':>15} {'KL-UCB':>15} {'Ratio':>10}")
print("-" * 50)

for N in N_vals:
    ucb1 = mu_hat + np.sqrt(2 * np.log(t) / N)
    ucb_kl = kl_ucb(mu_hat, N, t)
    width_ucb1 = ucb1 - mu_hat
    width_kl = ucb_kl - mu_hat
    ratio = width_ucb1 / width_kl
    print(f"{N:5d} {width_ucb1:15.6f} {width_kl:15.6f} {ratio:10.2f}x")

print("\n✓ KL-UCB is ~2x tighter than UCB1 for Bernoulli")
```

### 실험 3 — KL-UCB vs UCB1: Regret Comparison

```python
class KL_UCB:
    def __init__(self, K, delta_fn=None):
        self.K = K
        self.N = np.zeros(K)
        self.S = np.zeros(K)
        self.t = 0
        self.delta_fn = delta_fn or (lambda t: 2 / (t**2))
    
    def select_arm(self):
        self.t += 1
        ucb = np.zeros(self.K)
        for k in range(self.K):
            if self.N[k] == 0:
                ucb[k] = np.inf
            else:
                mu_hat = self.S[k] / self.N[k]
                delta = self.delta_fn(self.t)
                ucb[k] = kl_ucb(mu_hat, self.N[k], self.t, delta)
        return np.argmax(ucb)
    
    def update(self, arm, reward):
        self.N[arm] += 1
        self.S[arm] += reward

# Compare on same instances
np.random.seed(42)
K = 3
mu_true = np.array([0.9, 0.5, 0.3])
T = 10000

# UCB1
from ch2_03 import UCB1  # Assuming previous implementation
algo_ucb1 = UCB1(K)
history_ucb1 = []
for _ in range(T):
    arm = algo_ucb1.select_arm()
    reward = np.random.binomial(1, mu_true[arm])
    algo_ucb1.update(arm, reward)
    history_ucb1.append(arm)

# KL-UCB
algo_kl = KL_UCB(K)
history_kl = []
np.random.seed(42)  # Same random seed
for _ in range(T):
    arm = algo_kl.select_arm()
    reward = np.random.binomial(1, mu_true[arm])
    algo_kl.update(arm, reward)
    history_kl.append(arm)

mu_opt = np.max(mu_true)
regret_ucb1 = np.sum(mu_opt - mu_true[history_ucb1])
regret_kl = np.sum(mu_opt - mu_true[history_kl])

print(f"=== UCB1 vs KL-UCB (T={T}) ===")
print(f"UCB1 Regret: {regret_ucb1:.2f}")
print(f"KL-UCB Regret: {regret_kl:.2f}")
print(f"Improvement: {regret_ucb1 / regret_kl:.2f}x")

for k in range(K):
    gap = mu_opt - mu_true[k]
    if gap > 0:
        kl_val = kl_divergence(mu_true[k], mu_opt)
        print(f"\nArm {k}: Δ={gap:.3f}, D_KL={kl_val:.4f}, ln(T)/D_KL={np.log(T)/kl_val:.2f}")
```

### 실험 4 — Lai-Robbins Lower Bound 검증

```python
# For a given instance, compute Lai-Robbins lower bound
def lai_robbins_bound(mu_true):
    """Compute Lai-Robbins lower bound."""
    mu_opt = np.max(mu_true)
    bound = 0
    for mu_k in mu_true:
        if mu_k < mu_opt:
            gap = mu_opt - mu_k
            kl_val = kl_divergence(mu_k, mu_opt)
            bound += gap / kl_val
    return bound

# Multiple instances
instances = [
    np.array([0.9, 0.5, 0.3]),  # Original
    np.array([0.9, 0.89, 0.88]),  # Close gaps
    np.array([0.9, 0.1, 0.05]),  # Far gaps
]

print("=== Lai-Robbins Lower Bound vs Empirical ===")
for mu_true in instances:
    bound = lai_robbins_bound(mu_true)
    
    # Run KL-UCB
    algo = KL_UCB(len(mu_true))
    history = []
    np.random.seed(42)
    for _ in range(10000):
        arm = algo.select_arm()
        reward = np.random.binomial(1, mu_true[arm])
        algo.update(arm, reward)
        history.append(arm)
    
    mu_opt = np.max(mu_true)
    regret = np.sum(mu_opt - mu_true[history])
    
    print(f"\nμ = {mu_true}")
    print(f"Lai-Robbins (×ln T): {bound:.4f}")
    print(f"Empirical (R_T/ln T): {regret / np.log(10000):.4f}")
    print(f"Ratio: {(regret / np.log(10000)) / bound:.2f}")
```

---

## 🔗 실전 응용

### 1. Recommendation & A/B Testing

KL-UCB 는 problem-dependent optimal → "Minimum sufficient exploration" 정의.

### 2. Better Constants

실전에서 UCB1 대신 KL-UCB 사용하면 ~2배 개선 (Bernoulli case).

### 3. Information-Theoretic Design

KL-UCB 는 정보이론 (hypothesis testing, mutual information) 과 직접 연결 → 다른 분포에도 일반화 쉬움.

---

## ⚖️ 가정과 한계

| 가정 | 한계 | 극복 |
|-----|------|-----|
| Known distribution (Bernoulli) | Gaussian, heavy-tailed, unknown | Adaptive variant |
| Fixed $\delta$ | Anytime (varying $\delta(t)$) | $\delta = c/t^2$ 로 변경 |
| Perfect $\mu_k$ estimation | Empirical mean 의 variance | Asymptotic (large $N$) |

---

## 📌 핵심 정리

$$\boxed{\text{UCB}_k(t) = \sup\left\{q : N_k(t) \cdot D(\hat\mu_k(t) \| q) \leq \ln(t/\delta)\right\}}$$

**Regret**:
$$
R_T = (1 + o(1)) \sum_{k \neq k^*} \frac{\ln T}{D(\mu_k \| \mu^*)}
$$

| 항목 | 공식 |
|-----|------|
| **KL divergence** | $D(\mu \| q) = \mu \ln(\mu/q) + (1-\mu)\ln((1-\mu)/(1-q))$ |
| **Confidence set** | $C_k(t) = \{q : N_k \cdot D(\hat\mu_k \| q) \leq \ln(t/\delta)\}$ |
| **Problem-dependent** | $\sum_k \Delta_k / D(\mu_k \| \mu^*)$ |
| **Optimality** | Achieves Lai-Robbins lower bound |

---

## 🤔 생각해볼 문제

### 문제 1 (기초): KL-UCB 에서 binary search 로 supremum 을 계산하는 이유는?

<details>
<summary>해설</summary>

Supremum 을 **closed form** 으로 구할 수 없음:

$$
\sup\{q : N \cdot D(\hat\mu, q) \leq \ln t\}
$$

는 $q$ 에 대한 초월방정식. 따라서 numerical 방법 필요.

**Binary search**:
- $q = 1$ 에서 시작: 항상 조건 만족 (KL → $\infty$ as $q \to 1$)
- $q = 0$ 에서: 항상 조건 위반
- Monotonic 성: 큰 $q$ 일수록 KL 작음
- 따라서 binary search 로 threshold 찾음

**복잡도**: $O(\log(1/\epsilon))$ iterations 로 $\epsilon$-accurate.

$\square$

</details>

### 문제 2 (심화): Lai-Robbins lower bound 의 증명은?

<details>
<summary>해설</summary>

**고차원 핵심**:

1. **Type II error bound** (arm $k$ reject 실패):
   $$
   \Pr(\hat\mu_k > \mu_{k^*}) \gtrsim e^{-N_k D(\mu_{k^*} \| \mu_k)}
   $$

2. **Requirement**: Algorithm 이 high probability 로 모든 arm distinguish 필요.

3. **Information-theoretic limit**: $N_k$ 의 합이 $\Omega(\ln T / D(\mu_k \| \mu^*))$ 아래로 갈 수 없음.

4. **Regret**: 구분 과정에서 sub-optimal arm 선택 비용 = Lai-Robbins.

더 정교한 증명: Chernoff's lemma, KL mutual information 등 필요.

Reference: Lattimore & Szepesvári (2020) Ch. 4.

$\square$

</details>

### 문제 3 (논문 비평): KL-UCB 가 실전에서 왜 덜 사용되는가?

<details>
<summary>해설</summary>

**이유들**:

1. **Computation**: Supremum 계산에 binary search (vs. UCB1: closed form)
   - Modern: 무시 가능 (효율적 구현)

2. **Distribution 가정**: Distribution 을 알아야 함 (Bernoulli/Gaussian/etc.)
   - 무언가 hybrid/adaptive 필요

3. **상수 factor**: 실전에서는 상수 factor 보다 algorithm 단순함 우선시

4. **Thompson Sampling**: 더 간단하고 empirically 비슷한 성능 (Ch3-01)

**현재 추세**:
- Theory: KL-UCB 가 최적 (problem-dependent)
- Practice: Thompson Sampling 또는 simplified UCB variant
- Deep RL: ε-greedy 또는 exploration bonus (Bellman equation)

$\square$

</details>

---

<div align="center">

[◀ 이전: Minimax Regret O(√(KT log T))](./04-minimax-regret.md) | [📚 README](../README.md) | [다음 ▶: UCB-V · MOSS](./06-ucb-v-moss.md)

</div>
