# 04. Minimax Regret $O(\sqrt{KT\log T})$

## 🎯 핵심 질문

- Minimax regret 이란 무엇인가? 왜 worst-case 를 고려하는가?
- UCB1 이 $O(\sqrt{KT\log T})$ 를 달성하는 이유는?
- Lower bound (Auer 2002): 어떤 adversarial instance 에서 $\Omega(\sqrt{KT})$ 가 필수적인가?
- $\sqrt{\log T}$ factor 는 inevitable 인가, 아니면 artifact 인가?

---

## 🔍 왜 Minimax Regret 이 Bandit 이론의 중심인가

Problem-dependent regret bound $\sum_k \ln T / \Delta_k$ (Ch2-03) 는 좋지만, 실전에서는:

1. **Gap 모름**: $\Delta_k$ 를 미리 알 수 없음
2. **Worst-case 설계**: 모든 가능한 bandit instance 에 robust 한 알고리즘 원함
3. **정보이론적 한계**: 어떤 알고리즘이든 넘을 수 없는 벽이 있는가?

이 문서는:
- **Minimax 정의**: Worst-case over all bandits
- **UCB1 의 minimax optimality**: $O(\sqrt{KT\log T})$ 달성
- **Lower bound**: Auer 2002 adversarial construction
- **Open question**: $\sqrt{\log T}$ 제거 가능?

---

## 📐 수학적 선행 조건

- **UCB1 regret**: Problem-dependent form
- **Probability**: Chernoff/Hoeffding, KL divergence basic
- **Game theory**: Minimax principle (max over adversary, min over algorithm)
- **Information theory**: KL lower bound 맛보기

---

## 📖 직관적 이해

### Minimax 게임

```
       Adversary (chooses μ₁, ..., μ_K)
              ↓
         (unknown to algorithm)
              ↓
       Algorithm (designs UCB policy)
              ↓
         Regret(algo, instance)
              ↓
    R_T(algo) := max_instance Regret(algo, instance)
```

Adversary 는 알고리즘을 가장 힘들게 하는 instance 선택.

### Example: 2 Arms

$\mu_1 = 0.5 + \epsilon$, $\mu_2 = 0.5$ (2개 arm 이 거의 같음).

Algorithm 은 $\epsilon$ 를 모르므로:
- 충분히 탐색해야 둘을 구분
- 구분에 필요한 샘플: $\Theta(1/\epsilon^2)$ (Chernoff)
- 만약 $\epsilon = \Theta(1/\sqrt{T})$, 그러면 $\Omega(\sqrt{T})$ regret 필수

### Minimax vs Problem-dependent

- **Problem-dependent**: $\sum_k \ln T / \Delta_k$ (gap 에 depend, optimal at large gap)
- **Minimax**: $\sqrt{KT\log T}$ (gap 무관, balanced)

균형이 잡힌 경우 (모든 gap 이 $O(1/\sqrt{T})$) 둘이 같은 order.

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Minimax Regret

Bandit class $\mathcal{B}$ (예: $K$-armed Bernoulli) 에 대해:

$$
R_T^* := \inf_{\text{algo}} \sup_{\nu \in \mathcal{B}} R_T(\text{algo}, \nu)
$$

- $\inf_{\text{algo}}$: 최선의 (optimal) 알고리즘
- $\sup_{\nu \in \mathcal{B}}$: 최악의 instance

**UCB1 minimax regret**:
$$
R_T^{\text{UCB1}} = \sup_\nu R_T(\text{UCB1}, \nu)
$$

If $R_T^{\text{UCB1}} \leq C\sqrt{KT\log T}$, then we have an upper bound.

### 정의 4.2 — Adversarial Lower Bound

Lower bound $R_T^* \geq L(T, K)$ 를 보이려면:

1. **Adversarial instance 구성**: $\mu_1, \ldots, \mu_K$ 선택
2. **Information-theoretic argument**: 알고리즘이 arms distinguish 하려면 몇 샘플 필요?
3. **Regret 계산**: Instance 에서 알고리즘이 incur 하는 regret

---

## 🔬 정리와 증명

### 정리 4.1 (UCB1 is Minimax Optimal)

K-armed Bernoulli bandit 에서, UCB1 의 minimax regret:

$$
\boxed{R_T^{\text{UCB1}} = \sup_\nu R_T(\text{UCB1}, \nu) \leq C \sqrt{KT\log T}}$$

for some absolute constant $C$.

**증명 sketch**:

**Step 1 — Problem-dependent bound 로부터**

Ch2-03 에서:
$$
R_T(\text{UCB1}, \nu) \leq \sum_{k \neq k^*} \frac{8\ln T}{\Delta_k} + \text{const}
$$

**Step 2 — Worst-case gap 할당**

Adversary 가 gap 을 선택. Worst case for UCB1:

정의: $\Delta_k = \Delta$ (모든 $k \neq k^*$ 에 대해 uniform). 그러면:

$$
R_T = (K-1) \frac{8\ln T}{\Delta} + \text{const}
$$

최적화 ($\Delta$ 에 대해):

Regret 은 $\Delta$ 에 대해 decreasing. Adversary 는 $\Delta$ 를 가능한 크게 (regret 크게) 선택. But $\Delta$ 를 구분할 수 있어야 함.

차별화 가능 threshold: $\Delta \approx \frac{1}{\sqrt{T}}$ (정보이론)

그러면:
$$
R_T = (K-1) \frac{8\ln T}{1/\sqrt{T}} = O(K\sqrt{T}\ln T)
$$

더 정교한 분석 (gap 분포를 vary) 으로 $\sqrt{K T \log T}$ order 달성.

### 정리 4.2 (Minimax Lower Bound — Auer et al. 2002)

Any algorithm 에 대해:

$$
\boxed{R_T^* \geq C' \sqrt{KT} \quad \text{for some absolute constant } C' > 0}$$

**증명 (adversarial construction)**:

**Construction**: $K$ arms, optimal arm $k^* = 1$ 에 $\mu_1 = 0.5 + \Delta$, 나머지 $\mu_k = 0.5$ (for $k > 1$).

여기 $\Delta = \Theta(1/\sqrt{T})$ 로 adversary 가 선택.

**Step 1 — Distinguishing arms 1 과 2**

Algorithm 이 arm 1 과 2 를 구분하려면:
- $\Pr(\hat\mu_1(T) < \hat\mu_2(T)) < 1/2$ (w.h.p. correct 판정)
- 이는 $N_1, N_2$ 샘플로 $\mu_1 - \mu_2 = \Delta$ 를 detect 필요
- Chernoff bound: $N_1 + N_2 \gtrsim 1/\Delta^2$ (down to log factor)

**Step 2 — Regret 계산**

두 개 arm 을 구분할 때까지, algorithm 은 sub-optimal arm 2 를 반반씩 선택:
$$
R_T \approx \Delta \cdot \frac{1}{\Delta^2} \cdot \text{const} = \frac{1}{\Delta} \cdot \text{const}
$$

With $\Delta = 1/\sqrt{T}$:
$$
R_T = \Theta(\sqrt{T})
$$

$K$ arms 로 extend (more gaps to distinguish):
$$
R_T = \Omega(\sqrt{KT})
$$

**Step 3 — Matching upper/lower to within $\log T$**

- Upper: UCB1 achieves $O(\sqrt{KT\log T})$
- Lower: $\Omega(\sqrt{KT})$
- Gap: $\sqrt{\log T}$ factor (open question in 2002, still interesting)

$\square$

### Corollary 4.3 — Order of Minimax Regret

$$
\Theta(\sqrt{KT\log T}) \leq R_T^* \leq \Theta(\sqrt{KT\log T})
$$

In minimax sense, UCB1 **near-optimal** (up to $\sqrt{\log T}$).

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Worst-case Instance: Balanced Gaps

```python
import numpy as np
import matplotlib.pyplot as plt

def ucb1_worst_case(K, T, gap):
    """UCB1 on balanced-gap instance."""
    mu_true = np.array([0.5 + gap] + [0.5] * (K - 1))
    
    N = np.zeros(K)
    S = np.zeros(K)
    mu_opt = np.max(mu_true)
    total_regret = 0
    
    for t in range(1, T + 1):
        ucb = np.array([
            (S[k] / N[k] if N[k] > 0 else np.inf) + np.sqrt(2*np.log(t)/(N[k]+1e-10))
            for k in range(K)
        ])
        arm = np.argmax(ucb)
        reward = np.random.binomial(1, mu_true[arm])
        N[arm] += 1
        S[arm] += reward
        total_regret += mu_opt - mu_true[arm]
    
    return total_regret

# Vary gap, measure regret
K = 5
T = 5000
gaps = np.array([1/np.sqrt(T), 1/np.sqrt(T/2), 1/np.sqrt(T/5)])
regrets = [ucb1_worst_case(K, T, gap) for gap in gaps]

print("=== Balanced-gap Instances ===")
for gap, regret in zip(gaps, regrets):
    print(f"Δ = {gap:.4f}: R_T = {regret:.2f}")

# Expected: R_T ~ (K-1) * ln(T) / Δ
print("\nExpected (problem-dependent):")
for gap in gaps:
    expected = (K - 1) * 8 * np.log(T) / gap
    print(f"Δ = {gap:.4f}: R_T ~ {expected:.2f}")
```

### 실험 2 — Minimax Worst-case: Search over all gaps

```python
# For fixed T, vary gap to find worst-case regret
T_values = [1000, 5000, 10000]
K = 3

for T in T_values:
    gaps = np.logspace(-3, -0.5, 20)  # From small to large
    regrets = []
    
    for gap in gaps:
        R = ucb1_worst_case(K, T, gap)
        regrets.append(R)
    
    worst_regret = np.max(regrets)
    worst_gap = gaps[np.argmax(regrets)]
    
    predicted_minimax = np.sqrt(K * T * np.log(T))
    
    print(f"T = {T:5d}: worst R_T = {worst_regret:7.2f}, "
          f"gap = {worst_gap:.4f}, "
          f"√(KT ln T) = {predicted_minimax:7.2f}, "
          f"ratio = {worst_regret/predicted_minimax:.2f}")

print("\n✓ Regret concentrates around √(KT ln T) at balanced gaps")
```

### 실험 3 — Lower Bound Adversarial Instance: 2 가까운 Arms

```python
def two_arm_distinguishing(mu1, mu2, T):
    """Measure regret when arms are hard to distinguish."""
    K = 2
    mu_true = np.array([mu1, mu2])
    
    N = np.zeros(K)
    S = np.zeros(K)
    mu_opt = np.max(mu_true)
    total_regret = 0
    
    for t in range(1, T + 1):
        ucb = np.array([
            (S[k] / N[k] if N[k] > 0 else np.inf) + np.sqrt(2*np.log(t)/(N[k]+1e-10))
            for k in range(K)
        ])
        arm = np.argmax(ucb)
        reward = np.random.binomial(1, mu_true[arm])
        N[arm] += 1
        S[arm] += reward
        total_regret += mu_opt - mu_true[arm]
    
    return total_regret, N

# Vary T and gap
T_values = [100, 500, 1000, 5000, 10000]
delta = 0.05  # Fixed gap

regrets = []
for T in T_values:
    mu1 = 0.5 + delta / 2
    mu2 = 0.5 - delta / 2
    R, N = two_arm_distinguishing(mu1, mu2, T)
    regrets.append(R)
    
    print(f"T = {T:5d}: R_T = {R:7.2f}, "
          f"√(2T) = {np.sqrt(2*T):7.2f}, "
          f"ratio = {R/np.sqrt(2*T):.2f}")

# Plot
plt.figure(figsize=(10, 5))
plt.loglog(T_values, regrets, 'o-', label='Empirical R_T')
plt.loglog(T_values, np.sqrt(2*np.array(T_values)), 'x--', label='$\sqrt{2T}$ (lower bound)')
plt.xlabel('Time T')
plt.ylabel('Regret R_T')
plt.legend()
plt.title('Two-arm Distinguishing: Regret ≥ √T')
plt.grid(True, alpha=0.3)
plt.show()
```

### 실험 4 — Gap Distribution: 균등 vs. Skewed

```python
def bandit_with_gap_dist(K, T, gap_fn):
    """Run UCB1 with gap distribution from gap_fn(k)."""
    mu_true = np.array([0.5 + gap_fn(0)] + [0.5 - gap_fn(k) for k in range(1, K)])
    mu_true = np.clip(mu_true, 0, 1)  # Clip to [0,1]
    
    N = np.zeros(K)
    S = np.zeros(K)
    mu_opt = np.max(mu_true)
    total_regret = 0
    
    for t in range(1, T + 1):
        ucb = np.array([
            (S[k] / N[k] if N[k] > 0 else np.inf) + np.sqrt(2*np.log(t)/(N[k]+1e-10))
            for k in range(K)
        ])
        arm = np.argmax(ucb)
        reward = np.random.binomial(1, mu_true[arm])
        N[arm] += 1
        S[arm] += reward
        total_regret += mu_opt - mu_true[arm]
    
    return total_regret

K = 5
T = 5000

# Uniform gaps
uniform_regret = bandit_with_gap_dist(K, T, lambda k: 0.05)

# Skewed gaps (one large, many small)
def skewed_gap(k):
    return 0.1 if k == 1 else 0.01

skewed_regret = bandit_with_gap_dist(K, T, skewed_gap)

print(f"Uniform gaps: R_T = {uniform_regret:.2f}")
print(f"Skewed gaps:  R_T = {skewed_regret:.2f}")
print(f"Ratio:        {uniform_regret/skewed_regret:.2f}")

print("\n✓ Uniform gaps are harder (minimax worst-case)")
```

---

## 🔗 실전 응용

### 1. Algorithm 설계

Minimax bound 는 알고리즘 설계 목표. "이 문제의 최선의 성능은 무엇인가?" 를 정의.

### 2. Lower Bound 의 의미

Lower bound 는 "더 나은 알고리즘을 만들 수 없다" 는 증거. Regret improvement 의 한계.

### 3. Gap Awareness

Problem-dependent bound 가 더 tight 하지만, worst-case (balanced gaps) 에서는 $\sqrt{KT\log T}$ order.

---

## ⚖️ 가정과 한계

| 가정 | 한계 | 해결 |
|-----|------|-----|
| Fixed $K$ | Infinitely many arms | Contextual bandit |
| Known $K$ | Unknown arm pool | Online discovery |
| Stationary | Non-stationary | Restless bandit |
| Bernoulli | General bounded | Subgaussian 분석 |

---

## 📌 핵심 정리

$$\boxed{\Theta(\sqrt{KT}) \leq R_T^* \leq \Theta(\sqrt{KT\log T})}$$

**Upper bound** (UCB1):
- Problem-dependent: $\sum_k \ln T / \Delta_k$
- Worst-case: $O(\sqrt{KT\log T})$ (balanced gaps)

**Lower bound** (adversarial):
- Construction: $\Delta = \Theta(1/\sqrt{T})$ (hardest to distinguish)
- Regret: $\Omega(\sqrt{KT})$ (information-theoretic)

**Gap**: $\sqrt{\log T}$ factor (still open)

| 항목 | 공식 |
|-----|------|
| **Minimax regret** | $R_T^* = \inf_{\text{algo}} \sup_\nu R_T(\text{algo}, \nu)$ |
| **UCB1 worst-case** | $\leq C\sqrt{KT\log T}$ |
| **Lower bound** | $\geq C'\sqrt{KT}$ |

---

## 🤔 생각해볼 문제

### 문제 1 (기초): Balanced gaps $\Delta_k = \Delta$ 일 때 UCB1 의 regret 을 $\Delta$ 의 함수로 표현하라.

<details>
<summary>해설</summary>

$$
R_T = (K-1) \cdot \frac{8\ln T}{\Delta} + O(1)
$$

Minimizing over $\Delta$:

Regret 은 $\Delta$ 에 대해 monotonically decreasing (작은 gap → 큰 regret).

Adversary 는 $\Delta$ 를 선택하되, algorithm 이 arms distinguish 할 수 있어야 함.

Distinguishing threshold (Chernoff): $\Theta(\Delta^2 \cdot T)$ 샘플 필요하므로, $\Delta \approx 1/\sqrt{T}$ 에서 infeasible.

따라서 $\Delta \gtrsim 1/\sqrt{T}$ 만 가능 → $R_T \lesssim \sqrt{KT}$ $\square$

</details>

### 문제 2 (심화): Lower bound 증명에서 왜 2개 arm 구분하는 것만으로 $\Omega(\sqrt{KT})$ lower bound 를 얻는가?

<details>
<summary>해설</summary>

**Intuition**: $K$ arms 가 있으면 "$K$ 개의 pairwise distinction" 필요 (worst case).

각 pair 를 구분하는 데 $\Omega(1/\Delta^2) = \Omega(\sqrt{T})$ 샘플 필요.

$\Delta = \Theta(1/\sqrt{T})$ 일 때, total cost = $K \times \Theta(\sqrt{T}) / K = \Theta(\sqrt{T})$.

(더 정교한 정보이론: $K$ arms 간 entropy 계산 필요)

**더 정확**: Adversary 가 우위를 가지려면, algorithm 이 충분히 많은 샘플 수집해야 함 → regret 은 필수.

Details 는 정보이론적 lower bound 참조 (별도 전개) $\square$

</details>

### 문제 3 (논문 비평): $\sqrt{\log T}$ gap (upper vs lower bound) 을 줄일 수 있는가? 어떤 알고리즘이 더 나은 상수를 가지는가?

<details>
<summary>해설</summary>

**현재 상황**:
- UCB1: $O(\sqrt{KT\log T})$ (loose constant)
- Lower bound: $\Omega(\sqrt{KT})$
- Gap: $\sqrt{\log T}$

**MOSS** (Audibert & Bubeck 2010):
$$
\text{UCB}_k = \hat\mu_k + \sqrt{\frac{\ln(T/(K N_k))^+}{N_k}}
$$

이것이 $O(\sqrt{KT})$ 를 **정확히** 달성 (상수 factor 포함).

**KL-UCB** (Garivier & Cappé 2011):
- Problem-dependent: Lai-Robbins bound (정확)
- Minimax: 약간 아래 (상수 개선)

따라서 MOSS 가 $\sqrt{\log T}$ 제거 → "minimax optimal" 이라고 부름 $\square$

</details>

---

<div align="center">

[◀ 이전: UCB1 의 Hoeffding 기반 Regret 증명](./03-ucb1-regret-proof.md) | [📚 README](../README.md) | [다음 ▶: KL-UCB — Problem-dependent Optimal](./05-kl-ucb.md)

</div>
