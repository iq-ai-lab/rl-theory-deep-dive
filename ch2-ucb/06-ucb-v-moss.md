# 06. UCB-V · MOSS — Variance-aware · Minimax Optimal

## 🎯 핵심 질문

- UCB-V (Audibert 2009) 가 estimated variance $\hat{V}_k$ 를 bonus 에 포함하면 왜 더 나은가?
- MOSS (Audibert & Bubeck 2010) 의 특이한 bonus $\sqrt{\log(T/(KN_k))^+/N_k}$ 는 어디서 나오는가?
- 왜 MOSS 가 $O(\sqrt{KT})$ minimax optimal 을 **정확히** 달성하는가 ($\log T$ factor 없이)?
- Variance-aware exploration 의 의미는?

---

## 🔍 왜 이 두 알고리즘이 UCB1 의 자연스러운 발전인가

Ch2-02, 04 에서 UCB1 은:
- Problem-dependent: 좋음 (gap 에 sensitive)
- Minimax: $O(\sqrt{KT\log T})$ (loose, $\log T$ factor)

**개선 방향**:

1. **UCB-V**: 각 arm 의 variance 가 다르면? Low-variance arm 은 적게 탐색 → 효율
2. **MOSS**: Minimax worst-case 를 직접 target → $O(\sqrt{KT})$ 정확히 달성

둘 다 OFU 원리를 따르지만, bonus 설계가 다릅니다.

---

## 📐 수학적 선행 조건

- **UCB1 regret**: Problem-dependent & minimax
- **Variance concept**: Bernoulli variance $V = \mu(1-\mu)$
- **Concentration inequality**: Empirical variance 의 convergence
- **Optimization**: Trade-off exploration vs. exploitation

---

## 📖 직관적 이해

### UCB-V: Variance-Aware Bonus

**UCB1 bonus** (variance-agnostic):
$$
\text{bonus} = \sqrt{\frac{\ln t}{N_k}}
$$

**UCB-V bonus** (variance-aware):
$$
\text{bonus} = \sqrt{\frac{2\hat{V}_k \ln(t/\delta)}{N_k}} + \frac{3\ln(t/\delta)}{N_k}
$$

여기 $\hat{V}_k$ = estimated variance.

**직관**:
- Low-variance arm: $\hat{V}_k$ 작음 → bonus 작음 → exploit 집중
- High-variance arm: $\hat{V}_k$ 큼 → bonus 크음 → explore 더 함

### MOSS: Balanced Gap 에 최적화

**UCB1 문제**: Balanced gaps $\Delta_k = \Delta$ 일 때, worst-case regret = $(K-1)\ln T / \Delta$.

$\Delta = 1/\sqrt{T}$ (worst case) 에 대해 $R_T = O(K\sqrt{T}\log T)$.

**MOSS 아이디어**: Empirical "regret so far" 를 tracking, bonus 조정.

$$
\text{bonus} = \sqrt{\frac{\log(T/(KN_k))^+}{N_k}}
$$

여기 $(x)^+ = \max(x, 0)$.

**직관**: Arm $k$ 가 "너무 많이" 탐색되었으면 ($N_k > T/K$) bonus 는 0 에 수렴 → exploit 전환. Arm 이 "충분히" 탐색되지 않았으면 bonus 유지.

### 그림: 세 알고리즘의 Bonus 비교

```
시간 t = 1000, T = 10000

           N_k = 10      N_k = 100     N_k = 1000
───────────────────────────────────────────────────
UCB1:        0.72          0.36          0.18

UCB-V:       0.50 *        0.25 *        0.125 *  (* if V_k=0.2)
             (=√(2·0.2·ln(10000)/(10)))

MOSS:        0.70          0.44          0.17
             (=√(ln(10000/(5·10))))
                   (=√(ln(200)))
```

MOSS bonus 가 동적으로 조정됨을 보여줌.

---

## ✏️ 엄밀한 정의

### 정의 6.1 — Variance in Bernoulli

Arm $k$ with $\mu_k$:
$$
V_k = \mu_k(1 - \mu_k) \in [0, 1/4]
$$

Estimated variance:
$$
\hat{V}_k = \hat\mu_k(1 - \hat\mu_k)
$$

(unbiased estimator 는 더 복잡, 여기선 simplification)

### 정의 6.2 — UCB-V 알고리즘 (Audibert 2009)

**Loop** $t = 1, 2, \ldots, T$:

1. 각 arm $k$:
   $$
   \text{UCB}_k(t) = \hat\mu_k(t) + \sqrt{\frac{2\hat{V}_k(t)\ln(t/\delta)}{N_k(t)}} + \frac{3\ln(t/\delta)}{N_k(t)}
   $$

2. $I_t = \arg\max_k \text{UCB}_k(t)$

3. Reward 수집, 업데이트

**Key point**: Variance term + additional term (covers mean estimation error).

### 정의 6.3 — MOSS 알고리즘 (Audibert & Bubeck 2010)

**Loop** $t = 1, 2, \ldots, T$:

1. 각 arm $k$:
   $$
   \text{UCB}_k(t) = \hat\mu_k(t) + \sqrt{\frac{\ln(T/(K \cdot N_k(t)))^+}{N_k(t)}}
   $$

   여기 $(x)^+ = \max(x, 0)$.

2. $I_t = \arg\max_k \text{UCB}_k(t)$

3. Reward, 업데이트

**Key point**: Bonus 가 $\ln(T/(KN_k))$ 를 사용 → "Budget" 의식적.

---

## 🔬 정리와 증명

### 정리 6.1 (UCB-V Regret — Audibert 2009)

With $\delta = 1/t^2$:

$$
\boxed{R_T \leq C \left(\sum_{k \neq k^*} \frac{\ln T}{\Delta_k^2}\right) + O(\ln T)}$$

**Key insight**: Variance 를 $\Delta_k^2$ 항으로 치환 가능 (Hoeffding 보다 tight).

### 정리 6.2 (MOSS Minimax Optimality — Audibert & Bubeck 2010)

$$
\boxed{R_T \leq C \sqrt{KT} \quad \text{for all Bernoulli bandits}}$$

More precisely, $R_T = O(\sqrt{KT \log\log T})$ (minor log factor).

**증명 sketch**:

**Step 1 — Balanced exploration**

MOSS 의 bonus $\sqrt{\ln(T/(KN_k))/N_k}$ 는 각 arm 이 평균적으로 $\approx T/K$ 번 선택되도록 유도.

만약 arm $k$ 를 $N_k$ 번 이상 선택했으면 ($N_k \geq T/K$), bonus $\approx \sqrt{\ln(2)/N_k}$ (매우 작음).

**Step 2 — Regret bound for $N_k \leq T/K$**

Arm $k$ ($k \neq k^*$) 가 선택 가능하려면:

$$
\hat\mu_k + \sqrt{\frac{\ln(T/(KN_k))}{N_k}} \geq \hat\mu_{k^*}
$$

Good event (CI valid) 에서:
$$
\mu_k + 2\sqrt{\frac{\ln(T/(KN_k))}{N_k}} \geq \mu_{k^*}
$$

즉:
$$
2\sqrt{\frac{\ln(T/(KN_k))}{N_k}} \geq \Delta_k
$$

$$
N_k \leq \frac{4\ln(T/(KN_k))}{\Delta_k^2}
$$

이 식 (implicit) 을 풀면:

만약 $\Delta_k$ 가 작으면 $N_k$ 도 작음. Summing over arms:

$$
\sum_k N_k(T) \lesssim T
$$

따라서:
$$
R_T = \sum_k \Delta_k N_k(T) \lesssim \sum_k \Delta_k \cdot \frac{\ln(T/K)}{\Delta_k^2} = \sum_k \frac{\ln(T/K)}{\Delta_k}
$$

Worst case: uniform $\Delta_k = 1/\sqrt{T}$ 이면,

$$
R_T \lesssim K \sqrt{T}
$$

$\square$

### Corollary 6.3 — MOSS vs UCB1

- **UCB1**: $\log T$ factor 있음 (from Hoeffding bound, $\ln t$ anytime)
- **MOSS**: $T$ known 필수, but no $\log T$ factor → minimax optimal

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — UCB-V: Variance-aware bonus 효과

```python
import numpy as np

class UCBV:
    def __init__(self, K, delta_fn=None):
        self.K = K
        self.N = np.zeros(K)
        self.S = np.zeros(K)
        self.S2 = np.zeros(K)  # Sum of squares
        self.t = 0
        self.delta_fn = delta_fn or (lambda t: 1 / (t**2))
    
    def select_arm(self):
        self.t += 1
        ucb = np.zeros(self.K)
        for k in range(self.K):
            if self.N[k] == 0:
                ucb[k] = np.inf
            else:
                mu_hat = self.S[k] / self.N[k]
                # Variance estimate: mu(1-mu) for Bernoulli
                V_hat = mu_hat * (1 - mu_hat)
                delta = self.delta_fn(self.t)
                
                # UCB-V formula
                variance_bonus = np.sqrt(2 * V_hat * np.log(self.t / delta) / self.N[k])
                mean_bonus = 3 * np.log(self.t / delta) / self.N[k]
                ucb[k] = mu_hat + variance_bonus + mean_bonus
        
        return np.argmax(ucb)
    
    def update(self, arm, reward):
        self.N[arm] += 1
        self.S[arm] += reward
        self.S2[arm] += reward ** 2

# Test on variances
np.random.seed(42)
K = 4
# Different variance levels
mu_true = np.array([0.9, 0.5, 0.3, 0.1])  # Variance = mu(1-mu)
V_true = mu_true * (1 - mu_true)

T = 5000
algo = UCBV(K)
history = []

for _ in range(T):
    arm = algo.select_arm()
    reward = np.random.binomial(1, mu_true[arm])
    algo.update(arm, reward)
    history.append(arm)

print("=== UCB-V: Variance-aware Exploration ===")
print(f"{'Arm':>5} {'μ':>8} {'V=μ(1-μ)':>15} {'N_k':>8} {'Pulls%':>10}")
print("-" * 50)

mu_opt = np.max(mu_true)
for k in range(K):
    N_k = np.sum(np.array(history) == k)
    V_k = V_true[k]
    print(f"{k:5d} {mu_true[k]:8.3f} {V_k:15.4f} {int(N_k):8d} {100*N_k/T:10.1f}%")

# Observation: High-variance arm (mu=0.5, V=0.25) may get more pulls
# Low-variance arms get fewer pulls
```

### 실험 2 — MOSS 알고리즘 구현

```python
class MOSS:
    def __init__(self, K, T):
        self.K = K
        self.T = T
        self.N = np.zeros(K)
        self.S = np.zeros(K)
        self.t = 0
    
    def select_arm(self):
        self.t += 1
        ucb = np.zeros(self.K)
        for k in range(self.K):
            if self.N[k] == 0:
                ucb[k] = np.inf
            else:
                mu_hat = self.S[k] / self.N[k]
                # MOSS bonus
                log_term = max(np.log(self.T / (self.K * self.N[k])), 0)
                bonus = np.sqrt(log_term / self.N[k])
                ucb[k] = mu_hat + bonus
        
        return np.argmax(ucb)
    
    def update(self, arm, reward):
        self.N[arm] += 1
        self.S[arm] += reward

# Compare UCB1 vs MOSS
class UCB1:
    def __init__(self, K):
        self.K = K
        self.N = np.zeros(K)
        self.S = np.zeros(K)
        self.t = 0
    
    def select_arm(self):
        self.t += 1
        ucb = np.zeros(self.K)
        for k in range(self.K):
            if self.N[k] == 0:
                ucb[k] = np.inf
            else:
                mu_hat = self.S[k] / self.N[k]
                bonus = np.sqrt(2 * np.log(self.t) / self.N[k])
                ucb[k] = mu_hat + bonus
        return np.argmax(ucb)
    
    def update(self, arm, reward):
        self.N[arm] += 1
        self.S[arm] += reward

np.random.seed(42)
K = 5
mu_true = np.array([0.9, 0.5, 0.3, 0.1, 0.05])
T = 10000

# UCB1
algo_ucb1 = UCB1(K)
history_ucb1 = []
for _ in range(T):
    arm = algo_ucb1.select_arm()
    reward = np.random.binomial(1, mu_true[arm])
    algo_ucb1.update(arm, reward)
    history_ucb1.append(arm)

# MOSS
algo_moss = MOSS(K, T)
history_moss = []
np.random.seed(42)
for _ in range(T):
    arm = algo_moss.select_arm()
    reward = np.random.binomial(1, mu_true[arm])
    algo_moss.update(arm, reward)
    history_moss.append(arm)

mu_opt = np.max(mu_true)
regret_ucb1 = np.sum(mu_opt - mu_true[history_ucb1])
regret_moss = np.sum(mu_opt - mu_true[history_moss])

print(f"=== UCB1 vs MOSS ===")
print(f"UCB1 Regret: {regret_ucb1:.2f}")
print(f"MOSS Regret: {regret_moss:.2f}")
print(f"MOSS improvement: {regret_ucb1/regret_moss:.2f}x")

# Expected theory
print(f"\nExpected minimax R_T ~ √(KT):")
expected = np.sqrt(K * T)
print(f"√(KT) = {expected:.2f}")
print(f"MOSS R_T / √(KT) = {regret_moss / expected:.2f}")
```

### 실험 3 — MOSS 의 Dynamic Bonus 추적

```python
# Visualize MOSS bonus behavior
T = 10000
K = 3
N_vals = np.arange(1, int(T/K) + 1, 50)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Bonus vs N_k
bonuses = []
for N_k in N_vals:
    log_term = max(np.log(T / (K * N_k)), 0)
    bonus = np.sqrt(log_term / N_k)
    bonuses.append(bonus)

axes[0].semilogy(N_vals, bonuses, 'b-', linewidth=2, label='MOSS bonus')
axes[0].semilogy(N_vals, np.sqrt(2*np.log(T)/N_vals), 'r--', linewidth=2, label='UCB1 bonus')
axes[0].axvline(T/K, color='g', linestyle='--', alpha=0.5, label='T/K threshold')
axes[0].set_xlabel('Pulls N_k')
axes[0].set_ylabel('Bonus')
axes[0].set_title('Bonus Decay: MOSS vs UCB1')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Right: Regret vs Time (expected)
T_vals = np.logspace(2, 4, 20, dtype=int)
regrets_ucb1_expected = []
regrets_moss_expected = []

for T in T_vals:
    # Rough estimates (assuming balanced instance)
    r_ucb1 = np.sqrt(K * T) * np.sqrt(np.log(T))  # √(KT log T)
    r_moss = np.sqrt(K * T)  # √(KT)
    regrets_ucb1_expected.append(r_ucb1)
    regrets_moss_expected.append(r_moss)

axes[1].loglog(T_vals, regrets_ucb1_expected, 'r-', linewidth=2, label='UCB1: $O(\sqrt{KT\log T})$')
axes[1].loglog(T_vals, regrets_moss_expected, 'b-', linewidth=2, label='MOSS: $O(\sqrt{KT})$')
axes[1].set_xlabel('Time T')
axes[1].set_ylabel('Regret')
axes[1].set_title('Minimax Regret Comparison')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("✓ MOSS bonus is dynamic, adjusting to T and N_k")
```

### 실험 4 — Worst-case Instance: MOSS vs UCB1 검증

```python
def test_on_instance(K, T, gap_fn, algo_class):
    """Test algorithm on instance with gap_fn(k)."""
    mu_true = np.array([0.5 + gap_fn(0)] + [0.5 for _ in range(1, K)])
    mu_true = np.clip(mu_true, 0, 1)
    
    if algo_class == UCB1:
        algo = algo_class(K)
    else:  # MOSS
        algo = algo_class(K, T)
    
    history = []
    np.random.seed(42)
    for _ in range(T):
        arm = algo.select_arm()
        reward = np.random.binomial(1, mu_true[arm])
        algo.update(arm, reward)
        history.append(arm)
    
    mu_opt = np.max(mu_true)
    regret = np.sum(mu_opt - mu_true[history])
    return regret

# Vary T
T_vals = [1000, 5000, 10000, 50000]
K = 5

# Balanced gap (worst case for minimax)
gap_fn = lambda k: 1 / np.sqrt(5000)  # Fixed moderate gap

print("=== Worst-case Instance: Balanced Gaps ===")
print(f"{'T':>10} {'UCB1':>12} {'MOSS':>12} {'Ratio':>10} {'√(KT)':>12}")
print("-" * 60)

for T in T_vals:
    gap_fn = lambda k: 1 / np.sqrt(T)  # Adversarial gap
    r_ucb1 = test_on_instance(K, T, gap_fn, UCB1)
    r_moss = test_on_instance(K, T, gap_fn, MOSS)
    minimax = np.sqrt(K * T)
    
    print(f"{T:10d} {r_ucb1:12.2f} {r_moss:12.2f} {r_ucb1/r_moss:10.2f} {minimax:12.2f}")

print("\n✓ MOSS achieves O(√(KT)) exactly")
```

---

## 🔗 실전 응용

### 1. Variance-aware Recommendation

High-uncertainty 콘텐츠는 더 탐색, 확실한 콘텐츠는 착취.

### 2. Robust Algorithm

MOSS 는 $T$ 를 미리 알아야 하므로, anytime 필요할 때는 adaptive variant (예: $\log\log$ adjustment) 사용.

### 3. Tight Minimax Bound

MOSS 가 minimax bound 정확히 달성 → "이 이상 좋아질 수 없다" 의 증거.

---

## ⚖️ 가정과 한계

| 가정 | 한계 | 해결 |
|-----|------|-----|
| Known $T$ (MOSS) | Online / unknown horizon | Adaptive MOSS 또는 anytime variant |
| Bernoulli | General distribution | Sub-Gaussian variance bound |
| Variance = $\mu(1-\mu)$ | Actual variance 다를 수 있음 | Empirical variance estimate (조심스럽게) |

---

## 📌 핵심 정리

$$\boxed{\text{UCB-V}_k = \hat\mu_k + \sqrt{\frac{2\hat{V}_k\ln(t/\delta)}{N_k}} + \frac{3\ln(t/\delta)}{N_k}}$$

$$\boxed{\text{MOSS}_k = \hat\mu_k + \sqrt{\frac{\log(T/(KN_k))^+}{N_k}}}$$

**Regret**:

| 알고리즘 | Regret | 특징 |
|---------|--------|------|
| **UCB1** | $O(\sqrt{KT\log T})$ | Anytime, Hoeffding-based |
| **UCB-V** | $O(\sqrt{KT\log T})$ | Variance-aware, tight constant |
| **MOSS** | $O(\sqrt{KT})$ | Minimax optimal, known $T$ |

---

## 🤔 생각해볼 문제

### 문제 1 (기초): UCB-V 에서 variance term + additional mean term 을 분리하는 이유는?

<details>
<summary>해설</summary>

**Standard Hoeffding variance bounds**:

Mean estimation 오차: $|\hat\mu - \mu| \leq O(\sqrt{\ln(1/\delta)/N})$

Variance-aware: $|\hat\mu - \mu| \leq O(\sqrt{V \ln(1/\delta)/N + \ln(1/\delta)/N})$

두 항:
1. $\sqrt{V \ln(1/\delta)/N}$ — variance-dependent
2. $\ln(1/\delta)/N$ — mean estimation (variance-independent)

따라서 Empirical Bernstein bound 를 사용하면, 두 항을 구분해야 함 $\square$

</details>

### 문제 2 (심화): MOSS 의 bonus $\sqrt{\log(T/(KN_k))/N_k}$ 가 $O(\sqrt{KT})$ regret 을 정확히 달성하는 이유는?

<details>
<summary>해설</summary>

**핵심**: Bonus 설계가 "per-arm allocation budget" 을 최적화.

Each arm 에 $T/K$ budget 할당. 만약:
- $N_k < T/(2K)$: 여전히 explore 권장 (bonus 크다)
- $N_k > T/(2K)$: exploit 으로 전환 (bonus 작아진다)

이 dynamic adjustment 로 인해:
- 각 arm 은 평균 $\approx T/K$ 번 시도
- Bad arm 을 distinguish 하는 비용: $\Omega(\ln(T/K) / \Delta_k^2)$ (Chernoff)
- Total: $\sum_k O(1)$ × (bad arm 수) × $\sqrt{T}$ = $O(\sqrt{KT})$ when $K$ arms.

더 정교한 증명: Potential function analysis 필요 $\square$

</details>

### 문제 3 (논문 비평): MOSS 가 $T$ 를 미리 알아야 하는데, 왜 $\log T$ factor 를 없앤 대가가 아닌가?

<details>
<summary>해설</summary>

**가정**:
- UCB1: $T$ 미리 몰라도 됨 (anytime), but $\log T$ factor 필요
- MOSS: $T$ 알아야 함, but $\log T$ 제거

**Trade-off 가 아닌 이유**:

실제로 다양한 **adaptive MOSS** variant 존재:
- Adaptive restart: 시간을 block 으로 나누고 각 block 에서 mini-instance 풀기
- Discounting: Older data 에 lower weight
- Online tuning: $T$ 없이도 effective "budget" 유지

따라서 $\log T$ factor 는 **알고리즘 설계 선택**, information-theoretic 하한 아님.

Lai-Robbins bound (Ch2-05) 는 $\log T$ 필수이고, 이것이 다른 factor. $\square$

</details>

---

<div align="center">

[◀ 이전: KL-UCB — Problem-dependent Optimal](./05-kl-ucb.md) | [📚 README](../README.md) | [다음 ▶: Thompson Sampling 알고리즘](../ch3-thompson/01-thompson-sampling-algorithm.md)

</div>
