# 04. Lai-Robbins Lower Bound (1985)

## 🎯 핵심 질문

- "모든" 일관성 있는 알고리즘에 대해, regret의 하한은 무엇인가?
- 왜 이 하한이 KL divergence를 포함하는가?
- Change-of-measure 논증과 Bretagnolle-Huber inequality는 무엇인가?
- Lai-Robbins bound가 나타낸 "최악의 상황"은 무엇인가?

---

## 🔍 왜 이 정리가 Bandit Theory의 분수령인가

Robbins (1952)는 consistent 알고리즘이 $\mathbb{E}[N_k(T)] = o(T)$를 만족해야 한다고 했습니다. 그러나 **정확히 얼마나 빨리** 수렴해야 하는가?

Lai & Robbins (1985)는 다음을 증명했습니다:

$$
\liminf_{T \to \infty} \frac{\mathbb{E}[N_k(T)]}{\log T} \geq \frac{1}{D_{\text{KL}}(\nu_k \| \nu^*)} \quad \text{(모든 일관성 알고리즘 대상)}
$$

이는:
1. **달성 불가능한 상한** (no algorithm can beat this)
2. **정보이론 기반** (KL divergence — 분포 구별 어려움과 연결)
3. **다음 장(UCB, Thompson Sampling)의 벤치마크** (이들이 bound를 달성)

---

## 📐 수학적 선행 조건

- **01-03장**: Bandit formulation, regret, gap-decomposition, ε-greedy
- **정보이론**: KL divergence $D_{\text{KL}}(P \| Q) = \int p \ln(p/q)$, relative entropy
- **확률론**: Kullback-Leibler inequality, Chernoff bound
- **대수**: $\liminf$, $\limsup$의 의미

---

## 📖 직관적 이해

### KL Divergence와 정보이론적 거리

KL divergence는 두 분포를 얼마나 "다른가"를 측정:
- $D_{\text{KL}}(P \| Q) = 0$ ⟹ $P = Q$ (동일)
- $D_{\text{KL}}(P \| Q)$ 크다 ⟹ 샘플로 구별 쉬움
- $D_{\text{KL}}(P \| Q)$ 작다 ⟹ 샘플로 구별 어려움 (더 많은 samples 필요)

**예**: 동전 던지기
- 공정한 동전 ($p = 0.5$)과 약간 치우친 ($p = 0.6$) 구별: $D_{\text{KL}} = 0.0217$
- 공정 ($p = 0.5$)과 매우 치우친 ($p = 0.9$) 구별: $D_{\text{KL}} = 0.3219$ (훨씬 크다)

### Bandit 문제에의 적용

Arm 2 ($\mu_2$)가 Arm 3 ($\mu_3 > \mu_2$)과 비슷하면:
- 분포들이 가까움 → KL small
- Samples로 구별하려면 많은 draws 필요
- 따라서 Arm 2를 자주 뽑아야 함 → regret 증가

### 하한의 의미: Adversarial View

Lai-Robbins bound는 다음을 말합니다:

**"가장 헷갈리는 상황"** (어떤 두 분포가 가장 비슷한가):
- 알고리즘이 arm을 많이 뽑아야 regret을 줄임
- 하지만 분포가 비슷하면 많이 뽑아도 구별 어려움
- ⟹ 하한이 $1 / D_{\text{KL}}$인 이유

---

## ✏️ 엄밀한 정의

### 정의 4.1 — 일관성 있는 알고리즘 (Consistent Algorithm)

알고리즘 $\pi$는 **일관성 있다** iff for every arm $k \neq k^*$ and every $\epsilon > 0$:

$$
\lim_{T \to \infty} \sup_{\mu \in \mathcal{M}} \mathbb{P}_\pi(\text{choose suboptimal } k \text{ infinitely often}) = 0
$$

또는 equivalently:
$$
\mathbb{E}_\pi[N_k(T)] = o(T) \quad \text{for all } k \neq k^*
$$

**직관**: "충분히 오래 실행하면 결국 최고 팔을 거의 항상 선택".

### 정의 4.2 — KL Divergence (1-D Bernoulli)

Bernoulli rewards (많은 실제 경우):
$$
D_{\text{KL}}(p \| q) = p \ln(p/q) + (1-p) \ln((1-p)/(1-q))
$$

일반 분포:
$$
D_{\text{KL}}(\nu_k \| \nu^*) = \mathbb{E}_{X \sim \nu_k}\left[\ln\frac{\nu_k(X)}{\nu^*(X)}\right]
$$

### 정의 4.3 — 대안 가설 (Alternative Hypothesis)

주어진 true instance $\nu = (\nu_1, \ldots, \nu_K)$에 대해, **alternative instance** $\nu'$는:
- 같은 optimal arm을 유지하되, 일부 분포 변경
- Example: $\nu_k \to \nu_k'$, $\mu_k' = \mu_k$ but $\nu_k' \neq \nu_k$

**핵심**: Alternative instance 하에서 정책의 behavior 비교로 lower bound 유도.

---

## 🔬 정리와 증명

### 정리 4.1 (Lai-Robbins Lower Bound — 1985)

**명제**: 모든 일관성 있는 알고리즘 $\pi$에 대해, 모든 $k \neq k^*$:

$$
\boxed{\liminf_{T \to \infty} \frac{\mathbb{E}_\pi[N_k(T)]}{\log T} \geq \frac{1}{D_{\text{KL}}(\nu_k \| \nu^*)}}
$$

따라서:
$$
R_T \geq \left(\sum_{k \neq k^*} \frac{\Delta_k}{D_{\text{KL}}(\nu_k \| \nu^*)}\right) \log T (1 - o(1))
$$

**증명 핵심 (Bretagnolle-Huber inequality)**:

**Step 1 — Change of Measure**

Alternative instance $\nu'$에서 최고 팔을 $k$로 바꾼 경우를 생각:
- Original: $\mu^* = \max_j \mu_j$, optimal arm $j^*$
- Alternative: same but arm $k$ becomes optimal

정책 $\pi$가 일관성 있으려면:
$$
\mathbb{P}_{\nu}(\text{arm } k \text{ not often chosen}) + \mathbb{P}_{\nu'}(\text{arm } j^* \text{ not often chosen}) > 0
$$

적어도 하나는 높아야 함.

**Step 2 — Kullback-Leibler Inequality**

두 확률 측도 $P, Q$에 대해:
$$
\mathbb{P}_Q\left(\ln\frac{dP}{dQ} > c\right) \leq \frac{D_{\text{KL}}(P \| Q) - c}{\text{exp}(c) - 1}
$$

(이를 응용하여 정책의 선택 확률과 실제 likelihood 비율 관계 분석)

**Step 3 — Lower Bound 유도**

arm $k$를 $n$ 번 뽑으면:

$$
\mathbb{P}_{\nu'}\left(\text{LRT rejects } \nu' \text{ in favor of } \nu\right) \geq 1 - 2\exp(-n \cdot D_{\text{KL}}(\nu_k \| \nu^*))
$$

(LRT = Likelihood Ratio Test)

일관성 조건 ($n = \mathbb{E}[N_k(T)]$) 하에서:

$$
2\exp(-\mathbb{E}[N_k(T)] \cdot D_{\text{KL}}(\nu_k \| \nu^*)) \geq \delta
$$

for some $\delta > 0$ (bounded away).

양변에 log:
$$
\mathbb{E}[N_k(T)] \geq \frac{\ln(2/\delta)}{D_{\text{KL}}(\nu_k \| \nu^*)} \sim \frac{\log T}{D_{\text{KL}}}
$$

$\square$

### 따름 정리 4.2 — 최악 하한

여러 대안들 (alternative instances)을 고려하면:

$$
R_T \geq \sum_{k \neq k^*} \frac{\Delta_k \log T}{D_{\text{KL}}(\nu_k \| \nu^*)} (1 - o(1))
$$

**해석**: Gap $\Delta_k$가 크면 (명확한 suboptimal), KL 커서 분자/분모 비율 낮음. Gap이 작으면, KL도 작음 (비슷 분포) → 높은 ratio → 높은 탐색 비용.

### 정리 4.3 — Asymptotic Optimality

UCB (Ch1-05) 같은 알고리즘은 Lai-Robbins bound를 달성:

$$
\mathbb{E}[N_k(T)] = \frac{\log T}{D_{\text{KL}}(\nu_k \| \nu^*)} + O(1)
$$

따라서 Lai-Robbins bound는 **tight** (달성 가능한 최선).

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — KL Divergence 계산 (Bernoulli)

```python
import numpy as np
from scipy.special import rel_entr

def kl_bernoulli(p, q):
    """KL(p || q) for Bernoulli."""
    if p == 0 or p == 1 or q == 0 or q == 1:
        if p == q: return 0.0
        return np.inf
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

# 예: 세 팔의 성공 확률
mu_true = np.array([0.5, 0.55, 0.7])
mu_star = mu_true.max()

print("KL divergences:")
for k in range(len(mu_true)):
    kl = kl_bernoulli(mu_true[k], mu_star)
    print(f"  D_KL(μ_{k}={mu_true[k]} || μ*={mu_star}) = {kl:.6f}")
    if k != np.argmax(mu_true):
        delta_k = mu_star - mu_true[k]
        print(f"    Δ_k = {delta_k}, Δ_k / D_KL = {delta_k / kl:.4f}")
```

**출력 예**:
```
D_KL(μ_0=0.5 || μ*=0.7) = 0.256
  Δ_0 = 0.2, Δ_0 / D_KL = 0.7813
D_KL(μ_1=0.55 || μ*=0.7) = 0.046
  Δ_1 = 0.15, Δ_1 / D_KL = 3.2609
```

→ Arm 1 (비슷: 0.55 vs 0.7)이 KL 작음 → regret coefficient 높음.

### 실험 2 — Lai-Robbins Lower Bound 수치

```python
# Regret lower bound: R_T ≥ (Σ_k Δ_k / D_KL) * log(T)
K, T = 3, 1000

# 계산
delta_k = np.array([0.2, 0.15, 0.0])  # gaps
kl_values = np.array([0.256, 0.046, np.inf])  # KL(μ_k || μ*)

# 유한 KL만 고려 (k ≠ k*)
lower_bound_coeff = 0.0
for k in range(K - 1):  # suboptimal only
    lower_bound_coeff += delta_k[k] / kl_values[k]

lower_bound = lower_bound_coeff * np.log(T)

print(f"Lai-Robbins lower bound:")
print(f"  Coefficient: {lower_bound_coeff:.4f}")
print(f"  For T={T}: R_T ≥ {lower_bound:.1f}")
print(f"  UCB target: R_T ≈ {lower_bound:.1f} (matched or close)")
```

### 실험 3 — 알고리즘의 Optimality Gap

```python
# ε-greedy vs Lai-Robbins bound
def eps_greedy_regret_coeff(mu_true, c):
    """Decaying ε-greedy with c."""
    mu_star = mu_true.max()
    delta_k = mu_star - mu_true
    return np.sum(delta_k[:-1] / (delta_k[:-1] ** 2 + 1e-10))  # O(Σ 1/Δ²)

def lai_robbins_coeff(mu_true):
    """Lai-Robbins lower bound coefficient."""
    mu_star = mu_true.max()
    delta_k = mu_star - mu_true
    kl_list = [kl_bernoulli(mu_true[k], mu_star) for k in range(len(mu_true) - 1)]
    return np.sum([delta_k[k] / kl_list[k] for k in range(len(mu_true) - 1)])

eps_coeff = eps_greedy_regret_coeff(mu_true, 1.0)
lr_coeff = lai_robbins_coeff(mu_true)

print(f"ε-greedy coefficient (O(Σ 1/Δ²)): {eps_coeff:.2f}")
print(f"Lai-Robbins coefficient: {lr_coeff:.2f}")
print(f"ε-greedy / LR: {eps_coeff / lr_coeff:.2f}x higher → suboptimal")
```

### 실험 4 — Information Theoretic Bound 시뮬레이션

```python
# 각 draw마다 optimal 판별 오류 확률
def error_prob_n_draws(n, kl):
    """P(mistakenly choose suboptimal after n draws, approx)."""
    return np.exp(-n * kl)

n_range = np.logspace(0, 3, 50)
kl_small = 0.05  # arm 1 (비슷)
kl_large = 0.3   # arm 0 (멀음)

prob_small = [error_prob_n_draws(n, kl_small) for n in n_range]
prob_large = [error_prob_n_draws(n, kl_large) for n in n_range]

import matplotlib.pyplot as plt
plt.figure(figsize=(10, 5))
plt.loglog(n_range, prob_small, label=f'KL={kl_small} (small)', marker='o')
plt.loglog(n_range, prob_large, label=f'KL={kl_large} (large)', marker='s')
plt.xlabel('Number of draws n')
plt.ylabel('Error probability')
plt.legend()
plt.title('Error Probability Decay: Informational Bound')
plt.grid()
plt.show()

# 작은 KL → 느린 decay → more draws needed to distinguish
```

---

## 🔗 실전 응용

### 1. 알고리즘 성능 평가

Lai-Robbins bound는 "최고의 가능성"이므로:
- 어떤 알고리즘이 bound에 가까우면 → nearly optimal
- 멀면 → improvement 가능

### 2. 문제 hardness 판정

두 bandit 문제를 비교할 때, coefficient $\sum_k \Delta_k / D_{\text{KL}}$ 크면 hard problem:
- Gap이 작거나
- 분포가 비슷하거나
- 둘 다

### 3. 샘플 복잡도 (Sample Complexity)

주어진 정확도 요구 시, Lai-Robbins bound로부터 필요한 samples 하한 추정.

---

## ⚖️ 가정과 한계

| 가정 | 논의 |
|------|------|
| **모든 일관성 알고리즘 대상** | Algorithm-independent 이론 강점, but doesn't constrain inconsistent (학습 실패) 알고리즘 |
| **$\liminf$ 기반** | Asymptotic bound; 작은 $T$에서는 looser 가능 |
| **KL divergence 가정** | Continuous distribution에도 적용, but discrete 분포는 다를 수 있음 |
| **Stationary** | Non-stationary 환경에는 확장 필요 |

---

## 📌 핵심 정리

$$\boxed{\liminf_{T \to \infty} \frac{\mathbb{E}[N_k(T)]}{\log T} \geq \frac{1}{D_{\text{KL}}(\nu_k \| \nu^*)}}$$

$$\boxed{R_T \geq \left(\sum_{k \neq k^*} \frac{\Delta_k}{D_{\text{KL}}(\nu_k \| \nu^*)}\right) \log T (1 - o(1))}$$

| 개념 | 역할 |
|------|------|
| **KL divergence** | 분포 구별의 hardness measure |
| **$\Delta_k$** | Optimality gap, 손실 크기 |
| **$\Delta_k / D_{\text{KL}}$** | Trade-off: 작은 gap + 비슷 분포 → 높은 탐색 cost |
| **Lai-Robbins bound** | 모든 일관성 알고리즘의 fundamental limit |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Bernoulli bandit에서 $\mu_k = 0.49, \mu^* = 0.50$인 경우, KL divergence를 계산하고, Lai-Robbins lower bound에서 이 팔을 $\Theta(\log T)$ 이상으로 뽑아야 하는 이유를 설명하라.

<details>
<summary>해설</summary>

**KL 계산**:
$$
D_{\text{KL}}(0.49 \| 0.50) = 0.49 \ln(0.49/0.50) + 0.51 \ln(0.51/0.50)
$$
$$
= 0.49 \cdot (-0.0204) + 0.51 \cdot (0.0198) = -0.00997 + 0.01009 \approx 0.00012
$$

매우 작음! → 두 분포가 거의 동일.

**Lower bound**:
$$
\mathbb{E}[N_k(T)] \geq \frac{\log T}{D_{\text{KL}}} \approx \frac{\log T}{0.00012} \approx 8333 \log T
$$

**해석**: 0.49와 0.50을 구별하려면 엄청 많은 samples 필요 (매우 비슷). 따라서 $\log T$조차도 큰 상수 $\times$. 정보 이론적으로 "error probability 지수 감소" 때문에, error를 제어하려면 매우 많은 sample. $\square$

</details>

### 문제 2 (심화)

두 Bernoulli bandit 문제를 비교하라:
- **Problem A**: $\mu = [0.1, 0.9]$ (큰 gap)
- **Problem B**: $\mu = [0.45, 0.55]$ (작은 gap)

각각의 Lai-Robbins lower bound coefficient를 계산하고, 어느 문제가 "harder"인지 논의하라. (Harder = 더 많은 samples 필요)

<details>
<summary>해설</summary>

**Problem A**: $\Delta = 0.8, D_{\text{KL}}(0.1 \| 0.9)$:

$$
D_{\text{KL}} = 0.1 \ln(0.1/0.9) + 0.9 \ln(0.9/0.1) = 0.1 \times (-2.197) + 0.9 \times 2.197 \approx 1.977
$$

Lower bound coefficient: $\Delta / D_{\text{KL}} = 0.8 / 1.977 \approx 0.40$

**Problem B**: $\Delta = 0.1, D_{\text{KL}}(0.45 \| 0.55)$:

$$
D_{\text{KL}} \approx 0.0178 \text{ (계산 생략)}
$$

Lower bound coefficient: $\Delta / D_{\text{KL}} = 0.1 / 0.0178 \approx 5.62$

**비교**: Problem B의 coefficient **훨씬 크다** (5.62 vs 0.40) → **Problem B가 harder**.

**직관**: 
- Problem A: 0.1과 0.9는 명확하게 다름, 적은 samples로 구별 가능
- Problem B: 0.45와 0.55는 매우 비슷, 많은 samples로도 구별 어려움

역설적으로 "작은 gap"이 더 많은 탐색을 요구. $\square$

</details>

### 문제 3 (논문 비평)

Lai & Robbins (1985) 논문에서 "index policy"를 제안했는데, 이는 다음 장 (Ch1-05, UCB)과 연결된다. Lai-Robbins lower bound가 UCB의 동기가 되는 이유를 설명하고, 두 방법의 철학적 차이를 논의하라. (Lai-Robbins는 이론이고 UCB는 구체 알고리즘)

<details>
<summary>해설</summary>

**Lai-Robbins Lower Bound**:
- 하향 하한: "모든 알고리즘이 **최소한** 이 정도는 탐색해야 한다"
- 정보 이론: KL divergence로 표현, hardness 형식화
- **메시지**: "gap과 KL divergence의 비율에 따라 팔을 다르게 탐색해야 한다"

**UCB (상향 전략)**:
- 각 팔의 신뢰 상한: $\text{UCB}_t(k) = \hat{\mu}_k + \sqrt{2\ln t / N_k(t)}$
- **아이디어**: 알 수 없는 $\Delta_k, D_{\text{KL}}$을 직접 추정하고, 신뢰도로 자동 조절
- 결과적으로 Lai-Robbins bound 달성

**철학적 연결**:

1. **Lai-Robbins (정보 관점)**:
   - "최소 $(\log T) / D_{\text{KL}}$번 탐색해야 함" → hardness 명시
   - 하지만 문제 구조 (gap, 분포) 사전 지식 가정

2. **UCB (실용 관점)**:
   - 분포의 KL 몰라도 됨
   - 표본으로 추정한 신뢰 반경이 **자동으로** hardness 인식
   - 결과: Lai-Robbins coefficient와 가깝게 수렴

**차이**: LR은 "필요 조건"(최소한), UCB는 "달성 방법"(이를 근처에서 구현). $\square$

</details>

---

<div align="center">

[◀ 이전: ε-greedy 와 그 한계](./03-epsilon-greedy.md) | [📚 README](../README.md) | [다음 ▶: Minimax vs Problem-dependent Regret](./05-minimax-vs-problem-dependent.md)

</div>
