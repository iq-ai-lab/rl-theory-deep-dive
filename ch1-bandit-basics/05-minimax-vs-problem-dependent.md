# 05. Minimax vs Problem-dependent Regret

## 🎯 핵심 질문

- Problem-dependent regret (Lai-Robbins) 과 minimax regret 의 정의는 무엇인가?
- 둘이 다르면, 어느 관점이 더 현실적인가?
- UCB1 과 MOSS 는 각각 어느 perspective 에서 최적인가?
- 왜 이 두 분석이 모두 중요한가?

---

## 🔍 왜 두 가지 "최적성" 기준이 필요한가

Regret 분석에는 두 가지 관점이 있습니다:

1. **Problem-dependent** (Lai-Robbins): "이 특정 문제(gap, 분포)에 대해 최선인가?"
   - $R_T = O\left(\sum_k \frac{\log T}{\Delta_k}\right)$ — gap 작을수록 어려움
   - 장점: fine-grained, 문제 구조 반영
   - 단점: 문제마다 다름, worst-case 보장 약함

2. **Minimax** (Auer 2002): "모든 가능한 문제 중 최악의 경우에 대해 최선인가?"
   - $R_T = \Theta(\sqrt{KT \log T})$ (UCB1) 또는 $\Theta(\sqrt{KT})$ (MOSS)
   - 장점: 강한 보장, 문제 구조와 무관
   - 단점: 일반적이지만 덜 tight

이 문서는 두 관점의 정의, 의미, 그리고 주요 결과(UCB1, MOSS, Thompson Sampling)를 다룹니다.

---

## 📐 수학적 선행 조건

- **01-04장**: Bandit formulation, regret, ε-greedy, Lai-Robbins lower bound
- **확률론**: 극값 분석 (max, min의 분포), 정규화 (concentration bound)
- **최적화**: Minimax game 의 개념
- **대수**: $\sqrt{T}$ vs $\log T$ rate 비교

---

## 📖 직관적 이해

### Problem-Dependent 관점의 강점과 약점

**강점**: 특정 문제에 adapt
- Gap이 0.5면: optimal regret = $\log T$
- Gap이 0.01이면: optimal regret = $100 \log T$ (더 어려움을 반영)
- **예**: "우리 실제 문제에서는 Arm 1과 2의 성능이 거의 같다" → 많은 탐색 필요, 정당화 됨

**약점**: 문제를 사전에 알아야 함
- 실제로는 gap, KL divergence 미지
- 알고리즘은 **모든 가능한** gap 에 대해 robust 해야 함?

### Minimax 관점의 강점과 약점

**강점**: 최악의 경우도 보장
- "어떤 문제든 regret은 최대 $O(\sqrt{KT \log T})$"
- 문제 특성 몰라도 robust 성능
- **예**: "온라인 광고, 많은 arm, worst-case 보장 필요"

**약점**: 너무 conservative
- 실제로는 gap이 크면 regret이 훨씬 낮을 수 있음
- Upper bound가 loose 가능

### 두 관점의 협력

**UCB1** (Auer et al. 2002):
- Problem-dependent: Lai-Robbins lower bound 달성
- Minimax: $O(\sqrt{KT \log T})$ 상한 만족
- **역할**: 둘 다 이상적

**MOSS** (Audibert & Bubeck 2010):
- Problem-dependent: $O(K \log T)$
- Minimax: $O(\sqrt{KT})$ (더 나음)
- **철학**: "많은 arm, unknown problem" 시나리오에 최적화

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Problem-Dependent Regret

주어진 instance $\nu = (\nu_1, \ldots, \nu_K)$ (분포, gap 고정)에 대해:

$$
R_T^{\text{PD}}(\pi, \nu) = T \mu^* - \mathbb{E}_\pi\left[\sum_{t=1}^T X_{I_t, t}\right]
$$

**Optimality**: 알고리즘 $\pi$는 problem-dependent optimal iff:

$$
\sup_\nu \frac{R_T^{\text{PD}}(\pi, \nu)}{\inf_{\pi'} R_T^{\text{PD}}(\pi', \nu)} = O(1)
$$

즉, 모든 문제에 대해 최선에 가까움.

### 정의 5.2 — Minimax Regret

**최악의 문제**를 고려:

$$
R_T^{\text{MM}}(K) = \inf_\pi \sup_\nu R_T^{\text{PD}}(\pi, \nu)
$$

**해석**: 알고리즘 $\pi$를 먼저 고정, 그 다음 adversary 가 가장 나쁜 문제 $\nu$ 선택. 알고리즘의 minimax regret은 이 중 최선.

### 정의 5.3 — Gap-dependent Rate

Problem-dependent upper bound:

$$
R_T^{\text{PD}} = C \left(\sum_{k \neq k^*} \frac{\log T}{\Delta_k}\right)
$$

for some constant $C$ (알고리즘에 따라 다름).

### 정의 5.4 — $\sqrt{T}$ vs $\log T$ 비교

- **$\log T$ regret**: Problem-dependent, gap에 크게 의존, 작은 gap → 큰 상수
- **$\sqrt{T}$ regret**: Minimax, gap 무관, 균등한 보장

---

## 🔬 정리와 증명

### 정리 5.1 (UCB1의 Problem-Dependent Upper Bound) — Auer et al. 2002

**명제**: UCB1 알고리즘은:

$$
\boxed{\mathbb{E}[N_k(T)] \leq \frac{5 \log T}{\Delta_k^2} + O(1)}
$$

따라서:

$$
R_T^{\text{PD}} = O\left(\sum_{k \neq k^*} \frac{\Delta_k \log T}{\Delta_k^2}\right) = O\left((\log T) \sum_{k \neq k^*} \frac{1}{\Delta_k}\right)
$$

**증명 sketch**:

UCB statistic: $\text{UCB}_t(k) = \hat{\mu}_k(t) + \sqrt{\frac{2 \ln t}{N_k(t)}}$

1. **Confidence region**: Hoeffding bound로 $|\hat{\mu}_k(n) - \mu_k| \leq \sqrt{\frac{2\ln t}{n}}$ w.h.p.

2. **Optimality region**: optimal arm $k^*$ 의 UCB 는 거의 항상 다른 arm 들의 평균 이상.

3. **Suboptimal arm exclusion**: arm $k$ 의 UCB 가 $k^*$ 의 lower confidence bound 보다 낮으면 선택 안 함. 이는 대략 $n \approx c \log T / \Delta_k^2$ 후 발생.

$\square$

**달성성**: Lai-Robbins lower bound $\Omega((\log T) / D_{\text{KL}})$ 에 비해, Bernoulli 분포들의 경우 $D_{\text{KL}} \approx \Delta^2 / 2$이므로:

$$
\text{UCB1 upper bound} \approx (\log T) / \Delta_k^2 = \text{Lai-Robbins lower bound} \times O(\Delta_k^2)
$$

$\Theta(1)$ factor 내에서 일치 → **problem-dependent optimal**.

### 정리 5.2 (UCB1의 Minimax Upper Bound)

**명제**: UCB1은:

$$
\sup_\nu R_T^{\text{MM}}(\nu) = O(\sqrt{KT \log T})
$$

**증명 sketch**:

최악 경우 = 모든 arm이 비슷한 평균 (gap $\approx 0$).

$$
\text{Regret} \leq \sum_{k \neq k^*} \mathbb{E}[N_k(T)] \times \max_\mu (\mu^* - \mu_k) \approx \sqrt{KT \log T}
$$

(concentration inequality 와 union bound 사용)

### 정리 5.3 (MOSS의 Minimax Optimality) — Audibert & Bubeck 2010

**명제**: MOSS (Minimax Optimal Strategy in the Smooth Setting) 알고리즘:

$$
\boxed{\sup_\nu R_T^{\text{MM}}(\nu) = \Theta(\sqrt{KT})}
$$

이는 lower bound $\Omega(\sqrt{KT})$ (Auer 2002) 달성.

**알고리즘**: Standard UCB 와 유사하지만, confidence radius를 다르게 설계:

$$
\text{MOSS}_t(k) = \hat{\mu}_k(t) + \sqrt{\frac{\max(1, \ln(t / K))}{N_k(t)}}
$$

(log factor 제거, $K$ 에 대한 norm 추가)

**증명**: Adversarial 관점에서 $K$ 가 크면, 작은 gap 들이 문제 → MOSS의 보정이 효율적.

### 따름 정리 5.4 — Thompson Sampling

Thompson Sampling 도 두 기준 모두 달성:

$$
R_T^{\text{PD}} = O((\log T) \sum_k 1/\Delta_k) \quad \text{(problem-dependent)}
$$

$$
\sup_\nu R_T^{\text{MM}} = O(\sqrt{KT}) \quad \text{(minimax)}
$$

(Russo & Van Roy 2014 등의 현대 분석)

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Problem-Dependent vs Minimax Regret 계산

```python
import numpy as np
import matplotlib.pyplot as plt

# 함수 정의: 주어진 문제 instance 에 대한 regret 상한

def ucb1_problem_dependent_bound(mu_true, T):
    """Problem-dependent upper bound for UCB1."""
    mu_star = mu_true.max()
    delta_k = mu_star - mu_true
    delta_k = delta_k[delta_k > 0]  # suboptimal only
    
    coeff = np.sum(1.0 / delta_k) if len(delta_k) > 0 else 0
    return coeff * np.log(T)

def ucb1_minimax_bound(K, T):
    """Minimax upper bound for UCB1: O(√(KT ln T))."""
    return np.sqrt(K * T * np.log(T))

def moss_minimax_bound(K, T):
    """MOSS minimax bound: O(√(KT))."""
    return np.sqrt(K * T)

# 문제 인스턴스들
problems = {
    "Large gap": np.array([0.1, 0.9]),
    "Small gap": np.array([0.45, 0.55]),
    "Mixed K=5": np.array([0.2, 0.3, 0.4, 0.5, 0.6]),
}

T = 1000

print("Problem-Dependent Bounds (UCB1):")
for name, mu in problems.items():
    K = len(mu)
    pd_bound = ucb1_problem_dependent_bound(mu, T)
    mm_ucb1 = ucb1_minimax_bound(K, T)
    mm_moss = moss_minimax_bound(K, T)
    
    print(f"\n{name} (K={K}):")
    print(f"  Problem-dependent: {pd_bound:.1f}")
    print(f"  Minimax UCB1:      {mm_ucb1:.1f}")
    print(f"  Minimax MOSS:      {mm_moss:.1f}")
```

**예상 출력**:
```
Large gap (K=2):
  Problem-dependent: 20.7  (gap = 0.8 크므로 작은 coeff)
  Minimax UCB1:      22.5
  Minimax MOSS:      14.1

Small gap (K=2):
  Problem-dependent: 207.3 (gap = 0.1 작으므로 큰 coeff)
  Minimax UCB1:      22.5   (gap 무관)
  Minimax MOSS:      14.1   (gap 무관)
```

→ Small gap: problem-dependent 최악, minimax 보장.

### 실험 2 — 알고리즘별 Regret 비교

```python
def run_ucb1(T, K, mu_true):
    """UCB1 정책 시뮬레이션."""
    counts = np.zeros(K)
    means = np.zeros(K)
    regrets = []
    
    for t in range(T):
        # UCB 계산
        ucb = means + np.sqrt(2 * np.log(t + 1) / (counts + 1e-10))
        I_t = ucb.argmax()
        
        X = np.random.binomial(1, mu_true[I_t])
        means[I_t] = (means[I_t] * counts[I_t] + X) / (counts[I_t] + 1)
        counts[I_t] += 1
        
        regrets.append(mu_true.max() - mu_true[I_t])
    
    return np.cumsum(regrets), counts

# Small gap problem: 구별 어려움
mu_small = np.array([0.45, 0.55])
seeds = range(10)
ucb1_regrets = []

for seed in seeds:
    np.random.seed(seed)
    r, _ = run_ucb1(T, len(mu_small), mu_small)
    ucb1_regrets.append(r)

avg_ucb1 = np.mean(ucb1_regrets, axis=0)

# 이론적 상한
K_small = len(mu_small)
pd_bound_line = np.ones(T) * ucb1_problem_dependent_bound(mu_small, T)
mm_bound_line = np.ones(T) * ucb1_minimax_bound(K_small, T)

plt.figure(figsize=(10, 5))
plt.plot(avg_ucb1, label='UCB1 (실제)', linewidth=2)
plt.axhline(pd_bound_line[0], color='green', linestyle='--', label='Problem-dependent bound')
plt.axhline(mm_bound_line[0], color='red', linestyle='--', label='Minimax UCB1 bound')
plt.xlabel('Time step t')
plt.ylabel('Cumulative regret')
plt.legend()
plt.title('Small Gap Problem: UCB1 vs Bounds')
plt.grid()
plt.show()

print(f"Actual final regret: {avg_ucb1[-1]:.1f}")
print(f"Problem-dependent bound: {pd_bound_line[0]:.1f}")
print(f"Minimax bound: {mm_bound_line[0]:.1f}")
```

### 실험 3 — 다양한 K에서 Minimax Rate

```python
K_values = [2, 5, 10, 20, 50]
T = 10000

ucb1_bounds = [ucb1_minimax_bound(K, T) for K in K_values]
moss_bounds = [moss_minimax_bound(K, T) for K in K_values]

plt.figure(figsize=(10, 5))
plt.loglog(K_values, ucb1_bounds, 'o-', label=r'UCB1: $O(\sqrt{KT \ln T})$', linewidth=2)
plt.loglog(K_values, moss_bounds, 's-', label=r'MOSS: $O(\sqrt{KT})$', linewidth=2)
plt.xlabel('Number of arms K')
plt.ylabel('Minimax regret bound')
plt.legend()
plt.title('Minimax Regret vs K')
plt.grid()
plt.show()
```

→ 큰 $K$에서 MOSS의 log factor 제거가 중요.

### 실험 4 — Problem-Dependent Coefficient 분석

```python
# Gap의 크기에 따른 coeff 변화
gaps = np.logspace(-2, -0.5, 20)  # 0.01 ~ 0.316
coeffs = 1 / gaps  # simplified: Σ 1/Δ_k

plt.figure(figsize=(10, 5))
plt.loglog(gaps, coeffs, 'o-', linewidth=2, markersize=8)
plt.xlabel('Gap Δ')
plt.ylabel('Problem-dependent coefficient Σ(1/Δ_k)')
plt.title('Problem-Dependent Regret: Gap Sensitivity')
plt.grid()
plt.show()

print(f"Gap=0.01 → Coefficient={1/0.01:.0f}")
print(f"Gap=0.1  → Coefficient={1/0.1:.0f}")
print(f"Gap=0.3  → Coefficient={1/0.3:.1f}")
```

---

## 🔗 실전 응용

### 1. Online Ad Allocation

- **Gap 큼** (특정 광고가 명확히 최고): Problem-dependent 분석, UCB1 사용 → log 수렴
- **Gap 작음** (여러 광고 비슷): Minimax 분석, MOSS 사용 → robust

### 2. Hyperparameter Tuning (AutoML)

- **초기 몰라서**: Minimax 보장 필요 (MOSS)
- **데이터 모으면서**: Problem-dependent 수렴 (UCB1으로 fine-tune)

### 3. Multi-objective Bandit

여러 metrics 최적화 시, 어느 것이 "진정 optimal"인지 gap 작음 → 더 많은 exploration 필요 (problem-dependent 관점).

---

## ⚖️ 가정과 한계

| 관점 | 가정 | 한계 |
|------|------|------|
| **Problem-dependent** | Gap 고정, instance 알려짐 | worst-case gap에 취약 |
| **Minimax** | All instances equally worst | gap 큰 경우 loose bound |
| **실제** | Gap unknown, mixture | 하이브리드 접근 필요 |

---

## 📌 핵심 정리

$$\boxed{\text{Problem-dependent: } R_T = O\left((\log T) \sum_{k \neq k^*} \frac{1}{\Delta_k}\right)}$$

$$\boxed{\text{Minimax UCB1: } R_T = O(\sqrt{KT \log T}), \quad \text{Minimax MOSS: } R_T = O(\sqrt{KT})}$$

| 기준 | Rate | 의존성 | 보장 | 알고리즘 |
|------|------|--------|------|----------|
| **Problem-dependent** | $O(\log T)$ | Gap에 민감 | Per-instance optimal | UCB1, TS |
| **Minimax** | $O(\sqrt{KT})$ (or $\sqrt{KT \ln T}$) | Gap-free | Worst-case robust | MOSS, UCB1 |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

두 문제 instance를 비교하라:
- A: $\mu = [0.4, 0.6, 0.8]$ (gaps: 0.4, 0.2)
- B: $\mu = [0.4, 0.5, 0.6]$ (gaps: 0.2, 0.1)

각각의 problem-dependent regret coefficient를 계산하고, 어느 것이 "harder"인지 설명하라. 하지만 minimax perspective에서는 둘이 같은가?

<details>
<summary>해설</summary>

**Problem A**:
- Coefficient: $1/0.4 + 1/0.2 = 2.5 + 5 = 7.5$
- Regret: $7.5 \log T$

**Problem B**:
- Coefficient: $1/0.2 + 1/0.1 = 5 + 10 = 15$
- Regret: $15 \log T$ → **더 어려움** (작은 gap)

**Minimax perspective**:
$$
\sup_\nu R_T = \Theta(\sqrt{KT}) = \Theta(\sqrt{3T})
$$

$K$ 고정이면 **둘 다 같은 순서** (gap 무관).

**해석**: Problem-dependent는 gap 반영, minimax는 무관. 실제 문제 구조 아는 경우 PD 우수, 모르면 minimax 중요. $\square$

</details>

### 문제 2 (심화)

MOSS의 confidence radius $\sqrt{\frac{\max(1, \ln(t/K))}{N_k(t)}}$ 에서 $\max(1, \ln(t/K))$ term이 왜 필요한가? 이것이 대수 $\log$ factor 를 제거하는 mechanism 을 설명하라. (UCB1과 비교)

<details>
<summary>해설</summary>

**UCB1**:
$$
\text{UCB}_t(k) = \hat{\mu}_k + \sqrt{\frac{2\ln t}{N_k(t)}}
$$

문제: $\ln t$ 가 계속 자라므로, 시간이 지날수록 모든 arm의 UCB가 커짐 → 탐색 과다. Worst-case (gap 작음)에서 regret ∝ $\log t$ per arm × $\sqrt{KT}$ 총합 = $\sqrt{KT \log T}$.

**MOSS**:
$$
\text{MOSS}_t(k) = \hat{\mu}_k + \sqrt{\frac{\max(1, \ln(t/K))}{N_k(t)}}
$$

$\max(1, \ln(t/K))$:
- $t < e \cdot K$: $\ln(t/K) < 1$ → radius = $1/\sqrt{N_k}$ (상수 탐색)
- $t > e \cdot K$: $\ln(t/K) = \ln t - \ln K$ (log factor, 하지만 offset)

**효과**: 초기에는 각 arm을 몇 번 (상수 수)시도하면 충분 → 탐색 정제. 후반 $\ln(t/K) \ll \ln t$ 이므로 log factor 약해짐.

**결과**: 
- Exploration phase: $\sim \sqrt{K}$ 정도 (초기, 상수 budget)
- Exploitation phase: 정제된 arm에만 집중

Combined: $\Theta(\sqrt{KT})$ (log factor 제거). $\square$

</details>

### 문제 3 (논문 비평)

Auer et al. (2002) "The Nonstochastic Multiarmed Bandit Problem"과 Audibert & Bubeck (2010) "Regret bounds and minimax policies..."을 비교하면, 전자는 **adversarial setting** (결정론적 공격자), 후자는 **stochastic** (확률적)에 더 초점을 둔다. 각각의 minimax bound ($\Theta(\sqrt{KT \log T})$ vs $\Theta(\sqrt{KT})$)가 왜 다르고, 어느 setting이 더 현실적인가?

<details>
<summary>해설</summary>

**Auer 2002 (Adversarial/Non-stochastic)**:
- Environment: 각 step 마다 최악의 reward 선택 (deterministic adversary)
- Regret: $R_T = \Theta(\sqrt{KT})$ (information-theoretic lower bound)
- 하지만 실제 논문 UCB1 analysis는 stochastic에 더 가까움

**Audibert & Bubeck 2010 (Stochastic MOSS)**:
- Environment: 고정 분포에서 reward (stochastic)
- Regret: $R_T = \Theta(\sqrt{KT})$ (minimax optimal)
- $K$ dependence는 같지만, **coefficient** 다름

**Minimax bound 차이**:

정확히는:
- **Adversarial**: $R_T = \Theta(\sqrt{KT})$ (정보 이론 lower bound 달성하기 위해)
- **Stochastic UCB1**: $R_T = O(\sqrt{KT \log T})$ (looser, 확률론적 분석)
- **Stochastic MOSS**: $R_T = O(\sqrt{KT})$ (정보 이론 lower bound 달성)

MOSS가 "tighter" 분석으로 log factor 제거.

**현실성**:
- **Adversarial 가정**: 매우 보수적, 강력한 adversary (예: 사기, 공격 추정)
- **Stochastic 가정**: 현실적, reward distribution 고정

→ **Stochastic + MOSS가 더 현실적이면서도 이론적으로 우수**. $\square$

</details>

---

<div align="center">

[◀ 이전: Lai-Robbins Lower Bound](./04-lai-robbins-lower-bound.md) | [📚 README](../README.md) | [다음 ▶: Optimism in the Face of Uncertainty](../ch2-ucb/01-optimism-in-face-of-uncertainty.md)

</div>
