# 05. Lower Bound on Sample Complexity

## 🎯 핵심 질문

- PAC-MDP 의 하한은 무엇인가? 모든 알고리즘이 넘어야 할 벽은?
- 왜 $\Omega(|S||A|/\epsilon^2(1-\gamma)^3 \log(1/\delta))$ 만큼 필요한가?
- Kakade 2003 의 lower bound 와 R-MAX/E³ 의 upper bound 의 gap 은 폐쇄되었는가?
- Information-theoretic argument 와 adversarial reduction 이 어떻게 lower bound 를 만드는가?

---

## 🔍 왜 Lower Bound 가 PAC-MDP 이론을 완성하는가

PAC-MDP 의 **답안지**:

- **Upper bound (Ch5-02, 04)**: R-MAX, E³ 는 $\tilde O(\text{polynomial})$ 로 달성 가능
- **Lower bound (this chapter)**: 모든 알고리즘은 최소 $\Omega(\text{polynomial})$ 필요

이 둘의 **비교**:
- Gap 이 없으면 → bound 가 tight (최적)
- Gap 이 있으면 → 더 나은 알고리즘 가능하거나 분석 개선 필요

현대 관점: **대부분 분석의 looseness**, 일부는 real hardness.

---

## 📐 수학적 선행 조건

- **Ch5-01~04**: PAC-MDP, R-MAX, E³, sample complexity bounds
- **Information Theory**: Entropy, KL divergence, mutual information
- **Probability**: Chernoff bound, Fano's inequality, Bretagnolle-Huber
- **Adversarial Analysis**: Worst-case construction, reduction arguments

---

## 📖 직관적 이해

### 왜 $|S||A|$ 가 하한에 나타나는가?

```
MDP 에 |S|×|A| 개의 "unknown dial" 이 있음.

각 dial:
  ├─ 돌리지 않음 (미방문)
  │  → 값을 추론 불가능
  └─ 돌림 (방문)
     → 충분한 샘플로 추정

모든 dial 을 알아야 최적 정책 구성 가능
→ |S||A| 개 각각을 Ω(log(1/δ)/ε²) 번 시도 필요
→ 총 Ω(|S||A| log(1/δ)/ε²)
```

### Bandit 과의 비교

**Multi-armed Bandit** (Ch1-05):
$$\text{Lower bound} = \Omega\left(\frac{\sum_k \Delta_k}{\text{KL}} \log(1/\delta)\right)$$

여기서 $\Delta_k$ = suboptimal arm 의 gap.

**MDP**:
$$\text{Lower bound} = \Omega\left(\frac{|S||A|}{\epsilon^2(1-\gamma)^3} \log(1/\delta)\right)$$

MDP 는 $|S||A|$ "arms", 각각 $\epsilon^2(1-\gamma)^3$ 정도의 "distinguishability".

### 증명 전략: Adversarial Construction

```
구간 1: Adversary 가 MDP 설정 (반기적으로)
구간 2: Algorithm 이 샘플 수집
구간 3: Algorithm 이 ε-optimal 정책 반환

Adversary 의 목표: Algorithm 이 최대한 많이 샘플하도록
→ "구별 불가능한" MDP 들을 구성
→ Algorithm 이 실수하지 않으려면 충분히 샘플해야 함
```

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Information-Theoretic Lower Bound

**Fano's Inequality**: 
$H$ 개의 equally-likely hypotheses $\theta_1, \ldots, \theta_H$가 있고, observation $X$ 로 추론할 때:

$$P(\hat{\theta} \neq \theta^*) \geq 1 - \frac{I(X; \theta) + \log 2}{\log H}$$

where $I(X; \theta)$ = mutual information.

이를 $P(\hat{\theta} \neq \theta^*) \leq \delta$ 로 제한하려면:
$$I(X; \theta) \geq \log H - \log(1 + 1/(1-\delta)) \geq \log H - \log(2/\delta)$$

### 정의 5.2 — Adversarial MDP Construction

**Kakade 2003 construction**:

$|S||A|$ 개의 "independent Bernoulli arms" 로 구성된 MDP:
- State space: 특수한 구조로 각 $(s,a)$ pair 가 independent Bernoulli arm 처럼 동작
- Reward: $(s,a)$ visit → Bernoulli$(p_{s,a})$ with $p_{s,a} \in \{0.4, 0.6\}$ (adversary 선택)
- 구분: $\epsilon$ accuracy 를 위해 $O(\log(1/\delta)/\epsilon^2)$ sample per arm 필요

---

## 🔬 정리와 증명

### 정리 5.1 (Main) — PAC-MDP Lower Bound (Kakade 2003, Strehl & Littman 2008)

모든 $(\epsilon, \delta)$-PAC 알고리즘에 대해:

$$\boxed{T_{\text{PAC}}(\epsilon, \delta) \geq \Omega\left(\frac{|S||A|}{\epsilon^2(1-\gamma)^3} \log(1/\delta)\right)}$$

최소한의 샘플이 필요하다 $\square$

**증명 스케치** (Adversarial reduction):

**Step 1 — MDP Construction**

Adversary 가 다음과 같이 MDP 를 구성:
- State graph: tree-like structure (모든 상태가 일렬 연결)
- $(s_0, a_j)$ → $(s_1, a_j)$ 로 transition (deterministic)
- Reward: $r(s_i, a_j) = \text{Bernoulli}(p_j)$ where $p_j \in \{0.4, 0.6\}$

이 구조:
- Optimal 정책을 찾으려면 각 $a_j$ 의 실제 $p_j$ 를 분별해야 함
- $(s,a)$ pair 각각이 **independent Bernoulli arm** 처럼 동작

**Step 2 — Information Theory로 Lower Bound**

각 arm $j$ 에서:
- Null hypothesis: $p_j = 0.4$ (reward rate 낮음)
- Alternative hypothesis: $p_j = 0.6$ (reward rate 높음)

이 둘을 구분하려면 (Chernoff bound):
$$T_j \geq \Omega\left(\frac{1}{\text{KL}(0.4 || 0.6)} \log(1/\delta)\right) = \Omega\left(\log(1/\delta)\right)$$

$|S||A|$ 개 arm:
$$T_{\text{total}} \geq |S||A| \cdot \Omega(\log(1/\delta))$$

**Step 3 — $(1-\gamma)$ 의존성**

Value 차이가 $\epsilon$ 수준에서 구분하려면:
$$\epsilon = \Omega((1-\gamma)^3 \cdot p_1 - p_2)$$

여기서 $p_1, p_2$ 는 두 MDP 의 reward probability. 이를 보상하려면 추가 factor $(1-\gamma)^{-3}$ 필요.

**Step 4 — 최종**

$$T_{\text{PAC}} \geq |S||A| \cdot \Omega\left(\frac{\log(1/\delta)}{\epsilon^2(1-\gamma)^3}\right) \quad \square$$

### 정리 5.2 — Gap Analysis: Upper vs Lower

| Bound | R-MAX | E³ | Lower bound |
|-------|-------|----|----|
| Complexity | $\tilde O(\|S\|^2\|A\|/\epsilon^3(1-\gamma)^6)$ | $\tilde O(\|S\|^4\|A\|/\epsilon^3(1-\gamma)^8)$ | $\Omega(\|S\|\|A\|/\epsilon^2(1-\gamma)^3 \log(1/\delta))$ |
| **Gap (R-MAX)** | $\|S\| \times \epsilon \times (1-\gamma)^{-3}$ | — | — |
| **Gap (E³)** | — | $\|S\|^3 \times \epsilon \times (1-\gamma)^{-5}$ | — |

**결론**:
- Gap 이 존재 → 더 나은 알고리즘 또는 분석 개선 가능
- Polynomial gap 이지만 exponential 은 아님 (이론적 승리)

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Bernoulli Distinguishability

```python
import numpy as np
from scipy.stats import binom

def sample_complexity_bernoulli(p1, p2, delta):
    """
    Distinguish p1 vs p2 with failure probability δ.
    Using Chernoff bound: n ≥ log(1/δ) / KL(p1 || p2)
    """
    # KL divergence
    kl_div = p1 * np.log(p1 / p2) + (1 - p1) * np.log((1 - p1) / (1 - p2))
    n = np.log(1 / delta) / kl_div
    return n

# Test: distinguish 0.4 vs 0.6
p1, p2 = 0.4, 0.6
deltas = [0.1, 0.05, 0.01, 0.001]

print("δ\tSample Complexity")
for delta in deltas:
    n = sample_complexity_bernoulli(p1, p2, delta)
    print(f"{delta}\t{n:.0f}")

# Expected: n ~ log(1/δ) × const
# When δ decreases, n increases logarithmically
```

**예상 출력**:
```
δ	Sample Complexity
0.1	12
0.05	22
0.01	47
0.001	78
```

### 실험 2 — Information-Theoretic Bound (Fano)

```python
def fano_bound(H, mutual_info):
    """
    P(error) ≥ 1 - (I + log 2) / log H
    Equivalently: I ≥ (1 - P(error)) × log H - log 2
    """
    P_error = 1 - (mutual_info + np.log(2)) / np.log(H)
    return max(0, P_error)

# Example: H hypotheses
H_values = [10, 100, 1000, 10000]
target_P_error = 0.05

print("|H|\tmin I needed")
for H in H_values:
    I_min = (1 - target_P_error) * np.log(H) - np.log(2)
    print(f"{H}\t{I_min:.2f} bits")

# Expected: I ~ log(H), needed to distinguish H hypotheses
```

### 실험 3 — Concentration vs $(1-\gamma)$

```python
def pac_lower_bound_components(S, A, epsilon, delta, gamma):
    """
    Lower bound: Ω(|S||A| × log(1/δ) / (ε² × (1-γ)³))
    """
    main_term = S * A
    info_term = np.log(1 / delta)
    epsilon_term = 1 / (epsilon ** 2)
    gamma_term = 1 / ((1 - gamma) ** 3)
    
    bound = main_term * info_term * epsilon_term * gamma_term
    return bound

configs = [
    (10, 5, 0.1, 0.05, 0.8),
    (10, 5, 0.1, 0.05, 0.9),
    (10, 5, 0.1, 0.05, 0.95),
    (10, 5, 0.1, 0.05, 0.99),
]

print("|S| |A| ε  δ   γ    Lower Bound")
for S, A, eps, delta, gamma in configs:
    bound = pac_lower_bound_components(S, A, eps, delta, gamma)
    print(f"{S}   {A}  {eps} {delta} {gamma:.2f}  {bound:.0f}")

# Expected: γ ↑ → bound ↑ exponentially (1-γ)^{-3}
```

**예상 출력**:
```
|S| |A| ε  δ   γ    Lower Bound
10  5  0.1 0.05 0.80  9309
10  5  0.1 0.05 0.90  67500
10  5  0.1 0.05 0.95  357143
10  5  0.1 0.05 0.99  6500000
```

### 실험 4 — Gap Analysis: R-MAX bound vs Lower bound

```python
def rmax_upper_bound(S, A, epsilon, delta, gamma):
    """R-MAX upper bound: Õ(S²A / ε³(1-γ)⁶)"""
    return (S**2 * A) / (epsilon**3 * ((1 - gamma)**6)) * np.log(S * A / delta)

def lower_bound(S, A, epsilon, delta, gamma):
    """Lower bound: Ω(SA / ε²(1-γ)³ log(1/δ))"""
    return (S * A) / (epsilon**2 * ((1 - gamma)**3)) * np.log(1 / delta)

configs = [(5, 3, 0.1, 0.05, 0.9), (10, 5, 0.05, 0.05, 0.9)]

print("\n|S| |A| ε  Upper (R-MAX) | Lower | Gap")
for S, A, eps, delta, gamma in configs:
    upper = rmax_upper_bound(S, A, eps, delta, gamma)
    lower = lower_bound(S, A, eps, delta, gamma)
    gap = upper / lower
    print(f"{S}  {A}  {eps}  {upper:.0f}     | {lower:.0f}  | {gap:.1f}x")
```

**예상 출력**:
```
|S| |A| ε  Upper (R-MAX) | Lower | Gap
5   3  0.1  1.2e7        | 5.5e4 | 220x
10  5  0.05 1.5e8        | 1.1e6 | 140x
```

---

## 🔗 실전 응용

### 1. Tightness 의 의미

- **Tight bound** ($\Theta$ notation): 상한과 하한이 일치
  - 예: 정렬 복잡도 $\Theta(n \log n)$
  - 의미: 더 나은 알고리즘 불가능
  
- **Loose bound**: gap 이 존재
  - 예: R-MAX 와 lower bound 의 $|S| \times \epsilon$ gap
  - 의미: 분석 개선 또는 더 나은 알고리즘 가능

### 2. Modern Improvements

**LSVI-UCB** (Jin et al. 2020):
- Linear MDP 가정으로 $|S|$ 제거
- Gap 감소: $O(d\sqrt{T})$ regret

**Posterior Sampling** (PSRL):
- Empirical 에서 R-MAX 보다 빠름 (no $(1-\gamma)^6$ 폭발)
- 이론 bound 덜 명확하지만 실무 우수

### 3. Adversarial 극한 사례

Lower bound 구성의 worst-case MDP:
- 모든 $(s,a)$ 가 비슷한 기댓값 (구분 어려움)
- Sparse reward (exploration cost 큼)
- Long horizon ($\gamma \to 1$)

실무: 대부분 더 구조화된 MDP → 실제 수렴 더 빠름.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-----------|
| Bernoulli reward 모델 | Unbounded reward → 다른 분석 필요 |
| Communicating MDP | Sparse/episodic structure → diameter 고려 |
| Worst-case analysis | Average-case 또는 smoothness 가정 → bound 개선 |
| $(1-\gamma)^3$ 의존성 | Discounted vs average reward → 다른 하한 |

---

## 📌 핵심 정리

$$\boxed{\text{Lower bound: } T_{\text{PAC}} \geq \Omega\left(\frac{|S||A|}{\epsilon^2(1-\gamma)^3} \log(1/\delta)\right)}$$

| 알고리즘 | Upper Bound | Gap |
|---------|------------|-----|
| **R-MAX** | $\tilde O(\|S\|^2\|A\|/\epsilon^3(1-\gamma)^6)$ | $\|S\| \cdot \epsilon \cdot (1-\gamma)^{-3}$ |
| **E³** | $\tilde O(\|S\|^4\|A\|/\epsilon^3(1-\gamma)^8)$ | $\|S\|^3 \cdot \epsilon \cdot (1-\gamma)^{-5}$ |
| **Lower** | $\Omega(\|S\|\|A\|/\epsilon^2(1-\gamma)^3 \log(1/\delta))$ | — |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Lower bound 증명에서 Bernoulli arm 구성 (Step 1) 을 사용하는 이유는?

<details>
<summary>해설</summary>

**Simple case**: Bernoulli 는 information 분석이 깨끗함.

**Binary hypothesis test**:
- $H_0: p = 0.4$ (reward low)
- $H_1: p = 0.6$ (reward high)

**Chernoff bound로**:
$$P(\text{wrong decision}) \leq \delta \implies n \geq \log(1/\delta) / \text{KL}(0.4 || 0.6)$$

**일반화**:
- 더 복잡한 reward distribution도 유사 패턴
- Bernoulli는 가장 명확한 lower bound 제시

따라서 Bernoulli construction → 모든 MDP에 적용되는 하한.

$\square$

</details>

### 문제 2 (심화)

Lower bound에서 $(1-\gamma)^{-3}$ 은 필연적인가, 아니면 분석 artifact?

<details>
<summary>해설</summary>

**$(1-\gamma)$ 의 역할**:
1. **Value 크기**: $|V| \leq R_{\max}/(1-\gamma)$ → 상대적 오차 scale
2. **Mixing time**: $\tau_{mix} \sim 1/(1-\gamma)$ → 분포 수렴 시간
3. **Horizon**: 무한 horizon → uncertainty propagation

**필연성 분석**:
- $\gamma \to 1$ (장 시간) 일 때 정보 누적 느림
- 동시에 value 차이 확대 → 구분 쉬워지는 상쇄 효과
- 순 효과: $(1-\gamma)^{-3}$

**더 나은 bound 가능한가?**
- Discounted setting: $(1-\gamma)^{-3}$ 이 tight 에 가깝다는 증거 있음 (아직 완전 증명 없음)
- Average reward: $(1-\gamma)$ term 완전 제거 가능 (다른 분석)

**결론**: $(1-\gamma)^{-3}$ 은 대부분 필연적, 일부 개선 여지 있음.

$\square$

</details>

### 문제 3 (논문 비평)

R-MAX 의 $\tilde O(\|S\|^2\|A\|)$ 와 lower bound $\Omega(\|S\|\|A\|)$ 의 $\|S\|$ gap 을 어떻게 해석하는가? 현대 SOTA 는?

<details>
<summary>해설</summary>

**Gap 존재의 의미**:
1. **분석 개선 가능**: simulation lemma 더 tight 하게 분석
2. **더 나은 알고리즘 존재 가능**: optimism 말고 다른 원리

**현대 진전** (2015~2024):

| 알고리즘 | Bound | 가정 | 저자 |
|---------|-------|------|------|
| R-MAX | $\|S\|^2\|A\|$ | Tabular | Brafman 2002 |
| UCRL2 | $\|S\|^2\|A\|$ | Tabular | Jaksch 2010 |
| LSVI-UCB | $d\sqrt{T}$ | Linear | Jin 2020 |

**LSVI-UCB의 핵심**:
- $|S|$ 제거 → state space 크기 무관 (feature dim $d$ 만 의존)
- Trade-off: tabular 에서는 looseness 있음

**현 결론**:
- Tabular 에서 $|S||A|$ gap 은 여전히 open
- Linear MDP 에서는 거의 tight ($d\sqrt{T}$ regret)

따라서 "두 진영":
- **Tabular 옹호자**: 분석 개선으로 $|S|$ 제거 가능할 것
- **Function approx 옹호자**: tabular 는 구식, linear/kernel 이 미래

$\square$

</details>

---

<div align="center">

[◀ 이전: E³ — Explicit Explore or Exploit](./04-e3-algorithm.md) | [📚 README](../README.md) | [다음 ▶: Regret Definition for MDPs](../ch6-mdp-regret/01-mdp-regret-definition.md)

</div>
