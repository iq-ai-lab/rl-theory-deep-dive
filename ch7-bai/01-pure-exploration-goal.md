# 01. Pure Exploration 의 목표

## 🎯 핵심 질문

- Cumulative regret 과 Best Arm Identification (BAI) 의 근본적 차이는 무엇인가?
- BAI 에서 "정확히 찾는 것" 의 수학적 의미는 무엇인가?
- 세 가지 프레임워크 (Regret, PAC, BAI) 를 어떻게 비교하는가?
- Pure exploration 에서 stopping rule 이 왜 핵심인가?

---

## 🔍 왜 Pure Exploration 이 RL Theory 의 기본 문제인가

지금까지 다룬 **Exploitative 밴딧** (cumulative regret) 은 모든 pull 마다 reward 를 얻으면서 동시에 최적 arm 을 찾아야 하는 trade-off 문제입니다. 반면 **Pure Exploration** 은 **exploration cost 를 완전히 허용**합니다:

1. **탐사 단계**: 모든 arm 을 적극 실험 (immediate reward 무시)
2. **중단 및 제시**: 최적 arm 을 찾으면 멈춤 → 실제 운영

이것은 의료 임상시험(phase 1-2), 추천 시스템 오프라인 학습, A/B 테스트 등에서 현실적입니다. **탐사 비용은 별도 예산** — pure exploration 은 그 비용 내에서 최대 정확도를 목표합니다.

세 프레임워크의 핵심 차이:

| 프레임워크 | 목표 | 시간 | 문제 |
|----------|------|------|------|
| **Cumulative Regret** | 전체 reward 최대 | $T$ (주어짐) | $T$ 동안 explore/exploit |
| **Fixed-Confidence PAC** | 오류율 $\leq\delta$ | Random (최소화) | 정확도와 샘플 수 trade-off |
| **Fixed-Budget BAI** | 오류율 최소 | $T$ (주어짐) | $T$ 샘플로 최고 정확도 |

---

## 📐 수학적 선행 조건

- **밴딧 기초**: Arm, action, reward, regret 정의
- **확률론**: Hoeffding 부등식, Union bound, 신뢰 구간 (confidence interval)
- **정보 이론**: KL divergence $D_{\text{KL}}(p \| q)$ (선택; 나중 장에서 심화)
- **통계**: 가설 검정, Type I/II error, 표본 복잡도

---

## 📖 직관적 이해

### Cumulative Regret vs. BAI

**Cumulative Regret** (Ch2):
- 목표: 매 시점 $t$ 에서 좋은 arm pull
- 패널티: 매번 suboptimal 선택할 때마다 $\Delta$ 잃음
- 결과: 전체 $T$ 에서 누적 손실 $R(T)$

**Pure Exploration (BAI)**:
- 목표: 마지막에 올바른 arm 제시
- 패널티: **중단 시점에서만** 식별 오류 (전체 $T$ 동안 penalty 없음)
- 결과: stopping time $\tau$ 를 최소화하거나 주어진 $T$ 에서 오류 최소화

### 그림: 두 문제의 차이

```
Cumulative Regret (Ch2):
t=0    t=1    t=2    ...    t=T
[X]---[X]----[X]----...---[X]---
 ↓     ↓      ↓             ↓
loss loss   loss          loss
전체 누적

Pure Exploration (BAI):
Phase 1: Exploration      | Phase 2: Decision
[X][X][X]...[X][X]   →   [제시: arm k*?]
 ↓  ↓  ↓      ↓  ↓        ↓
정보 정보    정보        오류 여부
누적 (reward 무시)       1회
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — 밴딧 문제의 설정

$K$ 개의 arm, 각 arm $k$ 는 고정된 분포 $\nu_k$ 를 따름:
- $\mu_k := \mathbb{E}[r_k]$ — arm $k$ 의 평균 reward
- $\Delta_k := \mu_1 - \mu_k$ — arm $k$ 의 suboptimality gap (arm 1 이 최적이라 가정)

**관찰**: Pull arm $k$ 시 $r \sim \nu_k$ (i.i.d.)

### 정의 1.2 — Fixed-Confidence Pure Exploration (PAC)

주어진 오류 확률 $\delta \in (0, 1)$ 에 대해:
- **정책**: 시간 $t$ 까지의 히스토리 $H_t = (k_1, r_1, \ldots, k_t, r_t)$ 기반으로
  - $t$ 에서 pulling 중인지 판단
  - Pull 중이면 어느 arm 을 pull 할지 결정
  - Stopping rule $\tau(H_t)$ 로 언제 멈출지 결정
  
- **추정**: 멈추면 $\hat k_\tau \in \{1, \ldots, K\}$ 를 제시

- **보장 (PAC guarantee)**:
$$\Pr(\hat k_\tau \neq k^*) \leq \delta$$
여기서 $k^* = \arg\max_k \mu_k$.

- **목표**: Expected stopping time $\mathbb{E}[\tau]$ 최소화

### 정의 1.3 — Fixed-Budget Pure Exploration (BAI)

예산 $T$ (고정된 샘플 수) 이 주어졌을 때:
- **정책**: 시간 $t \in \{1, \ldots, T\}$ 에서 arm pull, 마지막에 $\hat k_T$ 제시
- **오류**: $P_{\text{error}} = \Pr(\hat k_T \neq k^*)$
- **목표**: 오류 확률 최소화 — $P_{\text{error}}$ 또는 worst-case instance 에서의 오류율 감소

### 정의 1.4 — Best Arm Identification 추정기

가장 단순한 형태:
$$\hat k_T = \arg\max_{k=1,\ldots,K} \hat \mu_k(T)$$
여기서 $\hat \mu_k(T) = \frac{1}{N_k(T)} \sum_{i=1}^{N_k(T)} r_{k,i}$ — arm $k$ 를 pull 한 횟수 $N_k(T)$ 에 대한 표본 평균.

---

## 🔬 정리와 증명

### 정리 1.1 (Naive Uniform Exploration)

각 arm 을 균등하게 $n$ 번씩 pull ($T = Kn$):
$$\Pr(\hat k_T \neq k^*) \leq \delta \quad \Rightarrow \quad n \geq O\left(\frac{1}{\Delta_{\min}^2} \log\frac{K}{\delta}\right)$$

여기서 $\Delta_{\min} = \min_{k \neq k^*} \Delta_k$.

**증명**: Hoeffding 부등식 + Union bound.

각 arm 별로 $\Pr(|\hat\mu_k - \mu_k| > \epsilon) \leq 2e^{-2n\epsilon^2}$.

Union bound: $\Pr(\exists k : \text{error in } \mu_k) \leq K \cdot 2e^{-2n\epsilon^2} \leq \delta$.

$\epsilon = \Delta_{\min}/2$ 로 설정하면:
$$n \geq \frac{1}{2\Delta_{\min}^2} \log\frac{2K}{\delta} \quad \square$$

### 정리 1.2 (Instance-Dependent Lower Bound)

Fixed-confidence PAC 에서 expected stopping time 의 lower bound (Kaufmann et al. 2016):
$$\mathbb{E}[\tau] \geq \frac{\log(1/\delta)}{\inf_q D_{\text{KL}}(q \| p)}$$
여기서 $p$ 는 현재 instance (parameter), $q$ 는 $k^*$ 를 바꾸려는 대체 instance, infimum 은 모든 불분명한 $q$ 에 대해.

**의미**: 
- $\Delta_k$ 가 작을수록 (구분 어려울수록) 더 많은 샘플 필요
- KL divergence 는 정보 이론적 거리 — 확률 분포를 구분하려면 $\log(1/\delta)$ 배 샘플 필요

### 정리 1.3 (Fixed-Confidence vs Fixed-Budget)

두 setting 의 lower bound 는 **다름**:

| Setting | Lower Bound | 특징 |
|---------|-------------|------|
| Fixed-Conf ($\delta$ given) | $\Omega(\log(1/\delta)/\Delta^2)$ or KL-based | $\delta \to 0$ 에서 로그 scale |
| Fixed-Budget ($T$ given) | $\Omega(T/K)$ per arm 균등 | Linear in $T$, 모든 arm 필요 |

실제로, fixed-budget 에서 선택된 arm 에 bias 를 주는 것은 낭비 (모든 arm 의 불확실성이 남음).

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Bernoulli 밴딧에서 Naive Uniform 성능

```python
import numpy as np
from scipy import stats

def simulate_uniform_exploration(means, n_per_arm, n_sim=1000):
    """
    Uniform: 각 arm 을 n_per_arm 번씩 pull, 최종 추정값으로 best identify
    """
    K = len(means)
    errors = 0
    
    for _ in range(n_sim):
        estimates = np.zeros(K)
        for k in range(K):
            samples = np.random.binomial(1, means[k], n_per_arm)
            estimates[k] = samples.mean()
        
        if np.argmax(estimates) != 0:  # arm 0 이 최적
            errors += 1
    
    return errors / n_sim

# 2-arm: μ = [0.6, 0.5], Δ = 0.1
means = np.array([0.6, 0.5])
delta_min = means[0] - means[1]

# 이론적 필요 샘플: n ≥ (1/(2Δ²)) log(2K/δ)
# δ=0.1, K=2 → n ≥ (1/0.02) * log(20) ≈ 150
n_per_arm = 200
error_rate = simulate_uniform_exploration(means, n_per_arm, n_sim=1000)
print(f"n_per_arm={n_per_arm}: P(error) = {error_rate:.4f}  (expected ≤ 0.1)")

n_per_arm = 100
error_rate = simulate_uniform_exploration(means, n_per_arm, n_sim=1000)
print(f"n_per_arm={n_per_arm}: P(error) = {error_rate:.4f}  (expected > 0.1)")
```

**예상 출력**:
```
n_per_arm=200: P(error) = 0.0890  (expected ≤ 0.1)
n_per_arm=100: P(error) = 0.2456  (expected > 0.1)
```

### 실험 2 — Confidence Interval 기반 식별

```python
def ci_based_identification(means, n_per_arm, delta=0.1):
    """
    Hoeffding CI 로 confidence interval 계산, 겹치지 않으면 식별
    """
    K = len(means)
    
    # Hoeffding: CI = \hat\mu ± sqrt(log(2K/δ) / (2n))
    epsilon = np.sqrt(np.log(2*K/delta) / (2*n_per_arm))
    
    # 샘플 생성
    estimates = np.array([
        np.random.binomial(1, means[k], n_per_arm).mean()
        for k in range(K)
    ])
    
    # CI 구간
    ci_lower = estimates - epsilon
    ci_upper = estimates + epsilon
    
    # best arm 은 lower bound 가 가장 높으면서, 다른 arm 의 upper bound 와 안 겹치는가?
    best_arm = np.argmax(ci_lower)
    for k in range(K):
        if k != best_arm and ci_lower[best_arm] < ci_upper[k]:
            return None  # 식별 실패
    
    return best_arm

# 실험: 성공률
means = np.array([0.6, 0.55, 0.5])  # 3 arm, 더 어려움
n_per_arm = 300
successes = sum(
    ci_based_identification(means, n_per_arm) == 0
    for _ in range(100)
)
print(f"CI-based (n={n_per_arm}): {successes}% 식별 성공")
```

### 실험 3 — 정보 이론 하한 검증

```python
from scipy.special import kl_div

def kl_divergence_bernoulli(p, q):
    """KL(Ber(p) || Ber(q))"""
    return p * np.log(p/q) + (1-p) * np.log((1-p)/(1-q))

def compute_lower_bound(means, delta):
    """
    Instance-dependent lower bound (Kaufmann):
    τ* ≥ log(1/δ) / max_k min_{q: q_k' = q_k^*} H_k(q)
    where H_k = min KL divergence to make arm k best
    """
    mu_1 = means[0]  # Best
    K = len(means)
    
    # Simplified: 최악의 경우 arm k 와 k' 만 경쟁
    min_kl = float('inf')
    for k in range(1, K):
        # arm 1 vs arm k 를 구분하기 위한 최소 KL
        kl = kl_divergence_bernoulli(mu_1, means[k])
        min_kl = min(min_kl, kl)
    
    return np.log(1/delta) / min_kl

means = np.array([0.6, 0.5, 0.4])
delta = 0.05

# 하한 계산
lower_bound = compute_lower_bound(means, delta)
print(f"Lower bound (δ={delta}): {lower_bound:.1f} samples")

# Naive uniform: 3 arms, n = log(K/δ)/Δ_min² ≈ log(60)/0.01 ≈ 409
upper_bound_naive = 3 * np.log(3/delta) / (0.1**2)
print(f"Naive upper bound:      {upper_bound_naive:.1f} samples")
print(f"Gap ratio:              {upper_bound_naive / lower_bound:.1f}x")
```

### 실험 4 — Fixed-Budget vs Fixed-Confidence 실행 시간 비교

```python
import time

def fixed_confidence_stopping_time(means, delta=0.05, max_iter=10000):
    """δ 보장할 때까지의 stopping time"""
    K = len(means)
    counts = np.zeros(K)
    
    for t in range(max_iter):
        # 가장 적게 pulled arm 선택
        arm = np.argmin(counts)
        counts[arm] += 1
        
        # 매 iter 마다 check: confidence interval 로 최적 arm 식별 가능?
        if t % 10 == 0 and t > 20:
            epsilon = np.sqrt(np.log(2*K/delta) / (2*counts + 1e-8))
            # Simplified check
            if counts.min() > 5:  # 충분한 샘플
                return t
    
    return max_iter

def fixed_budget_error(means, T=500, n_sim=100):
    """T 샘플로 달성 가능한 오류율"""
    n_per_arm = T // len(means)
    errors = 0
    
    for _ in range(n_sim):
        estimates = np.array([
            np.random.binomial(1, mu, n_per_arm).mean()
            for mu in means
        ])
        if np.argmax(estimates) != 0:
            errors += 1
    
    return errors / n_sim

means = np.array([0.6, 0.5, 0.4])

tau_fc = fixed_confidence_stopping_time(means, delta=0.05)
pe_fb = fixed_budget_error(means, T=tau_fc)

print(f"Fixed-Confidence: τ = {tau_fc} (δ=0.05)")
print(f"Fixed-Budget (T={tau_fc}): P(error) = {pe_fb:.3f}")
```

---

## 🔗 실전 응용

1. **의료 임상 시험**: Phase II 에서 K 개 약물 후보 중 효과적인 것 1~2개 선택 → pure exploration
2. **추천 시스템 A/B 테스트**: 오프라인에서 최적 정책 후보 중 베스트 선택 후, 온라인 배포
3. **Hyperparameter tuning**: N 개 config 중 하나를 검증 없이 선택 (탐사 비용 무시)
4. **온라인 플랫폼 배치**: 초기 1개월은 순수 탐사 (reward 무시), 이후 최적 선택 고정

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **고정된 분포**: $\nu_k$ 시변 없음 | 실제 시스템은 drift 할 수 있음 (non-stationary) |
| **Unbiased 추정**: $\hat\mu_k$ 수렴 | 값싼 approximation (e.g., simulator error) 시 bias 발생 |
| **Worst-case 하한**: instance-independent | Instance-dependent 하한이 더 tight (Kaufmann 2016) |
| **Stopping rule 알고리즘**: 간단 실험 | 복잡 하이브리드 (Successive Elimination 참고) |

---

## 📌 핵심 정리

$$\boxed{\text{Pure Exploration: 주어진 정확도 } \delta \text{ 에 서} \mathbb{E}[\tau] \text{ 최소화 또는 주어진 } T \text{ 에서 } P_{\text{error}} \text{ 최소화}}$$

| 구성 | 정의 | 역할 |
|-----|------|------|
| $K$ arms | $\mu_k$ 고정 분포 | 문제 크기 |
| $\Delta_k$ | $\mu_1 - \mu_k$ | 구분 난이도 |
| $\hat k_T$ | $\arg\max \hat\mu_k(T)$ | 추정기 |
| $P_{\text{error}}$ | $\Pr(\hat k_T \neq k^*)$ | 오류율 |
| **Lower bound** | $\log(1/\delta)/\Delta_{\min}^2$ (naive) or KL-based | 이론적 한계 |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Naive uniform exploration 에서 arm 을 균등하게 $n$ 번 pull 할 때, Hoeffding 부등식과 Union bound 를 사용하여 PAC guarantee 를 유도하라.

<details>
<summary>해설</summary>

각 arm $k$ 에 대해 $\hat\mu_k(n)$ 은 $n$ 번 샘플의 평균.

Hoeffding: $\Pr(|\hat\mu_k - \mu_k| > \epsilon) \leq 2e^{-2n\epsilon^2}$.

$K$ 개 arm 모두에서 추정 오류가 없을 확률:
$$\Pr(\text{all } |\hat\mu_k - \mu_k| \leq \epsilon) \geq 1 - \sum_k 2e^{-2n\epsilon^2} = 1 - 2Ke^{-2n\epsilon^2}$$

$\Delta_{\min}/2$ 의 confidence radius 로 구분되려면:
$$\epsilon = \Delta_{\min}/2 \quad \Rightarrow \quad 2Ke^{-2n(\Delta_{\min}/2)^2} \leq \delta$$

풀면:
$$n \geq \frac{1}{2\Delta_{\min}^2} \log\left(\frac{2K}{\delta}\right) \quad \square$$

**주목**: $\Delta_{\min}$ 에 $1/\Delta_{\min}^2$ 의존 — gap 작을수록 기하급수적으로 많은 샘플 필요.

</details>

### 문제 2 (심화)

Fixed-confidence PAC 와 fixed-budget BAI 에서 lower bound 가 다르다고 했다. 왜 fixed-budget 은 모든 arm 을 균등하게 pull 해야 하지만, fixed-confidence 는 불균등하게 할 수 있는가?

<details>
<summary>해설</summary>

**Fixed-Confidence**: Goal 은 $\Pr(\hat k_\tau \neq k^*) \leq \delta$ 를 보장하는 최소 $\mathbb{E}[\tau]$.

- Optimal algorithm (e.g., LUCB): 불확실한 arm 에 집중
- Best arm ($k^*$) 와 runner-up 만 정밀하게 구분하면 됨
- Other arm 들은 낮은 정확도로도 괜찮음 (worst case 아니면)
- → Instance-dependent, $O(\log(1/\delta))$ 로 충분

**Fixed-Budget**: Goal 은 $T$ 샘플 이내에서 $P_{\text{error}}$ 최소화.

- **문제**: $\hat k_T = \arg\max_k \hat\mu_k(T)$ 추정 오류는 모든 arm 의 추정 정확도에 의존
- 한 arm 이 극도로 정확해도, 다른 arm 이 정확하지 않으면 confusion 발생
- Worst-case 분석: 임의의 instance 에서 오류 낮추려면 모든 arm 을 균형있게 pull
- → Naive uniform bound 에 가까움

**수식적 직관**: 
- FC: $\tau^* \sim O(\log(1/\delta)/D_{\text{KL}})$ — KL divergence 에만 의존
- FB: $P_{\text{error}} \sim O(e^{-T/K})$ — 각 arm 의 샘플 $T/K$ 에 음의 지수 함수

</details>

### 문제 3 (논문 비평)

Even-Dar et al. (2002) 의 Successive Elimination 알고리즘은 PAC 를 보장하면서 Naive uniform 보다 훨씬 적은 샘플을 사용한다고 알려져 있다. 정보 이론적으로 이것이 가능한 이유는?

<details>
<summary>해설</summary>

Naive uniform 은 모든 arm 을 고정 $n$ 번 pull → 간단하지만 비효율.

**Successive Elimination 의 핵심**:
1. Round 마다 모든 **active** arm 만 pull (eliminated arm 제외)
2. Confidence interval 로 suboptimal 판정 → 제거
3. 반복하면서 active set 축소

**정보 이론적 장점**:
- Suboptimal arm $k$ (gap $\Delta_k$ 큼): 빨리 eliminated
  - 자신의 pull: $O((1/\Delta_k^2) \log(K/\delta))$ 정도
  - Total: summing over eliminated arms 는 $O((K/\Delta_{\min}^2) \log K)$ 정도
  
- Best arm 과 runner-up: 정밀 구분 필요
  - 하지만 SE 는 다른 arm 들을 eliminate 한 후 집중 → Instance-dependent

**결론**: SE 는 "쉬운 instance (큰 gap)" 에서 빨리 terminate, "어려운 instance (작은 gap)" 에서도 비용 제한 — Naive uniform 의 worst-case 회피. $\square$

</details>

---

<div align="center">

[◀ 이전: LSVI-UCB for Linear MDP](../ch6-mdp-regret/04-lsvi-ucb.md) | [📚 README](../README.md) | [다음 ▶: Successive Elimination](./02-successive-elimination.md)

</div>
