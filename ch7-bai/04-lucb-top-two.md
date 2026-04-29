# 04. LUCB · Top-two Thompson Sampling

## 🎯 핵심 질문

- LUCB (Lower Upper Confidence Bound) 는 SE 를 어떻게 개선하는가?
- 왜 "best" 와 "runner-up" 두 개만 비교하면 충분한가?
- Top-two Thompson Sampling (TS) 은 무엇인가, 왜 instance-optimal 이라 불리는가?
- 두 알고리즘이 도달할 수 있는 lower bound 는?

---

## 🔍 왜 LUCB 와 Top-two TS 가 BAI 의 최종 형태인가

**Successive Elimination** 은 논리적이고 이해하기 쉽지만, 모든 arm 을 round 마다 pull 하여 (worst-case) $K$ 배 낭비합니다. **LUCB** (Kalyanakrishnan et al. 2012) 와 **Top-two Thompson Sampling** (Russo 2020) 은 다음 통찰:

1. **최적 arm 식별에는 best 와 runner-up 만 필요** — 다른 arm 은 이미 명백히 suboptimal
2. **적응적 할당** — 불확실한 두 개 arm 에만 집중
3. **Instance-Optimal**: KL divergence 기반 lower bound 달성 가능

이것이 현재 알려진 **fixed-confidence BAI 의 거의 최적 알고리즘**입니다.

---

## 📐 수학적 선행 조건

- **CH7-01~03**: Pure Exploration, SE, Fixed-Conf vs Fixed-Budget, instance-dependent bound
- **정보 이론**: KL divergence, entropy
- **Thompson Sampling**: Beta 분포, posterior sampling
- **확률론**: Poisson approximation, martingale (선택)

---

## 📖 직관적 이해

### LUCB: Lower & Upper Confidence Bound 에 의한 비교

**핵심 아이디어**:
1. **현재 estimate** $\hat\mu_k$ 와 **confidence radius** $r_k = \sqrt{\log(t/\delta) / (2n_k)}$
2. **Optimism**: best arm (estimate) 선택, runner-up 과 비교만
3. **Exploration**: best 와 runner-up 중 하나 pull (balanced)

```
Round t:
μ̂₁ + r₁  ────[=====]─────  best arm 1
         ┌──────────────┐
μ̂₂ + r₂  ────[====]──────  runner-up arm 2
         └──────────────┘
         └─── confidence 겹침?

겹치면 둘 다 pull (구분 안 됨)
안 겹치면 best 는 selected ✓
```

### Top-two TS: Thompson Sampling 으로 adaptive

**아이디어**:
1. 각 arm 의 posterior (e.g., Beta) 에서 sample: $\theta_k \sim \text{posterior}_k$
2. 샘플한 $K$ 개 값 중 top-2 선택: $i_1 = \arg\max_k \theta_k$, $i_2 = \arg\max_{k \neq i_1} \theta_k$
3. 둘 중 **random 하나** pull (50% 각각)

```
Posterior 분포:
arm 1: ▓▓▓▓▓▓▓ (narrow, high)
arm 2: ▓▓▓▓▓▓▓▓▓ (wider, medium)
arm 3: ▓▓▓ (narrow, low)

Sample θ₁ ~ Posterior₁
Sample θ₂ ~ Posterior₂
Sample θ₃ ~ Posterior₃

Top-2: {θ₁, θ₂} → 둘 다 뽑을 확률 높음
arm 3 은 낮은 확률로만 뽑음
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — LUCB Algorithm (Kalyanakrishnan et al. 2012)

**입력**: 오류 확률 $\delta$, discount factor $\beta = 1$

**초기화**: 각 arm 을 한 번씩 pull

**알고리즘**:
```
for round t = K+1, K+2, ...:
  
  // 1. Confidence radius
  for k = 1, ..., K:
    nₖ(t) ← arm k 의 pull 횟수 (so far)
    r_k(t) ← √(log(t/δ) / (2nₖ(t)))
    μ̂ₖ(t) ← 표본 평균
  
  // 2. Best and runner-up
  ĩ ← arg max_k (μ̂ₖ(t) + r_k(t))  // optimistic best
  j̃ ← arg max_{k≠ĩ} (μ̂ₖ(t) + r_k(t))  // runner-up
  
  // 3. Elimination rule (optional)
  if μ̂ĩ(t) + r̃ĩ(t) > μ̂ⱼ̃(t) + rⱼ̃(t) + 2rⱼ̃(t):
    active ← active \ {j̃}  // j̃ 는 명백히 suboptimal
  
  // 4. Pulling
  if |active| == 1:
    return active
  
  // 둘 다 pull
  pull arm ĩ
  pull arm j̃

return final arm
```

### 정의 4.2 — Top-two Thompson Sampling (Russo 2020)

**입력**: 오류 확률 $\delta$, prior $\text{Beta}(\alpha_0, \beta_0)$ per arm

**알고리즘**:
```
for round t = 1, 2, ...:
  
  // 1. Posterior sampling
  for k = 1, ..., K:
    θₖ ← sample from posterior_k(data so far)
    // 예: Beta(α₀ + wins_k, β₀ + losses_k)
  
  // 2. Top-2 선택
  i₁ ← arg max_k θₖ
  i₂ ← arg max_{k≠i₁} θₖ
  
  // 3. 중단 조건 (optional)
  if confidence 충분:  // posterior 의 lower bound 비교
    return i₁
  
  // 4. Random pull (50% 각)
  if Bernoulli(0.5) == 1:
    pull arm i₁
  else:
    pull arm i₂

return arm with max posterior mean
```

### 정의 4.3 — Instance-Optimal Sample Complexity

정책 $\pi$ 가 $(\epsilon, \delta)$-PAC 를 만족하면:
$$\mathbb{E}_\pi[\tau] \geq \frac{\log(1/\delta)}{H^*_\pi}$$

**Instance-Optimal**: 어떤 정책이 lower bound 를 달성:
$$\mathbb{E}[\tau] = \frac{\log(1/\delta)}{H^*} + o(\log(1/\delta))$$

---

## 🔬 정리와 증명

### 정리 4.1 (LUCB 의 PAC Guarantee)

LUCB 알고리즘은:
$$\Pr(\text{identified arm} \neq k^*) \leq \delta$$
를 만족하고, sample complexity 는:
$$\mathbb{E}[\tau] = O\left(\sum_{k \neq k^*} \frac{\log(1/\delta)}{\Delta_k}\right)$$

**증명 스케치**:

1. **Best arm 은 절대 제거 안 됨** (optimistic upper bound 로 보호)
2. **Suboptimal arm 제거**: runner-up (다음 좋은 arm) 과 비교해서만 제거
   - Arm $j$ (suboptimal) 제거 조건: 어떤 arm $k'$ 에 대해
   $$\hat\mu_j + r_j < \hat\mu_{k'} - r_{k'} - 2r_{k'}$$
   
   높은 확률로, $k' = k^*$ 인 경우 이 조건 만족 → 제거

3. **Sample complexity**: Arm $j$ 제거에 필요한 샘플
   $$n_j \leq C \cdot \frac{\log(1/\delta)}{\Delta_j \cdot D_{\text{KL}}(\mu_j, \mu_{k'})}$$
   (더 정밀한 KL 기반 분석)

4. **총합**: Summing over all arms:
   $$\sum_j n_j = O\left(\sum_{j \neq k^*} \frac{\log(1/\delta)}{\Delta_j}\right) \quad \square$$

### 정리 4.2 (Top-two TS 의 Instance-Optimality — Russo 2020)

Fixed-Confidence 하에서, Top-two Thompson Sampling 은:
$$\mathbb{E}[\tau] = \frac{\log(1/\delta)}{H^*} + o(\log(1/\delta))$$
를 달성하며, $H^* = \min_{q: q \text{ alt}} \sum_k D_{\text{KL}}(\mu_k || q_k)$.

**의미**: 이론적 하한을 (상수 인수 내에) 달성 → **instance-optimal**.

**증명 핵심** (Russo 논문):
- TS 의 posterior 는 true 분포로 수렴 (확률 1)
- Top-2 sampling 은 "best 와 runner-up" 정확히 구분하는 데 충분
- Martingale 분석 + optional stopping theorem 으로 stopping time 의 하한 유도

### 정리 4.3 (LUCB vs Top-two TS vs SE 의 비교)

| 알고리즘 | Sample Complexity | 특징 | 최적성 |
|---------|------------------|------|--------|
| **SE** | $O((K/\Delta_{\min}^2) \log K)$ | 모든 arm 균등 | Instance-indep |
| **LUCB** | $O(\sum_j \log(1/\delta)/\Delta_j)$ | Best-runner 집중 | Near-optimal |
| **Top-2 TS** | $\frac{\log(1/\delta)}{H^*}(1+o(1))$ | Posterior sampling | Instance-optimal |

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — LUCB 시뮬레이션

```python
import numpy as np
from scipy.stats import binom

def lucb_algorithm(means, delta, max_rounds=10000):
    """LUCB 알고리즘 실행"""
    K = len(means)
    k_star = np.argmax(means)
    
    counts = np.zeros(K)
    sums = np.zeros(K)
    
    # 초기화: 각 arm 한 번
    for k in range(K):
        r = np.random.binomial(1, means[k], 1)[0]
        counts[k] += 1
        sums[k] += r
    
    for t in range(K, max_rounds):
        # Confidence radius
        mu_hat = sums / (counts + 1e-8)
        r = np.sqrt(np.log(t / delta) / (2 * counts + 1e-8))
        
        # Best and runner-up
        ucb = mu_hat + r
        best_idx = np.argmax(ucb)
        
        # Runner-up (best 제외)
        ucb_copy = ucb.copy()
        ucb_copy[best_idx] = -np.inf
        runner_up_idx = np.argmax(ucb_copy)
        
        # Elimination rule (optional)
        if mu_hat[best_idx] + r[best_idx] > mu_hat[runner_up_idx] + r[runner_up_idx] + 2*r[runner_up_idx]:
            # runner_up 제거 (예시로 비활성화 수도 있음)
            pass
        
        # Pull both
        for idx in [best_idx, runner_up_idx]:
            reward = np.random.binomial(1, means[idx], 1)[0]
            counts[idx] += 1
            sums[idx] += reward
        
        # Stopping rule (CI 확인)
        if t % 100 == 0 and t > K:
            final_mu = sums / counts
            final_arm = np.argmax(final_mu)
            if final_arm == k_star:
                # High confidence
                all_ci_good = all(
                    final_mu[k_star] - r[k_star] > final_mu[j] + r[j]
                    for j in range(K) if j != k_star
                )
                if all_ci_good:
                    return t, final_arm
    
    return max_rounds, np.argmax(sums / counts)

# 실험
means = np.array([0.6, 0.55, 0.5])
delta = 0.05

times = []
for _ in range(100):
    t, arm = lucb_algorithm(means, delta)
    times.append(t)

avg_time = np.mean(times)
print(f"LUCB (δ={delta}):")
print(f"  Avg stopping time: {avg_time:.0f}")
```

### 실험 2 — Top-two TS 시뮬레이션

```python
from scipy.stats import beta as beta_dist

def top_two_ts(means, delta, max_rounds=10000):
    """Top-two Thompson Sampling"""
    K = len(means)
    k_star = np.argmax(means)
    
    alpha = np.ones(K) + 1  # Prior: Beta(2, 2) ~ Uniform
    beta = np.ones(K) + 1
    
    for t in range(1, max_rounds):
        # Posterior sampling
        theta = np.array([
            np.random.beta(alpha[k], beta[k])
            for k in range(K)
        ])
        
        # Top-2
        top_idx = np.argsort(theta)[-2:][::-1]
        i1, i2 = top_idx[0], top_idx[1]
        
        # Stopping (approximate)
        if t % 50 == 0 and t > 50:
            mu_est = alpha / (alpha + beta)
            # Simplified: check if best is clearly separated
            if mu_est[k_star] - 0.01 > mu_est[i2] + 0.01:
                return t, k_star
        
        # Random pull (50-50)
        if np.random.rand() < 0.5:
            r = np.random.binomial(1, means[i1], 1)[0]
            if r == 1:
                alpha[i1] += 1
            else:
                beta[i1] += 1
        else:
            r = np.random.binomial(1, means[i2], 1)[0]
            if r == 1:
                alpha[i2] += 1
            else:
                beta[i2] += 1
    
    return max_rounds, np.argmax(alpha / (alpha + beta))

# 실험
means = np.array([0.6, 0.55, 0.5])
delta = 0.05

ts_times = []
for _ in range(100):
    t, arm = top_two_ts(means, delta)
    ts_times.append(t)

avg_ts_time = np.mean(ts_times)
print(f"Top-two TS (δ={delta}):")
print(f"  Avg stopping time: {avg_ts_time:.0f}")
```

### 실험 3 — 세 알고리즘 비교 (SE, LUCB, TS)

```python
def compare_algorithms(means, delta):
    """SE, LUCB, TS 의 sample complexity 비교"""
    
    # 이론적 하한
    kl_best = 0.0217  # Approximate KL for Δ=0.1
    fc_lower = np.log(1/delta) / kl_best
    
    # SE 이론적 상한
    K = len(means)
    delta_min = means[0] - means[1]
    se_upper = K * np.log(K/delta) / (delta_min**2)
    
    # 측정된 값들
    se_time, _ = successive_elimination(means, delta, n_sim=50)  # CH7-02 함수
    lucb_times = [lucb_algorithm(means, delta)[0] for _ in range(50)]
    ts_times = [top_two_ts(means, delta)[0] for _ in range(50)]
    
    print(f"Means: {means}, δ={delta}")
    print(f"\n     | Theory | Measured | Ratio")
    print(f"-----|--------|----------|-------")
    print(f"SE   | {se_upper:.0f}  | {se_time:.0f}   | {se_time/se_upper:.2f}x")
    print(f"LUCB | ≈{fc_lower:.0f}  | {np.mean(lucb_times):.0f}   | {np.mean(lucb_times)/fc_lower:.2f}x")
    print(f"TS   | {fc_lower:.0f}  | {np.mean(ts_times):.0f}   | {np.mean(ts_times)/fc_lower:.2f}x")

compare_algorithms(np.array([0.6, 0.5]), delta=0.05)
```

### 실험 4 — Instance Sensitivity (Gap 에 따른 변화)

```python
def gap_sensitivity():
    """Gap 이 작을수록 LUCB/TS 상대 이점 증가"""
    delta = 0.05
    gaps = [0.3, 0.2, 0.1, 0.05]
    
    print("Gap | SE est.  | LUCB/TS est. | Ratio (SE/LUCB)")
    print("----|----------|--------------|----------------")
    
    for gap in gaps:
        means = np.array([0.5 + gap/2, 0.5 - gap/2])
        
        # SE 이론: O(K/Δ²)
        se_est = 2 * np.log(2/delta) / (gap**2)
        
        # LUCB/TS: O(log(1/δ)/Δ)
        lucb_est = np.log(1/delta) / gap
        
        print(f"{gap:.2f} | {se_est:.0f}     | {lucb_est:.0f}       | {se_est/lucb_est:.1f}x")

gap_sensitivity()
```

---

## 🔗 실전 응용

1. **온라인 A/B 테스트**: LUCB 또는 Top-2 TS
   - 여러 variant 중 최적 선택
   - Best & runner-up 에 집중 → 다른 variant 관심 X

2. **추천 알고리즘 평가**: Top-2 TS
   - Posterior 는 자연스러운 불확실성 표현
   - Beta-Bernoulli 결합으로 간단 구현

3. **의약품 효능 평가**: LUCB + Elimination
   - Safety threshold 로 효과 없는 약 빨리 탈락
   - Best 와 runner-up 경쟁만

4. **Hardware/Software Config 선택**: Fixed-budget variant
   - Test 비용 제한 → 오류 최소화
   - Top-2 집중

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **Best arm 유일** | Tie-breaking (두 개 best) 는 별도 처리 필요 |
| **Independent samples** | Batched feedback, censoring (실패 시 stop) |
| **Known error prob $\delta$** | Adaptive $\delta$ 도 가능하지만 복잡 |
| **Thompson Sampling 의 Beta prior** | 다른 분포 (Gaussian, Exponential) 는 다른 posterior |

---

## 📌 핵심 정리

$$\boxed{\text{LUCB/Top-2 TS: Best \& Runner-up 만 비교} \Rightarrow \mathbb{E}[\tau] = \frac{\log(1/\delta)}{H^*}(1+o(1)) \text{ Instance-Optimal}}$$

| 알고리즘 | Pull Strategy | 정지 조건 | 최적성 |
|---------|--------------|---------|--------|
| **SE** | All active | CI 확인 | log(K) 오버헤드 |
| **LUCB** | Best + Runner | Pairwise 제거 | Near-optimal |
| **Top-2 TS** | Best + Runner (TS) | Posterior 기반 | Instance-optimal |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

LUCB 에서 "best arm" 과 "runner-up" 을 선택할 때, optimistic estimate $\hat\mu_k + r_k$ 를 사용하는 이유는 무엇인가? 단순 표본 평균 $\hat\mu_k$ 를 쓰면 안 되는가?

<details>
<summary>해설</summary>

**Optimism 의 필요성**:

만약 단순 $\hat\mu_k$ 사용:
- 최적 arm $k^*$ 이 불운하게 샘플링 되면 낮은 estimate
- Suboptimal arm 이 운 좋게 높은 estimate
- → Best arm 을 놓칠 수 있음 (regret 증가)

**UCB 의 역할**:
- $\hat\mu_k + r_k$ 는 "k 가 최적일 가능성 있는 최악" 의 상한
- 높은 확률로 true $\mu_k$ 이상
- 모든 arm 에 fair chance 제공 → 최적 arm 놓치지 않음

**예시** (2 arm):
```
Round 1: μ̂₁ = 0.4 (2 번 pull, 1 번 성공)
         μ̂₂ = 0.5 (2 번 pull, 1 번 성공)
         
Simple: arm 2 > arm 1 (착각!)
UCB:    μ̂₁ + r₁ = 0.4 + 0.3 = 0.7
        μ̂₂ + r₂ = 0.5 + 0.3 = 0.8
        여전히 arm 2 >... 하지만 confidence 덜함 → 모두 pull 계속
```

**결론**: Optimism 은 exploration bonus → 최적 arm 보호 $\square$

</details>

### 문제 2 (심화)

Top-two Thompson Sampling 에서, 왜 **random 선택** (50% 확률로 $i_1$ 또는 $i_2$ pull) 을 하는가? 항상 best (가장 높은 sampled $\theta$) 를 pull 하면 안 되는가?

<details>
<summary>해설</summary>

**Always-best 의 문제**:

만약 항상 top-1 만 pull:
- Posterior mean 이 true mean 으로 수렴 (확률 1)
- 하지만 **runner-up 의 불확실성이 줄어들지 않음**
- Best 와 runner-up 구분이 느림

**Random 선택의 이점**:

Top-2 중 50-50:
- Best 도 당연히 자주 pull (높은 posterior)
- Runner-up 도 충분히 pull (둘 다 경쟁)
- → 빠르게 "누가 정말 best 인지" 확인

**정보 이론적 관점**:

Kullback-Leibler divergence:
$$D_{\text{KL}}(\text{Ber}(p), \text{Ber}(q))$$
는 **두 확률을 구분하는 비용**.

- Always-best: 정보가 best 로 편중 → 구분 느림
- Random: 균형잡힌 정보 → 빠른 구분

**Russo 2020 에서의 증명**:
Top-2 random 이 정확히 "best vs runner-up" 의 KL divergence 만 필요함을 보임. 다른 arm 은 샘플할 필요 없음 (posterior 로 자동 제거).

</details>

### 문제 3 (논문 비평)

LUCB (Kalyanakrishnan 2012) 와 Top-two TS (Russo 2020) 모두 "runner-up 과의 비교" 를 강조한다. 그런데 왜 SE (Even-Dar 2002) 는 모든 arm 을 비교했는가? 당시 (2002년) 이 아이디어가 없었나?

<details>
<summary>해설</summary>

**역사적 배경**:

1. **Even-Dar et al. 2002 (SE)**:
   - 목표: PAC 첫 구현, 단순하고 정확한 알고리즘
   - 모든 arm 을 균등하게 (pairwise elimination) → **개념 명확**
   - Sample complexity: $O((K/\epsilon^2) \log(K/\delta))$ — 첫 PAC 상한

2. **Kalyanakrishnan et al. 2012 (LUCB)**:
   - 10년 경과, 정보 이론적 lower bound 가 더 정밀해짐
   - KL divergence 기반 하한 발견 → "runner-up만 필요"
   - Instance-dependent 분석 → $O(\sum_k \log(1/\delta)/\Delta_k)$

3. **Russo 2020 (Top-2 TS)**:
   - 더 최근: Posterior sampling 이론 발전
   - Martingale 분석으로 lower bound 증명
   - Instance-optimal 달성 가능

**왜 2002년에는 모를까?**:
- SE 는 "elimination" 이라는 새로운 아이디어 자체가 혁신
- Runner-up 만 비교는 "누가 next best?" 에 대한 고민 필요
- 정보 이론적 하한이 아직 명확하지 않았음

**결론**: Science progress — 단순한 좋은 알고리즘 (SE) → 이론적 하한 발견 (2012) → 최적 달성 (2020). 모두 유효하고 각자의 역사적 기여가 있음 $\square$

</details>

---

<div align="center">

[◀ 이전: Fixed-Budget vs Fixed-Confidence BAI](./03-fixed-budget-vs-fixed-confidence.md) | [📚 README](../README.md) | [📖 다음 레포 ▶: Online Learning Theory](https://github.com/iq-ai-lab/online-learning-theory-deep-dive)

</div>
