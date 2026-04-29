# 02. Successive Elimination (Even-Dar 2002)

## 🎯 핵심 질문

- Successive Elimination (SE) 알고리즘은 구체적으로 어떻게 작동하는가?
- 왜 round 별로 모든 arm 을 한 번 pull 한 후 제거하는가?
- PAC guarantee 의 증명은 어떻게 이루어지는가?
- Sample complexity bound 는 왜 $O((K/\epsilon^2) \log(K/\delta))$ 형태인가?

---

## 🔍 왜 Successive Elimination 이 BAI 의 기초인가

**Naive Uniform** 은 모든 arm 을 동등하게 $n$ 번 pull 하는 단순함의 대가로, suboptimal arm 에도 불필요한 샘플을 낭비합니다. **Successive Elimination** (Even-Dar, Mansour, Ran 2002) 은 다음 아이디어로 개선:

1. **Rounds** 로 나누어 진행
2. 각 round 에서 **active arm 모두** 한 번씩 pull
3. Confidence interval 로 **명백히 suboptimal** 인 arm 제거
4. Active set 이 한 개가 될 때까지 반복

이것이 **첫 번째 adaptive elimination** 알고리즘이며, 이후 LUCB, Top-two Thompson Sampling 의 모체입니다.

---

## 📐 수학적 선행 조건

- **CH7-01**: Pure Exploration 의 목표, Hoeffding 부등식, Union bound
- **선행 지식**: Confidence interval, 신뢰도 기반 arm 제거
- **정보 이론** (선택): 나중 lower bound 비교

---

## 📖 직관적 이해

### Confidence Interval 기반 제거 (Elimination Rule)

각 arm $k$ 를 $n_t$ 번 pull 하면 표본 평균 $\hat\mu_k$.

**신뢰 반경** (Hoeffding):
$$\text{conf}_k(t) = \sqrt{\frac{\log(2K/\delta)}{2n_{k,t}}}$$

여기서 $n_{k,t}$ 는 arm $k$ 의 누적 pull 횟수.

**Elimination rule**:
- Arm $k$ 의 **upper confidence bound**: $\hat\mu_k(t) + \text{conf}_k(t)$
- Arm $k'$ 의 **lower confidence bound**: $\hat\mu_{k'}(t) - \text{conf}_{k'}(t)$
- 만약 $\hat\mu_k(t) + \text{conf}_k(t) < \hat\mu_{k'}(t) - \text{conf}_{k'}(t)$ → arm $k$ 는 arm $k'$ 보다 명백히 나쁨 → **제거**

### 그림: Round 별 Elimination

```
Round 1:
arm 1: ---|-------|---  μ₁ 불확실
arm 2: --|-----|--      μ₂ 불확실
arm 3: -|---|--         μ₃ 최하
Active: {1, 2}

Round 2:
arm 1: --|-----|-----  μ₁ 고정
arm 2: -|---|----      μ₂ 고정
arm 1 과 arm 2 는 여전히 구분 안 됨
활동 계속...

Round 3:
arm 1: -|---|-----
arm 2: |--|---
arm 2 의 상한 < arm 1 의 하한 → arm 2 제거 ✓

Active: {1}  → 종료
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Successive Elimination Algorithm

**입력**: 오류 확률 $\delta$, arm 분포 $\nu_1, \ldots, \nu_K$

**초기화**: 
- $\mathcal{A}_0 = \{1, \ldots, K\}$ — active arms
- $t = 0$

**알고리즘**:
```
while |𝒜ₜ| > 1:
  t ← t + 1
  
  // Round t: 모든 active arm 을 한 번씩 pull
  for k ∈ 𝒜ₜ₋₁:
    pull arm k 한 번
    
  // Confidence interval 계산
  for k ∈ 𝒜ₜ₋₁:
    nₖ(t) ← arm k 의 누적 pull 횟수
    μ̂ₖ(t) ← 표본 평균
    confₖ(t) ← √(log(2K/δ) / (2nₖ(t)))
  
  // Elimination rule: pairwise comparison
  𝒜ₜ ← ∅
  for k ∈ 𝒜ₜ₋₁:
    if ∃k' ∈ 𝒜ₜ₋₁: μ̂ₖ(t) + confₖ(t) < μ̂ₖ'(t) - confₖ'(t):
      제거 (arm k 를 𝒜ₜ 에 추가 안 함)
    else:
      𝒜ₜ ← 𝒜ₜ ∪ {k}

return 최종 arm ∈ 𝒜_T
```

### 정의 2.2 — Sample Complexity

총 pull 횟수:
$$N_{\text{total}} = \sum_t |{\cal A}_{t-1}| = \sum_k N_k$$

여기서 $N_k$ 는 arm $k$ 의 최종 pull 횟수.

---

## 🔬 정리와 증명

### 정리 2.1 (Successive Elimination — Even-Dar et al. 2002)

$\epsilon, \delta$ 에 대해, SE 알고리즘은:
$$\Pr(\text{identified arm} \neq k^*) \leq \delta$$
를 보장하며, sample complexity:
$$\mathbb{E}[N_{\text{total}}] = O\left(\frac{K}{\epsilon^2} \log\frac{K}{\delta}\right)$$

여기서 $\epsilon = \Delta_{\min} / 2$.

**증명**:

**Step 1 — Correctness (오류율 $\leq \delta$)**

Hoeffding 부등식으로, 충분히 큰 $n$ 에서:
$$\Pr(|\hat\mu_k - \mu_k| \leq \text{conf}_k) \geq 1 - \frac{\delta}{K}$$

Union bound 로 모든 arm 에 동시 성립:
$$\Pr(\text{all } |\hat\mu_k - \mu_k| \leq \text{conf}_k) \geq 1 - \delta$$

이 사건 하에서:
- 최적 arm $k^*$ 는 **절대 제거되지 않음** (항상 누군가의 하한 아래 들어옴)
- 모든 suboptimal arm 은 **언젠가 제거됨** (충분한 round 후 신뢰도 확보)

따라서 최종 survivor 는 $k^*$ 이고, 오류율 $\leq \delta$ $\square$

**Step 2 — Sample Complexity**

각 arm $k$ 가 eliminated 되는 조건: 
$$\exists k' : \hat\mu_k + \text{conf}_k < \hat\mu_{k'} - \text{conf}_{k'}$$

$\mu_k < \mu_{k'}$ 인 경우, 신뢰도가 충분하면:
$$\hat\mu_k + \sqrt{\frac{\log(2K/\delta)}{2n_k}} < \hat\mu_{k'} - \sqrt{\frac{\log(2K/\delta)}{2n_{k'}}}$$

근사: $n_k \approx n_{k'}$ 이면 (균형잡힌 round),
$$\mu_k - \mu_{k'} + 2\sqrt{\frac{\log(2K/\delta)}{2n_k}} < 0$$

풀면:
$$n_k > \frac{2\log(2K/\delta)}{(\mu_{k'} - \mu_k)^2} \approx \frac{\log(K/\delta)}{\Delta_k^2}$$

**Summing over all suboptimal arms**:
$$\sum_{k \neq k^*} n_k \leq \sum_{k \neq k^*} C \cdot \frac{\log(K/\delta)}{\Delta_k^2}$$

Worst-case (모든 $\Delta_k$ 가 같음, $\Delta_{\min}$):
$$\sum_{k \neq k^*} n_k \leq (K-1) \cdot \frac{C \log(K/\delta)}{\Delta_{\min}^2}$$

각 round 에서 최대 $K$ pull → 전체:
$$N_{\text{total}} = O\left(\frac{K}{\Delta_{\min}^2} \log\frac{K}{\delta}\right) \quad \square$$

### 정리 2.2 (Suboptimal Arm 의 Pull 횟수)

Arm $k$ (gap $\Delta_k$) 의 expected pull 횟수:
$$\mathbb{E}[N_k] \leq \frac{C \log(K/\delta)}{\Delta_k^2}$$
for some constant $C$.

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Successive Elimination 시뮬레이션

```python
import numpy as np

def successive_elimination(means, delta, n_sim=100):
    """
    SE algorithm 실행, stopping time 과 오류 추적
    """
    K = len(means)
    k_star = np.argmax(means)
    
    stopping_times = []
    errors = 0
    
    for _ in range(n_sim):
        active = set(range(K))
        counts = np.zeros(K)
        round_num = 0
        
        while len(active) > 1:
            round_num += 1
            
            # Round t: 모든 active arm 한 번 pull
            samples = {}
            for k in active:
                r = np.random.binomial(1, means[k], 1)[0]
                counts[k] += 1
                if k not in samples:
                    samples[k] = []
                samples[k].append(r)
            
            # Confidence intervals
            mu_hat = np.array([
                np.mean(samples[k]) if k in samples else 0
                for k in range(K)
            ])
            
            conf = np.array([
                np.sqrt(np.log(2*K/delta) / (2 * max(counts[k], 1e-8)))
                if k in active else float('inf')
                for k in range(K)
            ])
            
            # Elimination rule
            new_active = set()
            for k in active:
                ucb_k = mu_hat[k] + conf[k]
                
                # Check if k is dominated
                dominated = False
                for k_prime in active:
                    if k_prime != k:
                        lcb_kp = mu_hat[k_prime] - conf[k_prime]
                        if ucb_k < lcb_kp:
                            dominated = True
                            break
                
                if not dominated:
                    new_active.add(k)
            
            active = new_active
        
        # Final arm
        final_arm = list(active)[0] if active else k_star
        stopping_times.append(int(counts.sum()))
        
        if final_arm != k_star:
            errors += 1
    
    error_rate = errors / n_sim
    avg_stopping = np.mean(stopping_times)
    
    return error_rate, avg_stopping, stopping_times

# 실험: 2-arm Bernoulli
means = np.array([0.6, 0.5])
delta = 0.05

error_rate, avg_t, _ = successive_elimination(means, delta, n_sim=200)

print(f"SE (δ={delta}):")
print(f"  Error rate: {error_rate:.3f}  (expected ≤ {delta})")
print(f"  Avg stopping time: {avg_t:.1f}")

# 비교: Naive uniform (각 arm n=150)
naive_n = 150
naive_errors = sum(
    np.argmax([
        np.random.binomial(1, mu, naive_n).mean() / naive_n
        for mu in means
    ]) != 0
    for _ in range(200)
) / 200
print(f"\nNaive Uniform (n={naive_n} per arm = {2*naive_n} total):")
print(f"  Error rate: {naive_errors:.3f}")
```

### 실험 2 — Round 별 Active Set 축소

```python
def track_elimination(means, delta, n_sim=50):
    """
    Round 별 active arm 개수 추적
    """
    K = len(means)
    k_star = np.argmax(means)
    
    round_active_counts = []  # round 별 active arm 수
    
    for _ in range(n_sim):
        active = set(range(K))
        counts = np.zeros(K)
        round_num = 0
        round_history = [K]  # Initial
        
        while len(active) > 1:
            round_num += 1
            
            samples = {}
            for k in active:
                r = np.random.binomial(1, means[k], 1)[0]
                counts[k] += 1
                if k not in samples:
                    samples[k] = []
                samples[k].append(r)
            
            mu_hat = np.array([
                np.mean(samples[k]) if k in samples else 0
                for k in range(K)
            ])
            
            conf = np.array([
                np.sqrt(np.log(2*K/delta) / (2 * max(counts[k], 1e-8)))
                if k in active else float('inf')
                for k in range(K)
            ])
            
            new_active = set()
            for k in active:
                ucb_k = mu_hat[k] + conf[k]
                dominated = False
                for k_prime in active:
                    if k_prime != k and mu_hat[k_prime] - conf[k_prime] > ucb_k:
                        dominated = True
                        break
                if not dominated:
                    new_active.add(k)
            
            active = new_active
            round_history.append(len(active))
        
        round_active_counts.append(round_history)
    
    # 평균 history
    max_len = max(len(h) for h in round_active_counts)
    avg_history = np.zeros(max_len)
    for i in range(max_len):
        counts_i = [h[i] for h in round_active_counts if len(h) > i]
        avg_history[i] = np.mean(counts_i) if counts_i else 1
    
    return avg_history

# 3-arm 예시
means = np.array([0.7, 0.6, 0.5])
history = track_elimination(means, delta=0.05, n_sim=50)

print("Round | Avg Active Arms")
print("------|----------------")
for r, n in enumerate(history):
    print(f"  {r}   |      {n:.1f}")
```

### 실험 3 — Sample Complexity vs. Gap

```python
def measure_sample_complexity(means, delta, n_sim=100):
    """
    Gap 의 함수로 SE 의 sample complexity 측정
    """
    error_rate, avg_stopping, _ = successive_elimination(means, delta, n_sim)
    gap = np.max(means) - np.min([m for m in means if m != np.max(means)])
    return gap, avg_stopping, error_rate

# 여러 gap 으로 실험
deltas = [0.1, 0.05, 0.01]
gaps = np.linspace(0.05, 0.3, 6)

for delta in deltas:
    samples = []
    for gap in gaps:
        mu1 = 0.6
        mu2 = mu1 - gap
        means = np.array([mu1, mu2])
        
        _, avg_t, _ = successive_elimination(means, delta, n_sim=100)
        samples.append(avg_t)
    
    print(f"δ={delta}:")
    for g, s in zip(gaps, samples):
        # Theory: O(log(K/δ) / Δ²)
        theory = np.log(2/delta) / (gap**2)
        print(f"  Δ={g:.2f}: measured={s:.0f}, theory={theory:.0f}, ratio={s/theory:.2f}")
```

### 실험 4 — 다양한 K 에서 Scaling

```python
def scaling_experiment(K_values, delta=0.05, n_sim=100):
    """K 개수에 따른 sample complexity 변화"""
    results = []
    
    for K in K_values:
        # Uniform means: 0.5, 0.5-1/K, 0.5-2/K, ...
        means = 0.5 - np.arange(K) * (0.1 / K)
        
        error_rate, avg_t, _ = successive_elimination(means, delta, n_sim)
        
        theory = np.log(2*K/delta) / (0.01)  # Δ² = (0.1/K)² ≈ 0.01 when K small
        results.append((K, avg_t, error_rate, theory))
    
    print("K  | Measured | Error | Theory | Ratio")
    print("---|----------|-------|--------|-------")
    for K, meas, err, th in results:
        print(f"{K:2d} | {meas:8.0f} | {err:.3f} | {th:6.0f} | {meas/th:.2f}x")

K_values = [2, 3, 5, 10]
scaling_experiment(K_values)
```

---

## 🔗 실전 응용

1. **온라인 A/B 테스팅**: Round 마다 가설을 refine, suboptimal variant 제거 후 집중
2. **약물 후보 스크리닝**: 초기 라운드에 모든 약물 평가, 효과 없는 것 제거
3. **추천 알고리즘 비교**: 여러 모델 중 최적 선택 — SE 로 비용 절감
4. **Hyperparameter grid search** (비연속): 후보 집합 축소 전략

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **Round 별 uniform pull**: 고정 비용 | Adaptive pull (e.g., KL-UCB) 가 더 효율적 |
| **Confidence interval 신뢰도**: 균등 $\delta/K$ | Adaptive 분배로 더 tight 가능 |
| **Bernoulli bound 만 사용**: 분포 무관 | KL divergence bound (Kullback-Leibler) 가 더 tight |
| **모든 arm 의 분포 알려짐**: 사전 정보 | 온라인 튜닝 가능 (실제 SE 구현) |

---

## 📌 핵심 정리

$$\boxed{\text{SE: Round 마다 active arm 모두 pull, confidence interval 로 제거} \Rightarrow \mathbb{E}[N] = O\left(\frac{K}{\Delta_{\min}^2} \log\frac{K}{\delta}\right)}$$

| 요소 | 설명 |
|-----|------|
| **Elimination rule** | $\hat\mu_k + \text{conf}_k < \hat\mu_{k'} - \text{conf}_{k'}$ → 제거 |
| **Active set 축소** | 각 round 에서 명백한 suboptimal 제거 |
| **Sample 분배** | Suboptimal arm 은 빨리 제거 → 샘플 절약 |
| **Lower bound 비교** | SE 는 naive uniform 과 비슷 scale, instance-dependent bound 는 더 좋음 |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Successive Elimination 에서 elimination rule 로 "arm $k$ 제거" 를 판정할 때, 왜 **모든** 다른 arm $k'$ 와의 비교가 필요한가? 최적 arm 한 개와만 비교하는 건 충분하지 않은가?

<details>
<summary>해설</summary>

**충분하지 않은 이유**: Best arm $k^*$ 도 초기엔 confidence interval 이 겹친다.

예: 3 arm, $\mu = [0.6, 0.59, 0.5]$
- Round 1 후: 모든 arm 의 CI 가 겹칠 수 있음
- 만약 arm 3 만 $k^*$ 과 비교 → arm 3 은 제거되지 않음 (틀림)
- 하지만 arm 2 와 arm 3 을 비교 → $\mu_2 > \mu_3$ 이므로 arm 3 제거 가능

**핵심**: **Pairwise elimination** 은 더 강한 조건
- Arm $k$ 가 어떤 arm $k'$ 에 의해 dominance 되면 제거
- 이것이 정확성 보장의 핵심

**주의**: 나중 LUCB (Ch7-04) 는 더 효율적으로 best 와 runner-up 만 비교 $\square$

</details>

### 문제 2 (심화)

SE 의 sample complexity bound $O((K/\Delta_{\min}^2) \log(K/\delta))$ 에서, 왜 $\log(K/\delta)$ 의 형태인가? $\log K$ 와 $\log(1/\delta)$ 는 어떻게 나뉘는가?

<details>
<summary>해설</summary>

**Union bound 에서의 기원**:

SE 에서 elimination rule 을 안전하게 하려면, Hoeffding 부등식:
$$\Pr(|\hat\mu_k - \mu_k| > \epsilon) \leq 2e^{-2n_k\epsilon^2}$$

모든 $K$ arm, 모든 round $T$ 에 대해:
$$\Pr(\exists k, t : |\hat\mu_{k,t} - \mu_k| > \epsilon_t) \leq KT \cdot 2e^{-2n_{k,t}\epsilon_t^2}$$

$\leq \delta$ 로 bound 하려면:
$$KT \cdot 2e^{-2n\epsilon^2} \leq \delta$$

(보수적으로 $n = n_{k,t}$ 최소값, $T$ 는 elimination 될 때까지 round 수)

풀면:
$$\epsilon^2 \geq \frac{1}{2n} \log\frac{2KT}{\delta}$$

**$\log K$**: Union bound 에서 $K$ 개 arm
**$\log(1/\delta)$**: 원하는 오류 확률

합쳐서 $\log(K/\delta)$ 형태 $\square$

</details>

### 문제 3 (논문 비평)

Even-Dar et al. (2002) 는 SE 가 PAC 를 보장한다고 했지만, 실제로는 $\log(K/\delta)$ 가 아니라 $\log(1/\delta)$ 만으로도 충분할 수 있다는 주장이 나중 논문 (Kaufmann 2016) 에서 나온다. 왜 SE 는 extra $\log K$ 를 가지는가?

<details>
<summary>해설</summary>

**SE 의 보수성**:

SE 는 **모든 round 에서 모든 arm 을 pull** — 이것이 정확성을 보장하지만 비효율.

예: $K=10$ arm, 작은 gap $\Delta = 0.01$
- SE 는 round 1, 2, 3, ... 에서 계속 10 개 arm 모두 pull
- Suboptimal arm (gap 큰 것) 도 초기 round 에 계속 pull

**Instance-Dependent Lower Bound (Kaufmann 2016)**:

최적 algorithm (e.g., LUCB) 은:
$$\mathbb{E}[\tau^*] = \Omega\left(\frac{\log(1/\delta)}{\inf_q D_{\text{KL}}(q)}\right)$$

$\log K$ 는 없음 — best arm 과 runner-up 만 정밀 구분하면 됨.

**SE vs. LUCB**:
- **SE**: "모든 arm 을 평등하게" → $\log K$ penalty
- **LUCB**: "Best 와 runner-up 에 집중" → $\log K$ 피함

**결론**: SE 는 이해하기 쉽고 구현 간단하지만, 이론적으로 최적은 아님. 실제 성능은 좋으나 (낮은 constant), lower bound 는 LUCB 가 더 tight $\square$

</details>

---

<div align="center">

[◀ 이전: Pure Exploration 의 목표](./01-pure-exploration-goal.md) | [📚 README](../README.md) | [다음 ▶: Fixed-Budget vs Fixed-Confidence BAI](./03-fixed-budget-vs-fixed-confidence.md)

</div>
