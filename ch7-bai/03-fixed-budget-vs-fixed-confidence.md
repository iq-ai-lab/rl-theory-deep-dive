# 03. Fixed-Budget vs Fixed-Confidence BAI

## 🎯 핵심 질문

- Fixed-Confidence 와 Fixed-Budget 은 수학적으로 어떻게 다른 문제인가?
- 각각의 lower bound 는 무엇인가, 왜 모양이 다른가?
- Sample complexity 의 형태가 다른 이유는?
- 실제로 어느 문제가 더 어려운가?

---

## 🔍 왜 이 구분이 RL Theory 의 기본 개념인가

지금까지 **Successive Elimination** 은 PAC framework — 정해진 $\delta$ 내 오류율, 최소 샘플. 하지만 실전에서는 두 가지 다른 시나리오:

1. **Fixed-Confidence**: 정확도 (오류율 $\delta$) 를 보장, 사용할 샘플 수는?
   - 예: 신약 개발 → 오류 확률 1% 이하 보장, 필요 환자 수는?

2. **Fixed-Budget**: 정해진 예산 (샘플 $T$), 최고 정확도 달성 가능?
   - 예: 광고 최적화 → 1개월 (고정 비용) 내 베스트 배너 선택, 오류율은?

**핵심**: Lower bound 의 형태가 **완전히 다름** — instance-dependent vs. instance-independent.

---

## 📐 수학적 선행 조건

- **CH7-01**: BAI 기본 정의, Hoeffding bound
- **CH7-02**: Successive Elimination, confidence interval
- **정보 이론**: KL divergence (Kullback-Leibler), entropy
- **확률론**: Chernoff bound, 확률 부등식

---

## 📖 직관적 이해

### 두 Setting 의 차이

**Fixed-Confidence (PAC)**:
- 목표: $\Pr(\hat k \neq k^*) \leq \delta$ 보장
- **언제 멈추나?**: 신뢰도가 충분할 때 → random stopping time $\tau$
- 오류 확률은 고정, **샘플은 random**

**Fixed-Budget**:
- 목표: $T$ 샘플 사용, 오류 확률 최소화
- **샘플은 고정**: $\tau = T$
- **오류 확률은 random** (어느 instance, 어느 random draw 냐에 따라)

### 비유: 도움말 찾기

```
Fixed-Confidence:
"책장에서 특정 책을 찾되, 100% 확신할 때까지 찾아라.
얼마나 오래 찾을지는 모르지만, 반드시 찾아야 함."
→ 필요 시간: random, 정확도: 보장

Fixed-Budget:
"책장을 정확히 1시간 뒤져, 찾은 책 중 좋아 보이는 거 고르기.
1시간은 고정, 찾을 확률은?"
→ 시간: 고정, 정확도: random
```

### 하한의 형태

**Fixed-Confidence Lower Bound (Instance-Dependent)**:
$$\tau^* \geq \frac{\log(1/\delta)}{D_{\text{KL}}(\mu_{1:K}, q_{1:K})}$$
where $q$ is an alternative instance where best arm changes.

특징:
- Gap 에 non-polynomial 의존 (KL divergence 분자 로그)
- $\delta \to 0$ 에서 logarithmic growth
- Instance 구조에 따라 크게 변함 (KL = 정보거리)

**Fixed-Budget Lower Bound (Instance-Independent)**:
각 arm 을 평균 $T/K$ 번 pull 했을 때의 오류 확률:
$$P_{\text{error}}(T) \geq \Omega(e^{-cT/K})$$
for some $c > 0$.

특징:
- $T$ 에 exponential 의존
- 모든 arm 을 동등하게 봐야 함 (worst-case)
- Gap 무관 (lower bound 는 gap 작은 경우 지배)

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Fixed-Confidence PAC

정의된 오류 확률 $\delta \in (0, 1)$ 에 대해:
- **정책**: History $H_t$ 기반으로 stopping rule $\tau(H_t)$ 와 추정기 $\hat k_\tau$
- **PAC 보장**:
$$\Pr(\hat k_\tau \neq k^*) \leq \delta$$
- **목표**: $\mathbb{E}[\tau]$ (expected sample complexity) 최소화

### 정의 3.2 — Fixed-Budget BAI

고정된 예산 $T$ (샘플 수) 에 대해:
- **정책**: 시간 $t \in [T]$ 에서 arm pull, 최종 추정 $\hat k_T$
- **오류 확률**: $P_{\text{error}} := \Pr(\hat k_T \neq k^*)$
- **목표**: $P_{\text{error}}$ 최소화 (모든 instance 에 대해 worst-case)

### 정의 3.3 — Instance 와 Alternative Instance

**Instance** $\mathcal{I}$: 밴딧 문제의 parameter $(K, \nu_1, \ldots, \nu_K)$
- $\mu_k = \mathbb{E}_{r \sim \nu_k}[r]$
- $k^* = \arg\max_k \mu_k$ (최적 arm)

**Alternative instance** $\mathcal{I}'$: $\mathcal{I}$ 에서 정확히 한 arm 의 평균을 바꾼 버전
- 새 최적 arm이 다름
- 예: $\mu'_k = \mu_k$ for $k \neq j$, $\mu'_j$ 로 변경

### 정의 3.4 — KL Divergence 기반 하한

Bernoulli 분포 간 KL divergence:
$$D_{\text{KL}}(\text{Ber}(p) \| \text{Ber}(q)) = p\log(p/q) + (1-p)\log((1-p)/(1-q))$$

General: $D_{\text{KL}}(\nu \| \nu')$ 는 분포 간 "정보 거리".

---

## 🔬 정리와 증명

### 정리 3.1 (Instance-Dependent Lower Bound — Kaufmann et al. 2016)

Fixed-Confidence 에서, 임의의 정책 (stopping rule $\tau$ + estimator $\hat k_\tau$) 에 대해, $\Pr(\hat k_\tau \neq k^*) \leq \delta$ 를 만족하면:
$$\mathbb{E}_{\mathcal{I}}[\tau] \geq \frac{\log(1/\delta)}{H^*(\mathcal{I})}$$

여기서:
$$H^*(\mathcal{I}) := \min_{\mathcal{I}' : k^{*'}(\mathcal{I}') \neq k^*(\mathcal{I})} \sum_k \min_a \max(0, D_{\text{KL}}(\nu_k \| \nu'_a))$$

**의미**:
- 가장 구분하기 어려운 alternative instance $\mathcal{I}'$ 를 선택
- 각 arm $k$ 에 대해, 그것을 바꾸는 데 필요한 최소 KL divergence
- 하한은 KL 기반, logarithmic in $1/\delta$

**예시** (Bernoulli, 2 arm, $\mu_1 = 0.6, \mu_2 = 0.5$):
- $D_{\text{KL}}(0.6 \| 0.5) = 0.6 \log(1.2) + 0.4 \log(0.8) \approx 0.0217$
- $H^* \approx 1 / 0.0217 \approx 46$
- 하한: $\tau \geq 46 \cdot \log(1/\delta)$

### 정리 3.2 (Fixed-Budget Lower Bound — Instance-Independent)

고정된 예산 $T$ 와 uniform distribution 대한 임의의 정책에 대해:
$$\sup_{\mathcal{I}} P_{\text{error}}^T(\mathcal{I}) \geq \Omega(e^{-cT})$$

여기서 $c$ 는 arm 의 기하학적 특성에 의존하는 상수.

**더 구체적** (모든 arm을 동등하게 pull 하는 경우):
각 arm 이 $T/K$ 번 pulled 일 때:
$$P_{\text{error}} \geq \exp\left(-\frac{T}{K} \cdot D_{\text{KL}}\right)$$

**증명 스케치**: Chernoff bound 로 두 개 arm 의 오차 확률을 계산 → worst-case arm pair 의 겹침 분석.

### 정리 3.3 (두 Setting 의 Sample Complexity 비교)

| 설정 | Lower Bound | Upper Bound (SE) | 형태 |
|------|-----------|-----------------|------|
| Fixed-Conf | $\log(1/\delta) / H^*$ (KL-based) | $\log(K/\delta) / \Delta_{\min}^2$ | Log in $1/\delta$ |
| Fixed-Budget | $T = $ 고정 | $P_{\text{error}} \sim e^{-T/K}$ | Exponential |
| **차이** | Instance-dependent (gap 의 KL) | Instance-independent (최악 gap) | 형태 완전 다름 |

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Fixed-Confidence vs Fixed-Budget 샘플 비교

```python
import numpy as np
from scipy.special import kl_div

def kl_bernoulli(p, q):
    """Bernoulli KL divergence"""
    if p == 0 or p == 1 or q == 0 or q == 1:
        return float('inf')
    return p * np.log(p/q) + (1-p) * np.log((1-p)/(1-q))

def fc_lower_bound(means, delta):
    """
    Fixed-Confidence lower bound (Kaufmann):
    τ* ≥ log(1/δ) / H*
    where H* = min_j min KL to switch best arm
    """
    mu_1 = np.max(means)
    K = len(means)
    
    # 최악 H* (모든 가능한 alternative instance)
    min_h = float('inf')
    
    for j in range(K):
        if j == np.argmax(means):  # best arm 은 바꿀 수 없음
            continue
        
        # j-th arm 을 best 로 만들려면 얼마나 증가?
        # 최소: j-th 를 mu_1 에 가깝게
        new_mu_j = mu_1 - 0.001  # ε close
        
        # 다른 arm 은 유지, j-th 만 바뀜 — cost = KL(old || new)
        kl_cost = kl_bernoulli(means[j], new_mu_j)
        min_h = min(min_h, kl_cost)
    
    return np.log(1/delta) / (min_h if min_h != float('inf') else 1e-3)

def fb_error_exp(T, K, gap_min=0.1):
    """
    Fixed-Budget error probability (exponential decay):
    P_error ≥ exp(-T/K * KL)
    """
    # Worst case: gap = gap_min
    mu_1 = 0.5 + gap_min/2
    mu_2 = 0.5 - gap_min/2
    
    kl = kl_bernoulli(mu_1, mu_2)
    
    # Exponential bound
    return np.exp(-(T/K) * kl)

# 비교
means = np.array([0.6, 0.5, 0.4])
delta = 0.05
T_budget = 300

fc_lower = fc_lower_bound(means, delta)
fb_error = fb_error_exp(T_budget, len(means), gap_min=0.1)

print(f"Fixed-Confidence (δ={delta}):")
print(f"  Lower bound τ* ≥ {fc_lower:.0f}")
print()
print(f"Fixed-Budget (T={T_budget}):")
print(f"  Worst-case error ≥ {fb_error:.6f}")
print(f"  Log error rate: {np.log(fb_error):.3f}")
```

### 실험 2 — Instance-Dependent 효과

```python
def instance_impact(deltas):
    """
    고정된 gap 에서, δ 변화시 두 setting 의 샘플 요구 변화
    """
    gap = 0.1  # Fixed gap
    mu_1 = 0.6
    mu_2 = 0.5
    
    kl = kl_bernoulli(mu_1, mu_2)
    
    print("δ       | FC τ* (log-based)  | FB P_err (exp)")
    print("--------|-------------------|---------------")
    for delta in deltas:
        fc_tau = np.log(1/delta) / kl
        
        # Same T as FC: compare error
        T = fc_tau * len([mu_1, mu_2])  # Budget matching
        fb_pe = np.exp(-(T/2) * kl)
        
        print(f"{delta:.4f} | {fc_tau:18.0f} | {fb_pe:13.6f}")

instance_impact([0.1, 0.05, 0.01, 0.001])
```

### 실험 3 — K (arm 개수) 에 따른 영향

```python
def k_scaling(K_values, T_fixed=500):
    """
    K 개 arm 에서:
    - FC: log(K/δ) → K 에 linear growth
    - FB: T/K pull per arm → arm 많을수록 희석
    """
    delta = 0.05
    
    print("K  | FC sample (expected) | FB error per arm")
    print("----|----------------------|----------------")
    for K in K_values:
        # FC (SE): O(K log(K/δ) / Δ²)
        delta_min = 0.1
        fc_expected = (K * np.log(K/delta)) / (delta_min**2)
        
        # FB: T/K per arm
        per_arm = T_fixed / K
        
        # Rough error (exponential)
        kl = 0.02  # Approximate KL for Δ=0.1
        fb_error = np.exp(-per_arm * kl)
        
        print(f"{K:2d} | {fc_expected:20.0f} | {fb_error:15.6f}")

k_scaling([2, 5, 10, 20])
```

### 실험 4 — SE 와 이론적 bound 의 gap

```python
def se_vs_bounds(means, delta, n_sim=100):
    """
    SE 실행 → measured 샘플
    FC lower bound 와 비교
    """
    from scipy.special import kl_div
    
    K = len(means)
    k_star = np.argmax(means)
    
    # SE simulation (from CH7-02)
    def run_se():
        active = set(range(K))
        counts = np.zeros(K)
        
        while len(active) > 1:
            for k in active:
                r = np.random.binomial(1, means[k], 1)[0]
                counts[k] += 1
            
            mu_hat = counts / (np.arange(K) + 1)
            conf = np.sqrt(np.log(2*K/delta) / (2 * counts + 1e-8))
            
            new_active = set()
            for k in active:
                dominated = any(
                    mu_hat[k] + conf[k] < mu_hat[j] - conf[j]
                    for j in active if j != k
                )
                if not dominated:
                    new_active.add(k)
            active = new_active
        
        return counts.sum()
    
    # Average SE stopping time
    se_times = [run_se() for _ in range(n_sim)]
    avg_se = np.mean(se_times)
    
    # FC lower bound
    fc_lower = fc_lower_bound(means, delta)
    
    print(f"Means: {means}")
    print(f"SE average: {avg_se:.0f}")
    print(f"FC lower: {fc_lower:.0f}")
    print(f"Ratio (SE / FC-lower): {avg_se / fc_lower:.2f}x")

se_vs_bounds(np.array([0.7, 0.6, 0.5]), delta=0.05)
```

---

## 🔗 실전 응용

1. **의약품 임상시험**: Fixed-Conf (safety: P(error) ≤ 1%) 우선
   - 예산 충분 → FC 로 최소 샘플만 사용

2. **온라인 A/B 테스트**: Fixed-Budget (정해진 기간)
   - 1개월 데이터로 최고 정확도 달성
   - 더 많은 arm → 각 arm 의 데이터 희석

3. **추천 시스템 오프라인 평가**: Fixed-Conf
   - "95% 확신하는 최적 정책 찾기" → FC
   - 필요 로그 증가 (KL divergence 의존)

4. **하드웨어 검증**: Fixed-Budget
   - FPGA 검증 비용 고정 → 최대 정확도

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **정확한 분포 알려짐** | 실제 분포는 shift, noise (Ch7-04 adaptive) |
| **Independent samples** | Sequential correlation (시계열) |
| **Bernoulli worst-case** | 다른 분포 (Gaussian, heavy-tail) 는 KL 값 다름 |
| **Batch decision** | Online decision-making (regret) 와 다름 |

---

## 📌 핵심 정리

$$\boxed{\text{Fixed-Conf: } \tau^* \sim \frac{\log(1/\delta)}{H^*} \quad \text{vs} \quad \text{Fixed-Budget: } P_{\text{error}} \sim e^{-cT}}$$

| 설정 | 보장 | Limit | 지배 요소 |
|-----|------|-------|----------|
| **Fixed-Confidence** | $P(\text{error}) \leq \delta$ | $\tau$ random | Instance structure (KL) |
| **Fixed-Budget** | $T$ 고정 | $P_{\text{error}}$ random | 모든 arm (Worst-case) |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Fixed-Confidence 와 Fixed-Budget 의 lower bound 가 다른 이유를 직관적으로 설명하라. "정확도를 먼저 정하는 것" vs "샘플을 먼저 정하는 것" 의 의미는?

<details>
<summary>해설</summary>

**FC (정확도 먼저)**:
- "95% 확신이 필요" → δ = 0.05 고정
- 어려운 instance (작은 gap): 많은 샘플 필요
- 쉬운 instance (큰 gap): 적은 샘플 가능
- 최악 instance 에서만 "충분한 샘플" 찾으면 됨
- → logarithmic in $1/\delta$ (큰 δ tolerance)

**FB (샘플 먼저)**:
- "1개월 (고정)" → $T = 2500$ 샘플
- 어떤 instance 든 $T$ 샘플만 씀 (고정 비용)
- Worst-case: 모든 arm 을 균등하게 봐야 함
- Instance 무관 (KL divergence 타입 무관)
- → exponential in $T$ (모든 arm 과의 경쟁)

**요약**: FC 는 정확도 목표가 있어서 "족한 정보" 로 멈춤. FB 는 "주어진 예산 전부" 를 써야 하므로 worst-case 대비.

</details>

### 문제 2 (심화)

Instance-Dependent Lower Bound (Kaufmann 2016) 에서, 왜 "$\inf_q H(q)$" 형태인가? 이것이 "최악 대체 instance" 를 의미하는 이유는?

<details>
<summary>해설</summary>

**Chernoff 부등식 기반 논증**:

현재 instance $\mathcal{I}$, alternative $\mathcal{I}'$ 를 구분하려면:

최적화 stopping rule 이 충분한 샘플로:
$$\Pr(\text{declare } \mathcal{I}' \text{ instead of } \mathcal{I} | \text{drawn from } \mathcal{I}) \leq \epsilon_1$$
$$\Pr(\text{declare } \mathcal{I} \text{ instead of } \mathcal{I}' | \text{drawn from } \mathcal{I}') \leq \epsilon_2$$

최악: $\epsilon_1 = \epsilon_2 = \delta/2$.

$n$ 샘플에 Chernoff bound:
$$\Pr(\text{error}) \geq e^{-nD_{\text{KL}}(\mathcal{I}, \mathcal{I}')}$$

따라서:
$$n \geq \frac{\log(1/\epsilon)}{\max_{t} D_{\text{KL}}(\mu_t \| \mu'_t)}$$

모든 가능한 alternative 에 대해 최악:
$$\tau^* \geq \log(1/\delta) \cdot \min_{\mathcal{I}'} \left[\frac{1}{\max_t D_{\text{KL}}(\mu_t \| \mu'_t)}\right]$$

**inf 의 의미**: Alternative instance 중 가장 **구분하기 쉬운** 것 (작은 KL) 도 피할 수 없음 → 가장 어려운 alternative 준비 필요.

</details>

### 문제 3 (논문 비평)

논문에서 "Fixed-Confidence 는 logarithmic, Fixed-Budget 는 exponential" 이라고 했는데, 실제 알고리즘 (예: SE) 이 FC 에서도 exponential-like 성능을 보일 수 있다고 주장하는 논문이 있다. 왜 그럴까?

<details>
<summary>해설</summary>

**실제 SE 의 upper bound**:

SE 는 non-asymptotic:
$$\mathbb{E}[\tau]_{SE} \leq C \cdot \frac{K}{\Delta_{\min}^2} \log(K/\delta)$$

이것은:
- **Fixed-Confidence lower bound**: $\log(1/\delta) / H^*$ (KL-based)
- **Fixed-Budget upper bound**: $e^{-T}$ (exponential)

의 **중간 어딘가**.

**왜?**:
- SE 의 $\log(K/\delta)$ 는 $1/\Delta_{\min}^2$ 로 scaling
- $\Delta_{\min}$ 가 작으면 → exponential-like
- 예: $\Delta_{\min} = 0.01$ → $1/0.0001 = 10000$ scale
- $\log(K/\delta)$ 는 최대 $\log(100/0.05) \approx 8$
- 전체: $10000 \times 8 = 80000$ >> pure $\log(1/\delta) = 3$

**결론**: SE 는 "worst-gap instance" 에서 실제로는 quasi-exponential (polynomial in $1/\Delta$, log in $1/\delta$ 혼합) behavior. LUCB 가 이를 개선 $\square$

</details>

---

<div align="center">

[◀ 이전: Successive Elimination](./02-successive-elimination.md) | [📚 README](../README.md) | [다음 ▶: LUCB · Top-two TS](./04-lucb-top-two.md)

</div>
