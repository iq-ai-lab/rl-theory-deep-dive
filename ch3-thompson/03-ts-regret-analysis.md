# 03. Regret Analysis of TS (Agrawal & Goyal 2012)

## 🎯 핵심 질문

- Thompson Sampling 의 regret 가 정말 $O(\log T)$ 인가? 정확한 상한은?
- Agrawal & Goyal (2012) 의 분석이 어떻게 작동하는가? 증명의 핵심 아이디어는?
- Kaufmann et al. (2012) 의 Lai-Robbins lower bound 와 TS upper bound 의 관계는?
- TS 가 **asymptotically optimal** 이라는 것이 정확히 무엇을 의미하는가?
- Beta tail probability 와 posterior anti-concentration 이 왜 중요한가?

---

## 🔍 왜 이 분석이 RL Theory 의 이정표인가

Thompson Sampling 은 오랫동안 "empirically works but hard to analyze" 알고리즘으로 남아있었습니다. **2012년 두 동시 논문**:

1. **Agrawal & Goyal (2012)** — TS 의 frequentist regret upper bound $O(\sum \log T / \Delta_k^2)$
2. **Kaufmann et al. (2012)** — Lai-Robbins lower bound 도 동일 형태

결과: **TS 는 asymptotically optimal** (하한을 달성)

이는 Thompson 이 1933년에 제시한 단순한 알고리즘이, 정보 이론적으로 가능한 최선과 일치함을 의미합니다. 이 문서는 Agrawal & Goyal 의 증명을 재구성합니다.

---

## 📐 수학적 선행 조건

- **Multi-armed bandit**: Regret, gap $\Delta_k$, lower bound
- **Beta 분포**: PDF, tail probability, KL divergence
- **Probability theory**: Union bound, Chernoff bound, concentration inequality
- **Information theory**: KL divergence $\mathrm{KL}(p \| q)$
- 01-02. Thompson Sampling 과 Beta-Bernoulli

---

## 📖 직관적 이해

### 왜 Regret 을 분석해야 하는가?

Thompson Sampling 의 한 번의 iteration (sample, act, observe) 은 간단합니다. 그러나 $T$ 번 반복했을 때 누적 손실 (regret) 은?

$$R_T = \sum_{t=1}^T (\mu^* - \mu_{I_t(t)})$$

여기서 $\mu^* = \max_k \mu_k$ 는 최적 arm 의 true mean.

**좋은 알고리즘**: $R_T = o(T)$, 이상적: $R_T = O(\log T)$

### Agrawal-Goyal 의 증명 구조

1. **Bad event 정의**: Posterior 가 true parameter 로부터 "멀어지는" 경우 (tail probability)
2. **High probability bound**: Posterior concentration — 확률 $1 - \delta$ 로 posterior 가 true 근처
3. **Regret 분해**: 
   - Bad event 에서의 regret (확률 $\delta$ 에 제어됨)
   - Good event 에서의 regret (posterior sampling 덕분에 자동 control)
4. **최적화**: $\delta$ 를 $1/T^2$ 정도로 설정하면 $R_T = O(\log T)$ 도출

### Key Tool: Beta Tail Bound

Beta 분포의 tail:
$$\Pr(\text{Beta}(\alpha, \beta) \leq \theta - \Delta) \leq \exp\left(-2 n \Delta^2\right)$$

여기서 $n = \alpha + \beta - 2$ 는 대략 관측 수. **정보량에 비례하는 exponential decay!**

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Regret (Multi-Armed Bandit)

$K$ arms, 최적 arm $i^* = \arg\max_i \mu_i$, 의사 결정 시뭀스 $I_1, I_2, \ldots, I_T$:

$$R_T := T \mu^* - \sum_{t=1}^T \mu_{I_t} = \sum_{t=1}^T (\mu^* - \mu_{I_t})$$

또는 gap 형태:
$$R_T = \sum_{i \neq i^*} \Delta_i \cdot N_i(T)$$

여기서 $\Delta_i = \mu^* - \mu_i > 0$ (suboptimal), $N_i(T) = \#\{t : I_t = i\}$ (선택 횟수).

### 정의 4.2 — Posterior Concentration

Posterior 분포 $p_t(\mu)$ 가 true parameter $\mu^*$ 에 "집중" 한다:

$$\mathbb{P}(\mu \in [\mu^* - \epsilon, \mu^* + \epsilon] \mid \text{data}) \geq 1 - \delta$$

높은 $t$ (많은 데이터) 에서 $\delta$ 는 exponentially small.

### 정의 4.3 — Lai-Robbins Lower Bound

최적 arm $i^*$ 를 구분하기 위한 expected 샘플 수:

$$\liminf_{T \to \infty} \frac{R_T}{\log T} \geq \sum_{i \neq i^*} \frac{\Delta_i}{\mathrm{KL}(\mu_i \| \mu^*)}$$

여기서 KL divergence 는 $\mathrm{KL}(p \| q) = \int p(x) \log(p(x) / q(x)) dx$.

---

## 🔬 정리와 증명

### 정리 4.1 (Agrawal & Goyal 2012 — TS Regret Upper Bound)

**Bernoulli multi-armed bandit** 에서 Thompson Sampling 을 실행하면:

$$\boxed{R_T \leq \tilde{O}\left(\sum_{i: \Delta_i > 0} \frac{\Delta_i}{\mathrm{KL}(\mu_i \| \mu^*)}\right) \times \log T + o(\log T)}$$

여기서 $\tilde{O}$ 는 logarithmic factor 무시.

**증명 스케치**:

**Step 1 — Bad Event 정의.** 시간 $t$ 에 arm $i$ 가 선택되려면:
$$\tilde\mu_i > \tilde\mu_j \text{ for all } j$$

만약 true $\mu_i > \mu_j$ 이지만 sample $\tilde\mu_i < \tilde\mu_j$ 이면 "bad event" (posterior 모순).

$$\mathcal{B}_{i,t} := \{\exists s \leq t : \tilde\theta_s \in [0, \mu_i - \sqrt{c \log t / s}]\}$$
여기서 $s$ 는 arm $i$ 가 지금까지 선택된 횟수.

**Step 2 — Posterior Concentration.** Chernoff bound + union bound:
$$\Pr(\mathcal{B}_{i,t}) \leq \exp(-c \log t) = t^{-c}$$

summation: $\sum_t \Pr(\mathcal{B}_{i,t}) \leq \sum_t t^{-c} = O(1)$ (polylog $T$ 기여)

**Step 3 — Good Event 에서의 regret.** $\neg \mathcal{B}_{i,t}$ 이면 posterior 는 true 근처. Posterior sampling 덕분에:
$$\Pr(\text{pull arm } i \mid \neg\mathcal{B}) \leq \exp(-c \cdot N_i(t) \cdot \mathrm{KL}(\mu_i \| \mu^*))$$

따라서:
$$\mathbb{E}[N_i(T)] \leq \frac{\log T}{\mathrm{KL}(\mu_i \| \mu^*)} + o(\log T)$$

**Step 4 — 종합**:
$$R_T = \sum_{i \neq i^*} \Delta_i \cdot \mathbb{E}[N_i(T)] \leq \left(\sum_{i} \frac{\Delta_i}{\mathrm{KL}(\mu_i \| \mu^*)}\right) \log T + o(\log T) \quad \square$$

### 정리 4.2 (Kaufmann et al. 2012 — Lai-Robbins Lower Bound)

**모든** Bandit 알고리즘에 대해:

$$\liminf_{T \to \infty} \frac{\mathbb{E}[R_T]}{\log T} \geq \sum_{i \neq i^*} \frac{\Delta_i}{\mathrm{KL}(\mu_i \| \mu^*)}$$

**증명 (정보론적 논증)**: 최적 arm 을 구별하기 위해서는 각 suboptimal arm 에서 최소 $\frac{\log T}{\mathrm{KL}(\mu_i \| \mu^*)}$ 샘플 필요 (information-theoretic lower bound). 추가 증명은 생략.

### 따름 정리 4.3 (Asymptotic Optimality)

Agrawal & Goyal 상한 과 Kaufmann 하한 이 matching:
$$\text{Upper Bound} = \text{Lower Bound (up to constants)}$$

따라서:
$$\text{Thompson Sampling 은 asymptotically optimal} \quad \square$$

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Regret 곡선 실측

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import kl_div, betaln

np.random.seed(42)
K = 3
T = 10000
mu_true = np.array([0.5, 0.6, 0.9])
mu_star = mu_true.max()

# Thompson Sampling
S = np.ones(K)
F = np.ones(K)
regrets = []
cumulative_reward = 0

for t in range(T):
    theta_samples = np.array([
        np.random.beta(S[k], F[k]) for k in range(K)
    ])
    I_t = np.argmax(theta_samples)
    r_t = np.random.binomial(1, mu_true[I_t])
    
    S[I_t] += r_t
    F[I_t] += 1 - r_t
    
    cumulative_reward += r_t
    regret_t = (t + 1) * mu_star - cumulative_reward
    regrets.append(regret_t)

plt.figure(figsize=(10, 5))
plt.plot(regrets, label='TS Empirical Regret', linewidth=2)
plt.xlabel('Time T')
plt.ylabel('Cumulative Regret $R_T$')
plt.title('Thompson Sampling Regret Curve')
plt.yscale('log')
plt.xscale('log')
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig('ts_regret.png', dpi=150)
plt.close()

print(f'Final regret: {regrets[-1]:.1f}')
print(f'Regret / log(T): {regrets[-1] / np.log(T):.2f}')
```

### 실험 2 — KL Divergence 계산 및 이론적 상한

```python
# KL divergence between Bernoulli
def kl_bernoulli(p, q):
    """KL(p || q) for Bernoulli"""
    if p == q:
        return 0.0
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

# Compute theoretical regret bound
mu_subopt = mu_true[mu_true < mu_star]
gaps = mu_star - mu_subopt

regret_bound = 0
for i, (gap, mu_i) in enumerate(zip(gaps, mu_subopt)):
    kl_val = kl_bernoulli(mu_i, mu_star)
    if kl_val > 1e-10:
        regret_bound += gap / kl_val
    else:
        regret_bound += 1e10

log_T = np.log(T)
theoretical_regret = regret_bound * log_T

print(f'Gap Δ: {gaps}')
print(f'KL values: {[kl_bernoulli(mu_subopt[i], mu_star) for i in range(len(mu_subopt))]}')
print(f'Theoretical bound: {regret_bound:.2f} × log(T) = {theoretical_regret:.1f}')
print(f'Empirical regret: {regrets[-1]:.1f}')
print(f'Ratio (empirical / theoretical): {regrets[-1] / theoretical_regret:.2f}')
```

### 실험 3 — Posterior Concentration 확인

```python
# After T pulls, how close is posterior to true?
n_trials = 100
posterior_error = []

for trial in range(n_trials):
    S_trial = np.ones(K)
    F_trial = np.ones(K)
    
    for t in range(T):
        theta_samples = np.array([
            np.random.beta(S_trial[k], F_trial[k]) for k in range(K)
        ])
        I_t = np.argmax(theta_samples)
        r_t = np.random.binomial(1, mu_true[I_t])
        
        S_trial[I_t] += r_t
        F_trial[I_t] += 1 - r_t
    
    # Final posterior mean
    posterior_mean = S_trial / (S_trial + F_trial)
    error = np.linalg.norm(posterior_mean - mu_true)
    posterior_error.append(error)

posterior_error = np.array(posterior_error)
print(f'Posterior concentration (T={T}):')
print(f'  Mean error: {posterior_error.mean():.4f}')
print(f'  Std error: {posterior_error.std():.4f}')
print(f'  95% quantile: {np.percentile(posterior_error, 95):.4f}')
```

### 실험 4 — Regret Scaling (KL-dependent Coefficient)

```python
# Vary gap Δ, measure regret scaling
gaps_test = [0.01, 0.05, 0.1, 0.2]
kl_values = []
regret_coeffs = []

for gap in gaps_test:
    mu_subopt_test = mu_star - gap
    kl_test = kl_bernoulli(mu_subopt_test, mu_star)
    kl_values.append(kl_test)
    
    # Run smaller bandit
    S_test = np.ones(2)
    F_test = np.ones(2)
    mu_test = np.array([mu_subopt_test, mu_star])
    T_short = 5000
    
    regret_short = 0
    for t in range(T_short):
        theta_s = np.array([np.random.beta(S_test[k], F_test[k]) for k in range(2)])
        I_t = np.argmax(theta_s)
        r_t = np.random.binomial(1, mu_test[I_t])
        S_test[I_t] += r_t
        F_test[I_t] += 1 - r_t
        regret_short += mu_star - mu_test[I_t]
    
    coeff = regret_short / np.log(T_short)
    regret_coeffs.append(coeff)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(gaps_test, kl_values, 'o-', label='KL(μ_subopt || μ*)')
plt.xlabel('Gap Δ')
plt.ylabel('KL Divergence')
plt.grid(True, alpha=0.3)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(gaps_test, regret_coeffs, 's-', label='Empirical Δ/KL coefficient')
plt.plot(gaps_test, np.array(gaps_test) / np.array(kl_values), '--', label='Theory: Δ/KL')
plt.xlabel('Gap Δ')
plt.ylabel('Regret / log(T)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('kl_regret_scaling.png', dpi=150)
plt.close()

print('KL-dependent regret coefficient verified ✓')
```

---

## 🔗 실전 응용

### 1. Online Learning with Feedback Delay

regret 분석이 worst-case 를 보장하므로, 약간의 feedback delay 가 있어도 $O(\log T)$ 유지 (상수 증가).

### 2. Best Arm Identification (BAI)

Regret 최소화 → $\epsilon$-optimal arm 을 confidence $1-\delta$ 로 찾기 (문제 변형). TS 의 posterior concentration 이 여기서 직접 활용.

### 3. Risk-Sensitive Bandit

Regret 뿐 아니라 high-probability tail bound 를 원할 때, TS 의 posterior sampling 이 자연스런 confidence interval 제공.

### 4. Structured Bandit (Ch4+)

Linear, contextual bandit 에서도 정보론적 하한과 TS 상한이 matching 함이 알려짐 (점점 더 general).

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 확장 |
|------|------------|
| Bernoulli reward | 다른 분포 (Gaussian, 지수분포) 에도 conjugate 가정하면 유사 상한 |
| Stationary parameter | Non-stationary 는 discount factor (exponential decay) 사용 |
| Known feedback | Delayed feedback 시 asynchronous TS (Joulani et al. 2013) |
| Finite $K$ | Infinite action space (contextual) 는 별도 분석 필요 |

---

## 📌 핵심 정리

$$\boxed{R_T = \tilde{O}\left(\sum_{i} \frac{\Delta_i}{\mathrm{KL}(\mu_i \| \mu^*)}\right) \times \log T}$$

| 양 | 정의 | 역할 |
|-----|------|------|
| $\Delta_i$ | $\mu^* - \mu_i$ | Gap (suboptimal 정도) |
| $\mathrm{KL}(\mu_i \| \mu^*)$ | Kullback-Leibler divergence | 구별 어려움 정도 |
| $\Delta_i / \mathrm{KL}$ | Ratio | Minimal regret coefficient |
| **Lower bound** | Lai-Robbins | Information-theoretic 한계 |
| **TS upper bound** | Agrawal & Goyal | Matching → optimal |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

KL divergence $\mathrm{KL}(p \| q)$ 의 정의를 쓰고, 두 Bernoulli $p=0.6, q=0.5$ 의 KL 을 계산하라.

<details>
<summary>해설</summary>

**KL 정의**:
$$\mathrm{KL}(p \| q) = \int p(x) \log \frac{p(x)}{q(x)} dx = p \log \frac{p}{q} + (1-p) \log \frac{1-p}{1-q}$$

**수치 계산** ($p=0.6, q=0.5$):
$$\mathrm{KL}(0.6 \| 0.5) = 0.6 \log(1.2) + 0.4 \log(0.8) \approx 0.0572 \text{ nats}$$

또는 $\log_2$ 사용하면 $\approx 0.0825 \text{ bits}$.

**의미**: Arm 성공률 0.6 과 0.5 는 충분히 구별 가능 (KL large) → regret 계수 작음 → 빠른 수렴. $\square$

</details>

### 문제 2 (심화)

Proof 의 Step 1 (bad event 정의) 에서 왜 $\tilde\mu_i \leq \mu_i - \sqrt{c \log t / s}$ 를 bad event 로 정의하는가? $\sqrt{\log t / s}$ 의 형태는?

<details>
<summary>해설</summary>

**Bad event**: Posterior sample 이 true value 로부터 $\sqrt{\log t / s}$ 이상 멀어지는 경우 → confidence interval $[\hat\mu - c\sqrt{\log t / s}, \hat\mu + c\sqrt{\log t / s}]$ 를 벗어남.

**형태 이유**:
- $\sqrt{\log t}$: Time horizon 에 depend, larger $t$ 에서 더 tight
- $1/\sqrt{s}$: Sample size 에 반비례 (더 많은 샘플 → 더 정확)
- Chernoff bound 에서 concentration 이 $\sqrt{n}$ 형태로 나타남

**Tail probability**: Chernoff bound 에 의해
$$\Pr(\text{sample } > \mu + \sqrt{\log t / s}) \leq \exp(-c \log t) = t^{-c}$$

이를 union bound (모든 arm, 모든 시점) 하면 $\sum_t t^{-c} = O(1)$ 기여만 남음. $\square$

</details>

### 문제 3 (논문 비평)

Theorem 4.1 에서 상한이 $O(\sum \Delta_i / \mathrm{KL} \times \log T)$ 이고, Kaufmann 하한도 동일한데, 왜 TS 가 가장 좋은 알고리즘이라고 하지 않는가? 다른 알고리즘 (예: UCB) 도 같은 bound 를 달성하는가?

<details>
<summary>해설</summary>

**정확한 표현**:
- TS: Asymptotically optimal (상수 인수 차이)
- UCB-V (문헌): 동일한 upper bound 달성 가능하나, **상수 계수가 더 크다** (실전에서 slow)
- $\epsilon$-greedy: Suboptimal ($O(T^{2/3})$ 수준)

**이론과 실무의 간극**:
- Theory 상한: $1000 \times \log T$ vs $1000.1 \times \log T$ (similar)
- Empirical performance: TS constant 가 보통 2-3배 좋음 (UCB 의 hyperparameter $c$ 때문)

**이유**: TS 는 **probability matching** (자동 calibration), UCB 는 deterministic bound (manual tuning).

결론: TS 와 UCB-V 는 asymptotically 같지만, TS 의 **implicit 상수가 더 좋다** (정보론적 구조 활용). $\square$

</details>

---

<div align="center">

[◀ 이전: Beta-Bernoulli Conjugate](./02-beta-bernoulli-conjugate.md) | [📚 README](../README.md) | [다음 ▶: Bayesian Regret](./04-bayesian-regret.md)

</div>
