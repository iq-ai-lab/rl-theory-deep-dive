# 03. ε-greedy 와 그 한계

## 🎯 핵심 질문

- ε-greedy가 무엇이고, constant ε와 decaying ε 에서 regret이 어떻게 다른가?
- Constant ε-greedy는 왜 선형 regret $\Theta(\epsilon T)$를 피할 수 없는가?
- Decaying ε는 $O(K \log T / \Delta_{\min}^2)$를 달성하지만, tuning 어려운 이유는?
- ε-greedy의 한계가 다음 단계(confidence bound, Thompson Sampling)의 동기가 되는가?

---

## 🔍 왜 ε-greedy는 간단하지만 이론적 한계가 명확한가

ε-greedy는 exploration-exploitation의 가장 단순한 해결책:
- **직관적**: 확률 ε로 무작위, 1-ε로 greedy
- **구현 쉬움**: 복잡한 계산 불필요
- **이론적 한계 명확**: constant ε는 선형, decaying ε는 로그지만 최적화 복잡

이 문서는 ε-greedy의 정량적 분석을 통해 **단순 휴리스틱의 한계와 필요성**을 보여줍니다.

---

## 📐 수학적 선행 조건

- **01. Stochastic Bandit Formulation**: Regret, gap-decomposition
- **02. Exploration-Exploitation Dilemma**: 극단의 비효율성
- **확률론**: Concentration inequality (Chernoff, Hoeffding)
- 기본 optimization: decaying schedule

---

## 📖 직관적 이해

### Constant ε-greedy의 문제

**정책**: 확률 $\epsilon$로 uniform random, 확률 $1-\epsilon$로 greedy.

**의도**: 일정 수준의 exploration을 강제하여 worst-case 오판 방지.

**문제**: 최고 팔을 알았어도 계속 확률 $\epsilon$로 다른 것을 시도.
- 각 step에서 $\epsilon/K$ 의 기댓값 손실
- $T$ step 동안 $\epsilon T / K$ 선형 손실 축적

**예시**: $\epsilon = 0.1, K = 3$이면 최고 팔로 수렴해도 매번 10% 확률로 랜덤 → regret $\approx 0.033 T$.

### Decaying ε의 아이디어

**정책**: $\epsilon_t = c K / t$ 형태로 감소 (시간에 따라 exploration 줄임).

**의도**: 초반에는 자주 탐색 (uncertainty 높음), 후반에는 점차 exploit (추정 수렴).

**효과**:
- 초반 이미지: 각 팔 여러 번 시도 → 추정 빠르게 수렴
- 중반: 좋은 팔로 집중 시작
- 후반: Optimal arm 거의 만 선택

**결과**: 최고 팔의 총 선택 수 $\approx T - o(T)$, regret $\approx O((\sum_k 1/\Delta_k) \log T)$.

### Tuning의 어려움

$\epsilon_t = c K / t$ 에서 상수 $c$는?
- $c$가 크면: exploration 과다 → regret 악화
- $c$가 작으면: exploration 부족 → 오판 위험

**논문의 정리 2**: $c \geq 5 / \Delta_{\min}^2$ 필요. 그런데 $\Delta_{\min}$은 **미리 모른다** (/캐치-22)!

---

## ✏️ 엄밀한 정의

### 정의 3.1 — ε-greedy 정책

**시간별 policy**:
$$
I_t = \begin{cases} 
\text{Uniform}(\{1, \ldots, K\}) & \text{with prob } \epsilon_t \\
\arg\max_k \hat{\mu}_k(t-1) & \text{with prob } 1 - \epsilon_t
\end{cases}
$$

where $\hat{\mu}_k(t) = N_k(t)^{-1} \sum_{s=1}^t X_{k,s} \mathbb{1}_{I_s = k}$.

**Constant 버전**: $\epsilon_t = \epsilon$ (모든 $t$).

**Decaying 버전**: $\epsilon_t = \epsilon(t)$ with $\epsilon_t \to 0$ (예: $\epsilon_t = \min(1, c K / t)$).

### 정의 3.2 — Concentration at Time $T$

시간 $T$에 팔 $k$의 표본 평균:
$$
\hat{\mu}_k(T) = \frac{1}{N_k(T)} \sum_{s=1}^{N_k(T)} X_{k,s}
$$

**Hoeffding bound**: For any $\delta > 0$:
$$
\Pr\left(|\hat{\mu}_k(T) - \mu_k| > \sqrt{\frac{2 \ln(1/\delta)}{2 N_k(T)}}\right) \leq \delta
$$

이를 사용해 ε-greedy의 실패 확률과 regret을 계산.

---

## 🔬 정리와 증명

### 정리 3.1 (Constant ε-Greedy) — 선형 Regret

**명제**: Constant ε-greedy ($\epsilon_t = \epsilon$ for all $t$)에 대해:
$$
R_T = \Theta(\epsilon T)
$$

더 정확하게:
$$
R_T = \left(\sum_{k \neq k^*} \Delta_k\right) \frac{\epsilon T}{K} + O(K \log T)
$$

**증명**:

1. **Greedy phase** ($\epsilon(1-\epsilon)$ 확률): Greedy action, 이미 optimal에 수렴했으면 regret 0.
2. **Exploration phase** ($\epsilon \epsilon / K$ 확률): Uniform random, 각 suboptimal arm에 $\Delta_k$ regret.
3. **총합**: 
   $$
   R_T = \sum_{k \neq k^*} \Delta_k \cdot T \cdot \epsilon/K + O(K \log T)
   $$
   
   전체 gap 합 $\sum_k \Delta_k > 0$이므로 linear in $T$. $\square$

**해석**: 아무리 학습이 진행되어도 $\epsilon$로 인한 필수 손실 피할 수 없음.

### 정리 3.2 (Decaying ε-Greedy) — 로그 Regret

**명제**: $\epsilon_t = \min(1, c K / t)$ with $c \geq 5 / \Delta_{\min}^2$에서:
$$
R_T = O\left(\frac{K \log T}{\Delta_{\min}^2}\right)
$$

더 일반적으로, 모든 suboptimal arm $k$에 대해:
$$
\mathbb{E}[N_k(T)] = O\left(\frac{\log T}{\Delta_k^2}\right)
$$

**증명 sketch** (Auer et al. 1995):

**Step 1 — Early phase** ($t < t_0$): 무조건 exploration, 각 팔을 $t_0 / K$ 번씩 시도. 표본 평균 수렴, failure prob exponentially small.

**Step 2 — Late phase** ($t \geq t_0$): $\epsilon_t = c K / t$ 작으므로 대부분 greedy. 학습 완료 → optimal arm만 선택.

**Step 3 — Failure 경우**: Greedy 오판 (표본 noise), 확률 $\delta \leq \exp(-t)$ 수준. 
$$
\mathbb{E}[N_k(T)] = t_0 / K + \sum_{t=t_0}^T \Pr(\text{choose } k) \leq t_0/K + \sum_t \epsilon_t \delta(t)
$$
적절한 $c$와 $\delta$ 선택으로:
$$
\mathbb{E}[N_k(T)] = O(\log T / \Delta_k^2) \quad \square
$$

### 따름 정리 3.3 — Regret의 명시적 형태

Gap-decomposition으로:
$$
R_T = \sum_{k \neq k^*} \Delta_k \mathbb{E}[N_k(T)] = \sum_{k \neq k^*} \Delta_k \cdot O(\log T / \Delta_k^2) = O\left((\log T) \sum_{k \neq k^*} 1/\Delta_k\right)
$$

**관찰**: Gap이 작은 팔들이 regret을 지배 (1/Δ 때문에).

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Constant ε-Greedy의 선형성

```python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
K, T = 3, 2000
mu_true = np.array([0.5, 0.51, 0.7])
epsilon_const = 0.1  # 10%

def run_eps_greedy_const(T, K, mu_true, epsilon):
    counts = np.zeros(K)
    means = np.zeros(K)
    regrets = []
    
    for t in range(T):
        if t < K:
            I_t = t  # 초기 각 팔 한 번
        else:
            if np.random.rand() < epsilon:
                I_t = np.random.randint(K)  # random
            else:
                I_t = means.argmax()  # greedy
        
        X = np.random.binomial(1, mu_true[I_t])
        means[I_t] = (means[I_t] * counts[I_t] + X) / (counts[I_t] + 1)
        counts[I_t] += 1
        regrets.append(mu_true.max() - mu_true[I_t])
    
    return np.cumsum(regrets)

regret_const = run_eps_greedy_const(T, K, mu_true, epsilon_const)

# 선형성 검증
final_regret = regret_const[-1]
linear_prediction = epsilon_const * T / K * (np.sum(mu_true.max() - mu_true))
print(f"Constant ε-greedy final regret: {final_regret:.1f}")
print(f"Linear prediction ≈ ε*T*(avg gap): {linear_prediction:.1f}")
print(f"Ratio: {final_regret / T:.4f} (should be ≈ {epsilon_const / K * (mu_true.max() - mu_true).sum():.4f})")
```

**예상**: regret이 $T$에 대해 선형, slope ≈ 0.033.

### 실험 2 — Decaying ε의 로그 수렴

```python
def run_eps_greedy_decay(T, K, mu_true, c):
    counts = np.zeros(K)
    means = np.zeros(K)
    regrets = []
    
    for t in range(T):
        eps_t = min(1.0, c * K / (t + 1))  # c*K/(t+1)
        
        if t < K:
            I_t = t
        else:
            if np.random.rand() < eps_t:
                I_t = np.random.randint(K)
            else:
                I_t = means.argmax()
        
        X = np.random.binomial(1, mu_true[I_t])
        means[I_t] = (means[I_t] * counts[I_t] + X) / (counts[I_t] + 1)
        counts[I_t] += 1
        regrets.append(mu_true.max() - mu_true[I_t])
    
    return np.cumsum(regrets), means, counts

# c 값 시도
c_values = [0.1, 0.5, 1.0, 2.0]
regrets_decay = {}

for c in c_values:
    r, _, _ = run_eps_greedy_decay(T, K, mu_true, c)
    regrets_decay[c] = r
    print(f"c = {c}: final regret = {r[-1]:.1f}, ~log(T)? {r[-1] / np.log(T):.2f}")
```

**예상**: 적절한 $c$에서 regret이 로그에 비례, c가 작으면 log coefficient 커짐.

### 실험 3 — Optimal c 탐색

```python
# 여러 seed로 평균
c_grid = np.linspace(0.5, 3, 6)
final_regrets = {c: [] for c in c_grid}

for seed in range(20):
    np.random.seed(seed)
    for c in c_grid:
        r, _, _ = run_eps_greedy_decay(T, K, mu_true, c)
        final_regrets[c].append(r[-1])

# 평균 regret
avg_regrets = {c: np.mean(regrets_decay[c]) for c in c_grid}
best_c = min(avg_regrets, key=avg_regrets.get)
print(f"Best c (by average regret): {best_c}")
print(f"Final regrets by c:")
for c in sorted(c_grid):
    print(f"  c={c}: {avg_regrets[c]:.1f}")
```

**예상**: c ≈ 0.5 ~ 1.0 근처에서 최적, 작거나 크면 성능 악화.

### 실험 4 — Arm Selection 분포

```python
r, final_means, final_counts = run_eps_greedy_decay(T, K, mu_true, c=1.0)

print(f"Final means estimate: {final_means}")
print(f"True means: {mu_true}")
print(f"Final arm counts: {final_counts}")
print(f"Percentage of final plays: {final_counts / final_counts.sum()}")

# 이상적: arm 3 (최고)이 ~100%, arm 1,2는 적음
```

---

## 🔗 실전 응용

### 1. Web 광고 배치

클릭률(CTR)을 reward로 보고, 여러 광고 유형 중 최고를 찾기. Constant ε는 항상 일부 저질 광고 보이므로 비추, decaying ε-greedy는 간단 구현으로 합리적 성능.

### 2. 추천 알고리즘 (간단 버전)

시간이 경과하면서 user preference 변하지 않으면, decaying exploration로 효율적 추천 가능.

### 3. Robot arm tuning

로봇이 동작 선택할 때, 초반은 다양하게 시도, 후반은 최적 동작 집중.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|-----|
| **Stationary rewards** | Non-stationary: decaying schedule 부적절 (새 optimal 추적 실패) |
| **Known problem parameter** ($\Delta_{\min}$) | 미지: $c$ tuning 어려움, validation data 필요 |
| **Reward feedback 즉시** | Delayed feedback: concentration bound 약해짐 |
| **Small exploration overhead 가정** | 큰 $K$: exploration 비용 가중 |

---

## 📌 핵심 정리

$$\boxed{\text{Constant ε: } R_T = \Theta(\epsilon T), \quad \text{Decaying ε: } R_T = O\left(\frac{\log T}{\Delta_{\min}^2}\right)}$$

| 버전 | 설정 | Regret | 장점 | 단점 |
|------|------|--------|------|------|
| **Constant** | $\epsilon$ fixed | $\Theta(\epsilon T)$ 선형 | 구현 간단, 매개변수 1개 | 선형 = 비효율적 |
| **Decaying** | $\epsilon_t = cK/t$ | $O(\log T/\Delta_{\min}^2)$ 로그 | 로그 convergence | $c$ tuning 복잡, $\Delta_{\min}$ 미지 |
| **UCB** (다음) | 신뢰 상한 | $O(\log T)$ 로그 | data-dependent, adaptive | 복잡 (confidence set) |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Constant ε-greedy에서 $\epsilon = 0$이면 pure greedy, $\epsilon = 1$이면 uniform random. 정리 3.1의 선형 regret 식 $R_T = \Theta(\epsilon T)$에서 $\epsilon = 0, 1$일 때 어떻게 되는가?

<details>
<summary>해설</summary>

**$\epsilon = 0$ (pure greedy)**:
$$
R_T = 0 \cdot T + O(K \log T) = O(K \log T)
$$

그런데 정리 3.1은 $\epsilon$ 고정 하에서의 asymptotic. $\epsilon = 0$이면 greedy이므로, 실제로는 오판 시 선형. 따라서 이 상한은 **필요조건이지 충분하지 않음** (worst-case 고려).

**$\epsilon = 1$ (uniform random)**:
$$
R_T = 1 \cdot T \cdot 1 + O(K \log T) = T + O(K \log T) = \Theta(T)
$$

정리 2.2 (Uniform)와 일치. $\checkmark$

**해석**: 정리 3.1의 선형 항은 forced exploration의 기여만 계산. Greedy phase의 오판 위험은 별도. $\square$

</details>

### 문제 2 (심화)

Decaying ε-greedy에서 $\epsilon_t = c K / t^{\alpha}$ (power decay)를 시도하면 어떻게 되는가? $\alpha$가 1보다 크거나 작으면 regret이 어떻게 변하는가?

<details>
<summary>해설</summary>

**$\alpha = 1$ (선형 decay, 논문)**:
$$
\sum_{t=1}^T \epsilon_t = c K \sum_t \frac{1}{t} \approx c K \ln T
$$

필충분: 충분히 탐색 누적. $\mathbb{E}[N_k(T)] = O(\log T / \Delta_k^2)$.

**$\alpha > 1$ (빠른 decay)**:
$$
\sum_t \epsilon_t \approx c K \int_1^T t^{-\alpha} dt = c K \frac{T^{1-\alpha}}{alpha - 1} = O(1) \text{ as } T \to \infty
$$

탐색 누적 불충분 → 오판 위험 증가 → regret 악화, $R_T = o(\log T)$ 달성 어려움.

**$\alpha < 1$ (느린 decay)**:
$$
\sum_t \epsilon_t = \infty
$$

계속 exploration → regret > $\Theta(\log T)$, linear에 가까움.

**최적**: $\alpha = 1$ (정리 3.2). $\square$

</details>

### 문제 3 (논문 비평)

Auer et al. (1995) "Finite-time Analysis..."에서 ε-greedy와 UCB (Ch1-05)를 비교하면, ε-greedy는 "uniform exploration"이라 비효율적 반면, UCB는 "data-dependent exploration"으로 우수하다고 주장한다. 이것이 무엇을 의미하는가? Gap-decomposition으로 설명하라.

<details>
<summary>해설</summary>

**ε-greedy의 uniform exploration**:
- 모든 suboptimal arm을 동등하게 탐색
- $\mathbb{E}[N_k(T)] = O(\log T / \Delta_k^2)$ (모두 같은 rate, gap과 무관하게)
- Regret에서 gap 작은 팔들이 지배 → $R_T = O((\sum_k 1/\Delta_k) \log T)$ pessimistic

**UCB의 data-dependent exploration**:
- Gap 작은 팔은 더 많이 탐색 (uncertainty 높음)
- Gap 큰 팔은 빨리 배제 (확신할 수 있음)
- $\mathbb{E}[N_k(T)] = O(\log T)$ (거의 상수!) if $\Delta_k$ 명확
- Regret: $R_T = O(\sum_k \log T / \Delta_k) = O((\ln T) \cdot (\text{effective arms}))$ more adaptive

**Gap-decomposition 관점**:
$$
\text{ε-greedy}: R_T = \sum_k \Delta_k \cdot O(\log T / \Delta_k^2) = O((\log T) \sum_k 1/\Delta_k)
$$

$$
\text{UCB}: R_T = \sum_k \Delta_k \cdot O(\log T / \Delta_k) = O((\log T) \sum_k 1) = O(K \log T)
$$

UCB가 다른 term구조 (O(log T / Δ) vs O(log T / Δ²)) → 더 efficient. $\square$

</details>

---

<div align="center">

[◀ 이전: Exploration-Exploitation Dilemma](./02-exploration-exploitation-dilemma.md) | [📚 README](../README.md) | [다음 ▶: Lai-Robbins Lower Bound](./04-lai-robbins-lower-bound.md)

</div>
