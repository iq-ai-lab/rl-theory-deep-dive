# 01. Stochastic Bandit Formulation

## 🎯 핵심 질문

- $K$ 개의 팔(arm)이 각각 다른 reward 분포를 따를 때, 어떻게 수학적으로 정의하는가?
- 최적 팔(optimal arm)의 성능과 실제 정책의 성능 차이를 측정하는 **regret**은 무엇인가?
- Regret을 gap-decomposition으로 분해하면 어떤 통찰을 얻는가?
- 왜 모든 뒤따르는 이론들이 이 formulation 위에 세워지는가?

---

## 🔍 왜 이 기초 정의가 다중 선택 최적화의 출발점인가

RL의 기초는 state에서 action을 선택하는 것이지만, **bandit 문제는 state 없이 순수한 action 선택의 본질을 드러냅니다.** $K$ 팔의 stochastic bandit은:

1. **제약 없는 순수 탐색-활용 trade-off** — 모든 알고리즘이 같은 기본 딜레마에 직면
2. **Regret의 정량적 하한** — Lai-Robbins lower bound가 알고리즘의 최선 한계를 규정
3. **차후 RL 이론의 template** — Gap-dependent, minimax, problem-dependent regret의 개념이 직접 차용됨

이 문서는 stochastic bandit의 수학적 정의를 엄밀하게 세운 후, regret과 gap-decomposition을 유도합니다.

---

## 📐 수학적 선행 조건

- **기초 확률론**: 기댓값, 분산, 분포의 개념
- **정보 이론**: KL divergence (다음 문서부터 필수)
- **수열의 극한**: $\Theta$, $O$, $\Omega$ notation (Big-O)
- Robbins 1952 기본 지식 권장

---

## 📖 직관적 이해

### 문제 상황: 카지노의 슬롯머신

당신이 온라인 카지노에 간 상황:
- $K = 3$ 개의 슬롯머신이 있음 (빨강, 파랑, 초록)
- 각 머신을 한 번 당기면 결과 (동전이 나오거나 없거나)
- 각 머신의 당첨 확률은 미리 모름
- $T = 1000$ 번 기회가 있음 — 총 이득을 최대화하려면?

**직관적 dilemma:**
- 초반에는 어느 머신이 최고인지 모르므로 다 해봐야 함 (exploration)
- 일정 시점부터는 지금까지 가장 좋은 것을 집중 선택 (exploitation)
- 어느 정도까지 탐색하고 언제부터 집중할까?

### Regret의 의미

만약 미리 최고의 팔을 알았다면:
$$
\text{Best possible total reward} = T \mu^* = T \cdot \max_k \mu_k
$$

실제로 얻는 보상:
$$
\text{Actual total reward} = \sum_{t=1}^T X_{I_t, t}
$$

regret은 이 둘의 차이:
$$
\text{Regret} = T\mu^* - \sum_{t=1}^T X_{I_t, t}
$$

**"우리가 최적을 모른 탓에 잃은 총 보상"**

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Stochastic Bandit 문제

집합 $(\mathcal{A}, \nu, \mu)$로 정의되는 $K$-armed stochastic bandit:
- **Action space**: $\mathcal{A} = \{1, 2, \ldots, K\}$ — $K$ 개의 팔
- **Reward distributions**: $\nu = (\nu_1, \ldots, \nu_K)$ — 각 팔 $k$는 분포 $\nu_k$에서 reward 추출
- **Mean rewards**: $\mu_k = \mathbb{E}_{X \sim \nu_k}[X]$ — 팔 $k$의 평균 보상
- **Best arm mean**: $\mu^* = \max_{k \in \mathcal{A}} \mu_k$

### 정의 1.2 — Gap-Decomposition (핵심)

팔 $k$의 **gap** 또는 **suboptimality**:
$$
\Delta_k = \mu^* - \mu_k
$$

- $\Delta_k^* = 0$ (최고 팔)
- $\Delta_k > 0$ (나머지 팔들)
- $\Delta_k$가 작을수록 그 팔이 최고와 가까움

### 정의 1.3 — Policy 와 Arm Selection

**Policy** $\pi$: 각 시점 $t$에서 정보 $H_t = (I_1, X_{I_1,1}, \ldots, I_{t-1}, X_{I_{t-1},t-1})$를 받아 다음 팔 선택:
$$
I_t = \pi(H_t) \in \{1, \ldots, K\}
$$

**Draws per arm**: $N_k(t)$ = 시간 $t$까지 팔 $k$를 선택한 횟수. $\sum_k N_k(t) = t$.

### 정의 1.4 — Regret 정의

**Expected Regret** (또는 **Expected Cumulative Regret**):
$$
R_T = T\mu^* - \mathbb{E}\left[\sum_{t=1}^T X_{I_t, t}\right]
$$

이를 gap-decomposition으로:
$$
\boxed{R_T = \sum_{k=1}^K \Delta_k \cdot \mathbb{E}[N_k(T)]}
$$

**증명**: 
$$
R_T = \sum_{k=1}^K \sum_{t: I_t = k} \mathbb{E}[X_{I_t,t}] = \sum_{k=1}^K \mathbb{E}[N_k(T)] (\mu^* - \mu_k) = \sum_k \Delta_k \mathbb{E}[N_k(T)] \quad \square
$$

### 해석

Gap-decomposition은 **각 팔의 부족분 × 그 팔을 뽑은 횟수**로 regret을 계산. 최고 팔을 덜 뽑을수록, 나쁜 팔을 많이 뽑을수록 regret 증가.

---

## 🔬 정리와 증명

### 정리 1.1 — Regret의 필요조건 (Robbins 1952)

모든 consistent policy $\pi$ (수렴하는 정책)에 대해:
$$
\limsup_{T \to \infty} \frac{\mathbb{E}[N_k(T)]}{T} = 1 \text{ for } k^* = \arg\max_k \mu_k
$$

그리고 suboptimal arms에 대해:
$$
\mathbb{E}[N_k(T)] = o(T) \text{ for } k \neq k^*
$$

**증명 sketch**: Optimal arm을 $T$ 비율 1로 뽑지 않으면, expected reward < $\mu^* - \epsilon$ → regret $\geq (T - o(T))\epsilon$ 발산. $\square$

### 정리 1.2 — Lower Bound 개요 (Lai-Robbins 1985)

Consistent 알고리즘 $\pi$ 는:
$$
\liminf_{T \to \infty} \frac{\mathbb{E}[N_k(T)]}{\log T} \geq \frac{1}{D_{\text{KL}}(\nu_k \| \nu^*)}
$$

따라서:
$$
R_T \geq \left(\sum_{k \neq k^*} \frac{\Delta_k}{D_{\text{KL}}(\nu_k \| \nu^*)}\right) \log T (1 - o(1))
$$

*증명은 04번 문서에서 다룬다.*

### 따름 정리 1.3 — Linear vs Logarithmic

- Pure exploration 또는 pure exploitation: $R_T = \Theta(T)$ (linear)
- Optimal balanced: $R_T = \Theta(\log T)$ (logarithmic) — **극적 개선**

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Gap-Decomposition 검증

```python
import numpy as np

# 3팔 설정: 평균 0.5, 0.6, 0.7
K, T = 3, 1000
mu = np.array([0.5, 0.6, 0.7])
mu_star = mu.max()
Delta = mu_star - mu  # gaps: [0.2, 0.1, 0]

# 각 팔을 선택한 횟수 (정책 실행 결과)
np.random.seed(42)
N_k = np.random.multinomial(T, [0.3, 0.3, 0.4])  # 임의의 분포

# Regret 계산 방식 1: 직접 정의
rewards = [np.random.binomial(1, mu[k], N_k[k]) 
           for k in range(K)]
actual_reward = sum(rewards[k].sum() for k in range(K))
regret_direct = T * mu_star - actual_reward

# Regret 계산 방식 2: Gap-decomposition
regret_gap = (Delta * N_k).sum()

print(f"Direct regret:      {regret_direct:.1f}")
print(f"Gap-decomposed:     {regret_gap:.1f}")
print(f"Gap-decomposition 검증 (이론적): {(Delta * N_k).sum():.1f}")
print(f"Arm draws:          {N_k}")
```

### 실험 2 — Greedy Arm (Naive)

```python
# 그리디: 항상 지금까지 최고 평균 팔 선택
means_est = np.zeros(K)
counts = np.zeros(K)
regrets_greedy = []

for t in range(T):
    # 처음 K번은 각 팔 한 번씩
    if t < K:
        I_t = t
    else:
        I_t = means_est.argmax()
    
    # Reward 
    X = np.random.binomial(1, mu[I_t])
    means_est[I_t] = (means_est[I_t] * counts[I_t] + X) / (counts[I_t] + 1)
    counts[I_t] += 1
    
    # Regret 축적
    regrets_greedy.append(mu_star - mu[I_t])

print(f"Greedy regret (cumulative): {np.array(regrets_greedy).cumsum()[-1]:.1f}")
print(f"Linear 증가 — 좋지 않음!")
```

### 실험 3 — Uniform Exploration

```python
# 균등 탐색: 각 팔을 정확히 T/K번
N_uniform = np.full(K, T // K)
regret_uniform = (Delta * N_uniform).sum()
print(f"Uniform exploration regret: {regret_uniform:.1f}")
print(f"Gap-weighted: 나쁜 팔이 많으면 커짐")
```

### 실험 4 — Oracle (Best Arm Only)

```python
# Oracle: 미리 최고 팔을 알고 계속 선택
regret_oracle = 0  # 최고만 선택했으므로 0
print(f"Oracle (best-arm only) regret: {regret_oracle}")
print(f"목표: greedy와 oracle 사이의 gap을 줄이기")
```

---

## 🔗 실전 응용

### 1. Online Recommendation (넷플릭스, 유튜브)

각 콘텐츠를 "팔"로 보고, 사용자 시청 여부를 reward로. Gap-decomposition은 인기 콘텐츠(높은 $\mu_k$)를 자주 보여야 한다는 직관을 정량화.

### 2. A/B Testing

광고 또는 UI의 여러 버전을 $K$ 팔로. Regret 최소화 = 가장 좋은 버전으로 빨리 수렴.

### 3. Medical Treatment Selection

$K$ 개의 치료법, reward = 환자 회복 여부. Regret = "최적 치료를 모른 탓에 환자가 받은 손해".

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 확장 |
|------|------------|
| **Stationary distributions** ($\nu_k$ 고정) | Non-stationary 또는 adversarial: bandit 을 games로 (Auer et al. 1995) |
| **Bounded rewards** (일반적으로 $[0,1]$ 또는 bounded) | Unbounded: 극한 이론 필요 |
| **Stochastic** (deterministic아님) | Adversarial bandit: worst-case guarantee (Ch2 암묵) |
| **Independent draws** | Correlated rewards: 구조 활용 (contextual bandit, Ch3 미리보기) |
| **Reward feedback** (action 후 reward 즉시) | 지연된 feedback (bandit with delays) |

---

## 📌 핵심 정리

$$\boxed{R_T = \sum_{k=1}^K \Delta_k \mathbb{E}[N_k(T)]}$$

이 한 식이 모든 bandit 분석의 출발점:
- **최적 알고리즘**: $\mathbb{E}[N_k(T)] = O(\log T / \Delta_k^2)$ 달성 → $R_T = O((\sum_k 1/\Delta_k) \log T)$
- **Naive greedy**: $\mathbb{E}[N_k(T)] = \Theta(T)$ → $R_T = \Theta(T)$
- **Uniform random**: $\mathbb{E}[N_k(T)] = \Theta(T/K)$ → $R_T = \Theta(T)$

| 항 | 정의 | 의미 |
|----|------|------|
| $\Delta_k$ | $\mu^* - \mu_k$ | 팔 $k$의 품질 부족분 |
| $\mathbb{E}[N_k(T)]$ | 팔 $k$ 사용 횟수의 기댓값 | 탐색 비율 |
| $R_T$ | Cumulative regret | 총 손실 |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Gap-decomposition $R_T = \sum_k \Delta_k \mathbb{E}[N_k(T)]$을 사용하여, 만약 어떤 정책이 모든 suboptimal arm $k$에 대해 $\mathbb{E}[N_k(T)] = o(T)$를 만족한다면 regret이 sub-linear임을 보여라.

<details>
<summary>해설</summary>

$R_T = \Delta_{\max} \sum_k \mathbb{E}[N_k(T)] = \Delta_{\max} \cdot T$가 상한입니다. 그러나 더 정밀하게, suboptimal arm들에 대해서만:

$$R_T = \sum_{k \neq k^*} \Delta_k \mathbb{E}[N_k(T)] \leq \Delta_{\min} \sum_{k \neq k^*} \mathbb{E}[N_k(T)]$$

만약 $\mathbb{E}[N_k(T)] = o(T)$ for all $k \neq k^*$이면:
$$\sum_{k \neq k^*} \mathbb{E}[N_k(T)] = o(T) \implies R_T = o(T) \quad \square$$

더욱이 $\mathbb{E}[N_k(T)] = O(\log T)$이면 $R_T = O(\log T)$ (logarithmic). $\square$

</details>

### 문제 2 (심화)

두 정책 $\pi_1$ (uniform random)과 $\pi_2$ (어떤 학습 정책)을 비교하라. Uniform은 $\mathbb{E}[N_k(T)] = T/K$ for all $k$이다. 만약 $\pi_2$가 optimal arm에 대해 $\mathbb{E}[N_{k^*}(T)] = T - o(T)$를 만족하면서 regret이 $o(T)$라면, suboptimal arm에 대한 draw 수의 상한을 구하라.

<details>
<summary>해설</summary>

$\mathbb{E}[N_{k^*}(T)] + \sum_{k \neq k^*} \mathbb{E}[N_k(T)] = T$이므로:

$$\sum_{k \neq k^*} \mathbb{E}[N_k(T)] = T - \mathbb{E}[N_{k^*}(T)] = o(T)$$

Gap-decomposition에서:
$$R_T = \sum_{k \neq k^*} \Delta_k \mathbb{E}[N_k(T)] \leq \Delta_{\max} \cdot o(T) = o(T) \quad \checkmark$$

따라서 **각 suboptimal arm은 평균적으로 $o(T)$ 횟수 선택** — lower bound (Lai-Robbins) 는 이를 $\Omega(\log T / \Delta_k^2)$로 정밀하게 한다. $\square$

</details>

### 문제 3 (논문 비평)

Robbins 1952 "Some Aspects of the Sequential Design of Experiments"는 consistent 알고리즘의 필요조건으로 "$\mathbb{E}[N_k(T)] = o(T)$ for suboptimal arms"를 제시했다. 이후 Lai-Robbins 1985는 더 강한 $\Omega(\log T)$ lower bound를 증명했다. 두 결과를 "신뢰도"측면에서 비교하라: 어느 것이 더 강한 주장인가? 실무적 의미는?

<details>
<summary>해설</summary>

**Robbins (1952)**:
- 명제: $\mathbb{E}[N_k(T)] = o(T)$ 필요 (asymptotic 필요조건)
- 강도: "regret이 sub-linear"를 정의할 뿐, 정확 rate 제시 안 함

**Lai-Robbins (1985)**:
- 명제: $\liminf \mathbb{E}[N_k(T)] / \log T \geq 1/D_{\text{KL}}$ (exact rate)
- 강도: Robbins보다 훨씬 강함 — "로그 스케일이 최선"을 증명

**"신뢰도"비교**:
- Robbins: 필요조건 ("최소한 이 정도는 필요") → 알고리즘 설계 heuristic
- Lai-Robbins: 필요충분 근접 (달성 불가능한 lowerbound) → 알고리즘의 optimality 판정

실무: Robbins는 동기 부여 (왜 log인지?), Lai-Robbins는 벤치마크 (우리 알고리즘이 최적인가?). $\square$

</details>

---

<div align="center">

[📚 README](../README.md) | [다음 ▶: Exploration-Exploitation Dilemma](./02-exploration-exploitation-dilemma.md)

</div>
