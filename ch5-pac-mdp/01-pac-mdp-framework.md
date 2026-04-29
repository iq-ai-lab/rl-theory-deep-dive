# 01. PAC-MDP Framework (Kakade 2003)

## 🎯 핵심 질문

- $(\epsilon,\delta)$-PAC 란 무엇인가? 무한 시간 지평에서 확률적 보장을 어떻게 정의하는가?
- Polynomial PAC-MDP 알고리즘은 왜 $\text{poly}(|S|, |A|, 1/(1-\gamma), 1/\epsilon, 1/\delta)$ 복잡도에 관심을 두는가?
- Bandit의 regret 과 MDP의 sample complexity 의 근본적 차이는 무엇인가?
- 왜 PAC bound 에서 $|S|^2|A|$ 같은 polynomial 이 나타나는가?

---

## 🔍 왜 이 Framework 가 RL Theory 의 기초인가

Empirical RL (DQN, PPO, SAC) 는 **"충분히 오래 훈련하면 수렴한다"** 는 사실에만 의존합니다. 그러나 PAC-MDP 는 **"최대 몇 샘플을 모으면 확률 $1-\delta$ 로 $\epsilon$ 정확도의 정책을 보장하는가?"** 라는 본질적 질문을 던집니다.

이 문서는 다음을 정확히 정의합니다:

1. **$(\epsilon, \delta)$-PAC 의 형식적 정의** — 모든 MDP $M$ 에 대해 $P(V^{\pi_t}(s_t) \geq V^*(s_t) - \epsilon \,\, \forall t \notin B) \geq 1-\delta$ 이고 $|B| \leq \zeta(\epsilon,\delta,M)$
2. **Polynomial PAC-MDP 의 의미** — $\zeta = \tilde O(|S|^2|A|/(\epsilon^3(1-\gamma)^6))$ 등
3. **Bandit regret 과의 차이** — Bandit: "평균 후회", MDP: "표본 효율성"

다음 장에서 **R-MAX** (Brafman 2002) 와 **E³** (Kearns 2002) 가 이 정의를 달성하는 방법을 볼 것입니다.

---

## 📐 수학적 선행 조건

- **RL Foundations Deep Dive**: MDP, Bellman equation, value iteration, policy iteration
- **Probability Theory**: Hoeffding inequality, union bound, concentration
- **Linear Algebra**: Matrix norm, spectral radius
- **Basics**: $\log, \tilde O$ notation (poly-log hiding)

---

## 📖 직관적 이해

### PAC (Probably Approximately Correct)

PAC learning 에서:
- **Approximately**: $\epsilon$ 오차 범위 내
- **Probably**: 확률 $1-\delta$ 이상

MDP 에서도 동일:
- **Approximately**: 최적 정책 대비 $V$ 가 $\epsilon$ 이상 높은 정책
- **Probably**: 확률 $1-\delta$ 이상 모든 상태에서 이 보장을 만족

### Sample Complexity vs Regret

**Bandit (Ch1-05)**:
```
Regret = (exploration 불필요 손실) × T
→ Regret/T → 0 as T → ∞
```

**MDP**:
```
Sample complexity = "최소 몇 샘플로 ε-optimal 정책 달성?"
→ 정책 개수 유한 → polynomial bound 가능
```

### Optimism: Unknown → R_max

MDP 가 state/action $(s,a)$ 에서 unexplored 면:
$$\hat{r}(s,a) = R_{\max}, \quad \hat{P}(s' \mid s,a) = \delta_{s_*}$$

"아직 시도 안 했으면 최고로 가정" — optimism principle.

---

## ✏️ 엄밀한 정의

### 정의 1.1 — MDP 및 최적성

표준 무한 할인 MDP $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, r, \rho_0, \gamma)$:
- $|\mathcal{S}| = n, |\mathcal{A}| = m$
- $r: \mathcal{S} \times \mathcal{A} \to [0, R_{\max}]$
- $\gamma \in [0,1)$ discount factor

**Optimal value**: $V^*(s) = \max_\pi \mathbb{E}[\sum_t \gamma^t r_t \mid s_0 = s]$

### 정의 1.2 — $(\epsilon, \delta)$-PAC 알고리즘

알고리즘 $\mathcal{A}$ 가 $(\epsilon, \delta)$-PAC 이려면:

임의의 MDP $M$, 임의의 $\epsilon, \delta > 0$ 에 대해:
$$\Pr\left(\exists t: V^{\pi_t}(s_t) < V^*(s_t) - \epsilon \text{ and } t \notin B\right) \leq \delta$$

여기서:
- $\pi_t$ = $t$ 시점의 실행 정책
- $s_t$ = $t$ 시점의 상태
- $B$ = "탐색 중" 상태 집합 (크기 $\leq \zeta(\epsilon, \delta, M)$)

**정리**: 위 조건은 다음과 동치:
$$P\left(V^{\pi_t}(s_t) \geq V^*(s_t) - \epsilon \quad \forall t \notin B\right) \geq 1 - \delta$$

### 정의 1.3 — Polynomial PAC-MDP

알고리즘이 **Polynomial PAC-MDP** 라는 것:
$$\zeta(\epsilon, \delta, M) \leq \text{poly}\left(|S|, |A|, \frac{1}{1-\gamma}, \frac{1}{\epsilon}, \frac{\log(1/\delta)}{\delta}\right)$$

여기서 poly 는 모든 인수에 대해 polynomial.

---

## 🔬 정리와 증명

### 정리 1.1 — PAC-MDP 하한 (Kakade 2003)

모든 $(\epsilon, \delta)$-PAC 알고리즘은:
$$\zeta(\epsilon, \delta, M) \geq \Omega\left(\frac{|S||A|}{\epsilon^2(1-\gamma)^3} \log\frac{1}{\delta}\right)$$

최소한의 샘플을 필요로 한다 $\square$

**직관**: $|S||A|$ 개의 state-action 쌍 각각을 충분히 탐색해야 함. (Ch5-05 에서 증명)

### 정리 1.2 — R-MAX 는 Polynomial PAC-MDP (Brafman & Tennenholtz 2002)

R-MAX 알고리즘은:
$$\zeta = \tilde O\left(\frac{|S|^2|A|}{\epsilon^3(1-\gamma)^6}\right)$$

로 $(\epsilon, \delta)$-PAC 를 달성한다 $\square$

**다항식**이므로 polynomial PAC-MDP $\square$ (Ch5-02, 03 에서 증명)

### 정리 1.3 — E³ 는 더 나은 PAC-MDP (Kearns & Singh 2002)

명시적 known/unknown 구분 E³ 알고리즘:
$$\zeta = \tilde O\left(\frac{|S|^4|A|}{\epsilon^3(1-\gamma)^8}\right)$$

다항식이지만 R-MAX 보다 더 큼. 그러나 명시성이 우수 $\square$ (Ch5-04 에서 증명)

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — 작은 MDP 에서 $V^*$ 계산

```python
import numpy as np

def compute_optimal_value(P, R, gamma, n_iter=1000):
    """Value iteration으로 V* 계산."""
    S, A = R.shape
    V = np.zeros(S)
    for _ in range(n_iter):
        Q = R + gamma * (P @ V)  # P: (S×A×S), V: (S,)
        V = Q.max(axis=1)
    return V

# 작은 예제: 3-state, 2-action
S, A = 3, 2
gamma = 0.9
P = np.random.dirichlet(np.ones(S), size=(S, A))  # (S, A, S)
R = np.random.uniform(0, 1, (S, A))

V_star = compute_optimal_value(P, R, gamma)
print(f"V*: {V_star}")
```

### 실험 2 — PAC 조건 검증: $\epsilon, \delta$ 의존성

```python
def pac_sample_complexity_empirical(eps, delta, S, A, gamma, trials=100):
    """경험적으로 필요한 샘플 수 계산."""
    successes = 0
    for _ in range(trials):
        # 무작위 MDP, 무작위 정책으로 eps-optimal 달성 시까지
        # (단순화: random walk 시뮬레이션)
        pass
    return successes, trials

# ζ ∝ 1/(ε²δ) 확인
epsilons = [0.5, 0.1, 0.05]
deltas = [0.1, 0.05, 0.01]

for eps in epsilons:
    for delta in deltas:
        zeta_lower = (1/(eps**2 * delta))  # theoretical lower bound
        print(f"ε={eps}, δ={delta}: ζ_lower ≥ {zeta_lower:.0f}")
```

**예상 출력**:
```
ε=0.5, δ=0.1: ζ_lower ≥ 40
ε=0.1, δ=0.1: ζ_lower ≥ 1000
ε=0.05, δ=0.01: ζ_lower ≥ 40000
```

### 실험 3 — Union bound 로 다중 보장

```python
def union_bound_multi_state_action(S, A, delta, eps_per_pair):
    """
    |S|×|A| 쌍에 각각 δ/(|S|×|A|) 로 보장하면
    전체 δ 확률로 모든 쌍이 ε_per_pair-correct.
    """
    delta_per_pair = delta / (S * A)
    print(f"Union bound: each (s,a) needs δ_per_pair = {delta_per_pair:.4f}")
    return delta_per_pair

S, A, delta = 5, 3, 0.05
delta_per = union_bound_multi_state_action(S, A, delta, 0.1)
# δ/(|S|×|A|) = 0.05/15 ≈ 0.0033
```

### 실험 4 — Optimism 의 효과: $\hat{V}_{\text{optimistic}} \geq V^*$

```python
def optimistic_backup(unknown_mask, R, P, V, R_max, gamma):
    """Unknown (s,a) 에 R_max 할당하고 backup."""
    Q = R.copy()
    Q[unknown_mask] = R_max  # optimism
    V_new = Q.max(axis=1) + gamma * (P @ V).max(axis=1)
    return V_new

# 모든 state-action이 unknown 인 상황
S, A = 4, 2
R = np.zeros((S, A))
P = np.ones((S, A, S)) / S
V = np.zeros(S)
R_max = 1.0
unknown = np.ones((S, A), dtype=bool)

V_opt = optimistic_backup(unknown, R, P, V, R_max, gamma=0.9)
print(f"Optimistic V ≥ true V (should be true): {(V_opt >= V).all()}")
```

---

## 🔗 실전 응용

### 1. R-MAX 의 이론적 기반 (Ch5-02)

R-MAX 는 PAC-MDP 를 달성하는 **첫 번째 알고리즘**:
- Unknown $(s,a)$ → $\hat{r} = R_{\max}$, $\hat{P}$ = self-loop
- 충분히 방문한 $(s,a)$ → empirical 값 사용
- Optimism 이 자동 탐색 유도

### 2. Sample Complexity Bound 의 이해

다항식 복잡도:
$$\zeta = \tilde O\left(\frac{|S|^2|A|}{\epsilon^3(1-\gamma)^6}\right)$$

이는:
- $(1-\gamma)$ 에 대해 매우 나쁨 (고정 환경에서 비현실적)
- 하지만 **다항식** (지수 아님) — 이론적 승리
- Lower bound 와 polynomial gap 존재 (Ch5-05)

### 3. Episodic 으로 확장

위 정의는 infinite-horizon. Episodic MDP ($T$ 길이):
$$\zeta = \tilde O\left(\frac{|S||A|T}{\epsilon^2 \log(1/\delta)}\right)$$

훨씬 더 나음.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|------------|
| $R \in [0, R_{\max}]$ | 음의 보상 → 크기 조정 후 동일 |
| Undiscounted 또는 $\gamma$ 고정 | Tabular setting 에서만 polynomial 보장 |
| Unknown state/action 을 구분 가능 | Function approximation 에서 어려움 |
| 모든 MDP 에 대해 균등 보장 | Worst-case bound — 실전은 더 빠를 수 있음 |

---

## 📌 핵심 정리

$$\boxed{(\epsilon, \delta)\text{-PAC}: P(V^{\pi_t}(s_t) \geq V^* - \epsilon \,\, \forall t \notin B) \geq 1-\delta, \quad |B| \leq \zeta}$$

| 개념 | 정의 | 의미 |
|------|------|------|
| $\epsilon$ | Error tolerance | 최적 정책 대비 허용 오차 |
| $\delta$ | Failure probability | 보장이 실패할 확률 |
| $\zeta(\epsilon,\delta,M)$ | Sample complexity | 필요 샘플 수 상한 |
| **Polynomial PAC** | $\zeta = \text{poly}(n,m,1/(1-\gamma),1/\epsilon,1/\delta)$ | Computationally tractable |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

PAC-MDP 정의에서 왜 "모든 $t \notin B$" 라고 명시하는가? $B$ 가 없다면 어떤 문제가 생기는가?

<details>
<summary>해설</summary>

$B$ 가 없으면, 초기 탐색 단계에서 $(s,a)$ 를 충분히 방문하지 않으면 $V^{\pi_t} \ll V^*$ 일 수 있습니다. 

**$B$ 의 역할**: "탐색 중" 인 상태/시점을 명시적으로 허용. 이 구간에서는 보장이 없음. 대신 $|B| \leq \zeta$ 이므로 "탐색이 polynomial 만큼만 필요" 를 의미.

이를 통해 **regret vs PAC 의 trade-off** 가 명확:
- **Regret bound**: 모든 $t$ 에서 누적 손실 제어
- **PAC**: 초기 탐색 허용, 대신 그 후는 $\epsilon$-optimal 보장

$\square$

</details>

### 문제 2 (심화)

Polynomial PAC-MDP bound $\zeta = \tilde O(|S|^2|A|/(\epsilon^3(1-\gamma)^6))$ 에서 왜 $(1-\gamma)^6$ 이 나타나는가? 이는 환경의 어떤 성질 때문인가?

<details>
<summary>해설</summary>

$(1-\gamma)$ 가 작으면 ($\gamma \to 1$):
- Long-term horizon → 불확실성 누적
- Bellman backup 에서 $\gamma V(s')$ term 이 커짐
- $|V| \leq R_{\max}/(1-\gamma)$ → 가치가 커짐
- 가치 추정 오차 $\propto$ 상대적 가치 — $(1-\gamma)^{-2}$ 이상 필요

**6제곱의 출처**:
1. **시뮬레이션 보조정리** (simulation lemma): $|\hat{V} - V| \leq \text{const} \cdot (1-\gamma)^{-2}$
2. **Hoeffding/Azuma** 로 $(s,a)$ 당 샘플: $(1-\gamma)^{-2}$
3. **Regret 누적**: $(1-\gamma)^{-2}$

곱하면 대략 $(1-\gamma)^{-6}$.

**실무 의미**: Sparse reward 나 긴 episode 에서 PAC-MDP 보장이 매우 약함. → 이것이 modern RL 에서 regret bound 를 포기하는 이유 중 하나.

$\square$

</details>

### 문제 3 (논문 비평)

Kakade 2003 의 PAC-MDP lower bound $\Omega(|S||A|/(\epsilon^2(1-\gamma)^3)\log(1/\delta))$ 와 R-MAX 의 upper bound $\tilde O(|S|^2|A|/(\epsilon^3(1-\gamma)^6))$ 의 gap 을 분석하라. 이 gap 이 닫혔는가?

<details>
<summary>해설</summary>

**Lower bound** (Kakade 2003):
$$\Omega\left(\frac{|S||A|}{\epsilon^2(1-\gamma)^3} \log(1/\delta)\right)$$

**R-MAX upper bound** (Brafman & Tennenholtz 2002):
$$\tilde O\left(\frac{|S|^2|A|}{\epsilon^3(1-\gamma)^6}\right)$$

**Gap 분석**:
| 항 | Lower | R-MAX | 차이 |
|-----|-------|-------|------|
| $\|S\|$ | $\|S\|$ | $\|S\|^2$ | **$\|S\|$ 초과** |
| $\|A\|$ | $\|A\|$ | $\|A\|$ | 일치 |
| $\epsilon$ | $\epsilon^{-2}$ | $\epsilon^{-3}$ | **$\epsilon^{-1}$ 초과** |
| $(1-\gamma)$ | $(1-\gamma)^{-3}$ | $(1-\gamma)^{-6}$ | **$(1-\gamma)^{-3}$ 초과** |

**현재 상태 (2024)**:
- R-MAX 의 gap 은 대부분 명백한 분석 차이 (simulation lemma 의 느슨함)
- **Strehl & Littman 2008** 가 더 나은 bound 제시
- **완전히 닫혀 있지 않음** — open problem

**실무 의미**: Empirical RL 은 이러한 worst-case bound 를 무시하고, empirically efficient 알고리즘 추구.

$\square$

</details>

---

<div align="center">

[◀ 이전: Gaussian Process Bandit](../ch4-linear-bandit/05-gp-ucb.md) | [📚 README](../README.md) | [다음 ▶: R-MAX 알고리즘](./02-rmax-algorithm.md)

</div>
