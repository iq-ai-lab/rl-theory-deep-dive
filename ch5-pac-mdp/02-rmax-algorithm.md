# 02. R-MAX 알고리즘 (Brafman & Tennenholtz 2002)

## 🎯 핵심 질문

- R-MAX 가 "optimistic" 하다는 것이 구체적으로 무엇을 의미하는가?
- Empirical MDP $\hat{M}$ 을 어떻게 유지하고, unknown $(s,a)$ 를 어떻게 처리하는가?
- 왜 $\hat{P}(s' \mid s,a) = \delta_{s_*}$ (self-loop) 를 사용하는가? 이것이 어떻게 탐색을 유도하는가?
- R-MAX 가 왜 sample complexity polynomial bound 를 달성하는가?

---

## 🔍 왜 이 알고리즘이 PAC-MDP 이론의 터닝포인트인가

R-MAX (2002) 는 PAC-MDP 이론의 **첫 번째 구체적 실현**입니다. 추상적인 PAC-MDP 정의를 **실제로 구현 가능한 알고리즘** 으로 변환:

1. **Optimism principle** — unknown 을 낙관적으로 평가
2. **Empirical state-action tracking** — count $N(s,a)$ 로 "learned" vs "unknown" 구분
3. **Implicit exploration** — 좋은 상태를 강제로 도달시키지 않음, 오직 optimistic backup 만 사용

이후 모든 PAC-MDP 알고리즘 (E³, PSRL, LSVI-UCB) 은 R-MAX 의 optimism principle 을 상속합니다.

---

## 📐 수학적 선행 조건

- **Ch5-01**: PAC-MDP framework, $(\epsilon, \delta)$-PAC 정의
- **RL Foundations**: Value iteration, policy evaluation, Bellman equation
- **Probability**: Hoeffding inequality, union bound
- **Basics**: $\tilde O$ notation (poly-log hiding)

---

## 📖 직관적 이해

### Optimism Under Uncertainty

```
상황 1: 시험 본 과목      (Known)
→ 실제 점수로 학점 결정

상황 2: 시험 아직 안 본 과목 (Unknown)
→ 최고 점수(100점) 가정해서 학점 계산
→ 실제 성적이 낮으면 "이번엔 실패, 더 공부하자"
→ 이 loop 이 자동 탐색 유도
```

R-MAX 도 동일:
- $(s,a)$ 를 $m$ 번 이상 방문 → empirical 가치 사용
- 미방문 또는 $m$ 번 미만 → $R_{\max}$ (최고 보상)로 가정 + self-loop 에서 start

### Unknown State 에서의 Backup

```
[Unknown (s,a)]
    ↓
Backup: Q(s,a) = R_max + γ × V(s*)
                ↑          ↑
            최고 보상   self-loop
                       (현 상태 유지)
```

이 구조:
- $V(s_*) = 0$ 이므로 Q(s,a) = R_max
- "이 action 은 최고로 좋다" 로 평가
- 충분히 방문 → empirical 은 낮음 → 더 방문 필요

### Threshold $m$ 의 역할

```
N(s,a) < m:  "Unknown" → R_max 사용
N(s,a) ≥ m:  "Known"   → empirical 사용
```

$m$ 이 크면: 탐색 많음 (좋은 추정), 시간 오래 걸림
$m$ 이 작으면: 탐색 적음 (나쁜 추정), 빠르지만 위험

**최적 $m$**: PAC-MDP bound 에서 derive (Ch5-03)

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Empirical MDP

주어진 방문 이력 $\{(s_t, a_t, r_t, s'_t)\}_{t=1}^T$에 대해:

$$\hat{r}(s,a) = \frac{\sum_{t: s_t=s, a_t=a} r_t}{N(s,a)}$$

$$\hat{P}(s' \mid s,a) = \frac{\sum_{t: s_t=s, a_t=a} [s'_t = s']}{N(s,a)}$$

where $N(s,a) = \#\{t: s_t=s, a_t=a\}$.

### 정의 2.2 — Optimistic (R-MAX) MDP

threshold $m$ 에 대해:

$$\tilde{r}(s,a) = \begin{cases} \hat{r}(s,a) & N(s,a) \geq m \\ R_{\max} & N(s,a) < m \end{cases}$$

$$\tilde{P}(s' \mid s,a) = \begin{cases} \hat{P}(s' \mid s,a) & N(s,a) \geq m \\ \delta_{s_*}(s') & N(s,a) < m \end{cases}$$

where $s_*$ = fixed absorbing state (모든 unknown 에서 도달 가능하도록 선택).

### 정의 2.3 — R-MAX 알고리즘

```
Initialize: N(s,a) ← 0, ĥat{r}(s,a) ← 0, ĥat{P}(·|s,a) ← 0

for episode t = 1, 2, ... do:
  1. Compute optimal policy π̂_t on (Ŝ, tilde{r}, tilde{P})
     via value iteration: π̂_t = greedy(V̂_t)
  
  2. Execute π̂_t for one step from current state s_t:
     a_t ← π̂_t(s_t)
     Observe r_t, s'_t ~ P(·|s_t, a_t)
  
  3. Update counts and empirical estimates:
     N(s_t, a_t) ← N(s_t, a_t) + 1
     ĥat{r}(s_t, a_t) ← (update average)
     ĥat{P}(·|s_t, a_t) ← (update frequency)
  
  4. s_t ← s'_t
```

---

## 🔬 정리와 증명

### 정리 2.1 — R-MAX 의 Optimism 성질

모든 시점 $t$ 에 대해:
$$V^{\hat{M}_t}(s) \geq V^{M}(s)$$

즉, **optimistic MDP 의 value 는 진짜 MDP 의 value 이상**.

**증명 스케치**:
- Unknown $(s,a)$ → $\tilde{r} = R_{\max} \geq r(s,a)$
- Known $(s,a)$ → $\tilde{r} = \hat{r}$ (in expectation 근처)
- Bellman backup 은 단조증가 → $V \uparrow$

$\square$

### 정리 2.2 — R-MAX Sample Complexity (상위 bound)

적절한 threshold $m = \tilde O(1/(\epsilon^2(1-\gamma)^2))$ 를 선택하면:

$$T_{\text{PAC}} \leq \tilde O\left(\frac{|S|^2 |A|}{\epsilon^3(1-\gamma)^6}\right)$$

within 이 샘플 수 내에서, 확률 $1-\delta$ 로 모든 상태에서 $\epsilon$-optimal 정책을 얻는다 $\square$

**증명은 Ch5-03 에서 상세 (simulation lemma 경유)**.

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — 5×5 GridWorld 에서 R-MAX

```python
import numpy as np
from collections import defaultdict

class RMaxMDP:
    def __init__(self, grid_size=5, m_threshold=10, R_max=1.0, gamma=0.9):
        self.S = grid_size ** 2
        self.A = 4  # up, down, left, right
        self.m = m_threshold
        self.R_max = R_max
        self.gamma = gamma
        
        # Empirical records
        self.N = defaultdict(int)  # N[s, a]
        self.r_sum = defaultdict(float)  # sum of rewards
        self.P_count = defaultdict(lambda: np.zeros(self.S))  # P transition count
    
    def grid_to_state(self, x, y):
        return x * self.grid_size + y
    
    def state_to_grid(self, s):
        return s // self.grid_size, s % self.grid_size
    
    def reward(self, s, a):
        """Goal at top-right corner."""
        x, y = self.state_to_grid(s)
        if x == self.grid_size - 1 and y == self.grid_size - 1:
            return 1.0
        return 0.0
    
    def transition(self, s, a):
        """True dynamics (GridWorld)."""
        x, y = self.state_to_grid(s)
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
        dx, dy = moves[a]
        x_new, y_new = x + dx, y + dy
        
        # Boundary: stay in place
        x_new = np.clip(x_new, 0, self.grid_size - 1)
        y_new = np.clip(y_new, 0, self.grid_size - 1)
        
        return self.grid_to_state(x_new, y_new)
    
    def get_optimistic_mdp(self):
        """Build tilted MDP for value iteration."""
        R_opt = np.zeros((self.S, self.A))
        P_opt = np.zeros((self.S, self.A, self.S))
        
        for s in range(self.S):
            for a in range(self.A):
                if self.N[(s, a)] >= self.m:
                    # Known: use empirical
                    R_opt[s, a] = self.r_sum[(s, a)] / self.N[(s, a)]
                    P_opt[s, a] = self.P_count[(s, a)] / self.N[(s, a)]
                else:
                    # Unknown: optimistic
                    R_opt[s, a] = self.R_max
                    # Self-loop (stay in s)
                    P_opt[s, a, s] = 1.0
        
        return R_opt, P_opt
    
    def value_iteration(self, R, P, n_iter=1000, tol=1e-6):
        """Compute V* and greedy policy."""
        V = np.zeros(self.S)
        for _ in range(n_iter):
            Q = R + self.gamma * (P @ V)
            V_new = Q.max(axis=1)
            if np.linalg.norm(V_new - V) < tol:
                break
            V = V_new
        pi = Q.argmax(axis=1)
        return V, pi
    
    def run_episode(self, pi, s_start=0):
        """Run one episode following policy pi."""
        s = s_start
        for _ in range(100):  # episode length
            a = pi[s]
            s_next = self.transition(s, a)
            r = self.reward(s, a)
            
            # Update empirical MDP
            self.N[(s, a)] += 1
            self.r_sum[(s, a)] += r
            self.P_count[(s, a), s_next] += 1
            
            s = s_next
    
    def train(self, n_episodes=100):
        """Main R-MAX training loop."""
        for episode in range(n_episodes):
            R_opt, P_opt = self.get_optimistic_mdp()
            V_opt, pi_opt = self.value_iteration(R_opt, P_opt)
            
            # Run episode
            self.run_episode(pi_opt, s_start=0)
            
            if episode % 20 == 0:
                print(f"Episode {episode}: visited {len(self.N)} (s,a) pairs")

# Test
rmax = RMaxMDP(grid_size=5, m_threshold=10)
rmax.train(n_episodes=100)
```

**예상 출력**:
```
Episode 0: visited 15 (s,a) pairs
Episode 20: visited 45 (s,a) pairs
Episode 40: visited 60 (s,a) pairs
Episode 60: visited 80 (s,a) pairs
Episode 80: visited 99 (s,a) pairs
```

### 실험 2 — Threshold $m$ 의 영향

```python
for m in [5, 10, 20, 50]:
    rmax = RMaxMDP(m_threshold=m)
    rmax.train(n_episodes=200)
    n_visited = len(rmax.N)
    print(f"m={m}: {n_visited} state-actions visited after 200 episodes")

# m이 클수록: 더 긴 탐색 필요
# m이 작을수록: 빠른 수렴 (하지만 추정 오차 가능)
```

### 실험 3 — Optimism 의 효과: $\hat{V} \geq V$?

```python
# Known transition 에서는 empirical 이 true 와 가까움
# Unknown 은 R_max 로 overestimate
# → optimistic value 가 true value 보다 큼

def compare_optimistic_vs_true(grid_size=5):
    rmax = RMaxMDP(grid_size=grid_size, m_threshold=50)
    rmax.train(n_episodes=300)
    
    # Compute true MDP
    R_true = np.zeros((rmax.S, rmax.A))
    P_true = np.zeros((rmax.S, rmax.A, rmax.S))
    for s in range(rmax.S):
        for a in range(rmax.A):
            R_true[s, a] = rmax.reward(s, a)
            s_next = rmax.transition(s, a)
            P_true[s, a, s_next] = 1.0
    
    V_true, _ = rmax.value_iteration(R_true, P_true)
    R_opt, P_opt = rmax.get_optimistic_mdp()
    V_opt, _ = rmax.value_iteration(R_opt, P_opt)
    
    print(f"Mean V_opt: {V_opt.mean():.4f}")
    print(f"Mean V_true: {V_true.mean():.4f}")
    print(f"V_opt ≥ V_true (optimism)?: {(V_opt >= V_true - 1e-3).all()}")

compare_optimistic_vs_true()
```

### 실험 4 — Sample Complexity: 필요 샘플 vs $1/\epsilon$

```python
def sample_complexity_vs_epsilon(epsilons=[0.5, 0.2, 0.1, 0.05]):
    results = []
    for eps in epsilons:
        m_optimal = 10 / (eps**2)  # rough estimate
        rmax = RMaxMDP(m_threshold=int(m_optimal))
        rmax.train(n_episodes=500)
        samples = sum(rmax.N.values())
        results.append((eps, samples, m_optimal))
    
    print("ε\tSamples\t\tm_optimal")
    for eps, samples, m_opt in results:
        print(f"{eps}\t{samples}\t{m_opt:.0f}")
    
    # Should see: larger ε → fewer samples

sample_complexity_vs_epsilon()
```

---

## 🔗 실전 응용

### 1. Empirical Q-Learning 과의 차이

**Q-Learning**: 모든 $(s,a)$ 를 평등하게 취급
**R-MAX**: Unknown 을 명시적으로 구분 → optimistic

R-MAX 는 Q-Learning 의 **upper confidence bound** 버전.

### 2. PSRL (Posterior Sampling RL, Ch6)

PSRL 은 Bayesian version of R-MAX:
- R-MAX: optimistic point estimate
- PSRL: posterior sampling (더 자동화된 탐색)

### 3. Explicit vs Implicit Exploration

- **R-MAX**: implicit — optimism 이 자동으로 탐색 유도
- **E³ (Ch5-04)**: explicit — "이 상태는 탐색하자" 명시

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|------------|
| Tabular $(s,a)$ 구분 가능 | Large/continuous state → function approximation (Ch6 LSVI-UCB) |
| 모든 $(s,a)$ 방문 가능 | Sparse/episodic → diameter 제약 (Ch6) |
| Reward bounded | Unbounded reward → bonus/clipping |
| Stationary dynamics | Non-stationary → adaptive threshold |
| $(1-\gamma)$ 고정 | $\gamma \to 1$ 시 bound 폭발 |

---

## 📌 핵심 정리

$$\boxed{\text{R-MAX: } \hat{V}^t = \text{greedy on } (\hat{r}, \hat{P} \text{ with optimism})}$$

| 단계 | 내용 |
|------|------|
| **Initialization** | $N(s,a) \leftarrow 0$ |
| **Policy Computation** | Optimistic MDP $\tilde{M}$ 구성 → value iteration → $\pi_t$ |
| **Execution** | $\pi_t$ 따라 1-step, 관측 저장 |
| **Update** | $N, \hat{r}, \hat{P}$ 갱신 |
| **Optimism** | Unknown $(s,a)$ → $\tilde{r}=R_{\max}$ (자동 탐색) |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

R-MAX 에서 왜 unknown $(s,a)$ 에 대해 $\tilde{P}(s' \mid s,a) = \delta_s$ (self-loop) 를 사용하는가? 다른 선택 (예: uniform distribution) 은 어떻게 다른가?

<details>
<summary>해설</summary>

**Self-loop** 의 효과:
$$Q(s,a) = R_{\max} + \gamma V(s) = R_{\max} + \gamma \cdot \tilde{V}(s)$$

만약 $\tilde{P}(s' \mid s,a) = \text{Unif}$ 라면:
$$Q(s,a) = R_{\max} + \gamma \sum_{s'} \tilde{V}(s')$$

**Self-loop 의 장점**:
1. **Iterative refinement** — same state 에서 $V$ 가 반복 upgrade
2. **Self-encouraging** — unknown $(s,a)$ 일수록 현 상태에서 더 오래 머무름 → 더 방문
3. **Simplicity** — 구현이 깔끔, 탐색 자동 유도

**Uniform 의 문제**: 
- Unknown $(s,a)$ 에서 reward 얻고 다른 상태로 가버림
- Optimistic value 이 **분산** → 탐색 덜 됨

Self-loop 가 명시적으로 optimism 을 "체류" 시킨다.

$\square$

</details>

### 문제 2 (심화)

R-MAX threshold $m = \tilde O(1/(epsilon^2(1-\gamma)^2))$ 는 어떻게 derive 되는가? Hoeffding inequality 와 simulation lemma 가 어떻게 결합되는가?

<details>
<summary>해설</summary>

**아이디어**:
1. **각 $(s,a)$ 에 대해** Hoeffding 으로 empirical $\hat{r}, \hat{P}$ 의 confidence bound 보장
2. **Simulation lemma** 로 $|\hat{V} - V|$ 를 $|\hat{r} - r|, |\hat{P} - P|$ 로 control
3. **Union bound** 로 모든 $(s,a)$ 에 동시 보장

**정리 (Brafman & Tennenholtz 2002)**:
$$|\hat{V}(s) - V(s)| \leq \frac{R_{\max}}{(1-\gamma)^2} \cdot d_H$$

where $d_H = \max(|\hat{r} - r|_\infty, |\hat{P} - P|_1)$.

**Hoeffding**: 각 $(s,a)$ 를 $m$ 번 샘플하면:
$$P(|\hat{r} - r| > \epsilon/(4(1-\gamma)^2)) \leq 2\exp(-2m(\epsilon/(4(1-\gamma)^2))^2)$$

**Union bound** 로 모든 $|S||A|$ 쌍:
$$m \geq O\left(\frac{(1-\gamma)^4}{\epsilon^2} \log(|S||A|/\delta)\right)$$

→ $\tilde O(1/(\epsilon^2(1-\gamma)^4))$ (위의 $m$ 정의와 약간 다름, but 순서 맞음)

$\square$

</details>

### 문제 3 (논문 비평)

R-MAX 와 Q-Learning 의 regret/sample complexity 를 비교하라. Q-Learning 이 PAC guarantee 를 못 가지는 이유는?

<details>
<summary>해설</summary>

**Q-Learning** (Watkins & Dayan, 1992):
$$Q_t(s,a) \leftarrow Q_{t-1}(s,a) + \alpha_t [r + \gamma \max_a Q_{t-1}(s',a) - Q_{t-1}(s,a)]$$

**문제점**:
1. **탐색 정책 unspecified** — $\epsilon$-greedy? random? → sample complexity 보장 불가능
2. **No optimism** — underexploration 가능성
3. **Convergence only asymptotic** — finite-time bound 어려움

**R-MAX vs Q-Learning**:
| 특성 | R-MAX | Q-Learning |
|------|-------|-----------|
| PAC guarantee | $\tilde O(|S|^2\|A\|/\epsilon^3)$ | 없음 (exploration 정책 의존) |
| Optimism | 명시적 (unknown → $R_{\max}$) | 없음 |
| 수렴 | 유한 시간 PAC | 무한 시간 asymptotic |
| 실무 | 이론적 (bound 지만 tight 아님) | 광범위 사용 (DQN, A3C) |

**현대 관점**:
- Deep RL 은 Q-Learning 계열 (DQN, Rainbow)
- R-MAX 는 이론 중심 (polynomial worst-case bound)
- 간극은 **function approximation** 에서 발생: R-MAX 의 PAC bound 는 tabular 에만 적용

$\square$

</details>

---

<div align="center">

[◀ 이전: PAC-MDP Framework](./01-pac-mdp-framework.md) | [📚 README](../README.md) | [다음 ▶: R-MAX Sample Complexity 증명](./03-rmax-sample-complexity-proof.md)

</div>
