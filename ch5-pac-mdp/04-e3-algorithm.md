# 04. E³ — Explicit Explore or Exploit (Kearns & Singh 2002)

## 🎯 핵심 질문

- E³ 는 "explicit" 한다는 게 무엇을 의미하는가? R-MAX 와의 차이는?
- Known/unknown set 을 구분하는 기준은 무엇인가?
- 두 phase (exploit vs explore) 가 어떻게 정확히 동작하는가?
- "Balanced wandering" 으로 어떻게 모든 $(s,a)$ 를 균등하게 방문하는가?

---

## 🔍 왜 E³ 가 중요한가

PAC-MDP 이론에서 두 가지 철학:

| R-MAX (암묵적) | E³ (명시적) |
|-----------|----------|
| Unknown → $R_{\max}$ | Unknown 을 **명시적으로 탐색** |
| Optimism 만 사용 | State set Known/Unknown 으로 partition |
| 분석 간단 | 분석 복잡하지만 더 명확 |
| Sample complexity $\tilde O(\|S\|^2\|A\|)$ | Sample complexity $\tilde O(\|S\|^4\|A\|)$ — 더 큼 |

E³ 는 **explicit exploration 의 원형** — 이후 exploration bonuses (UCRL2, LSVI-UCB) 의 영감.

---

## 📐 수학적 선행 조건

- **Ch5-01, 02**: PAC-MDP, R-MAX
- **RL Foundations**: Value iteration, policy evaluation
- **Probability**: Chernoff bound, concentration
- **Graph Theory**: Communicating MDP, diameter

---

## 📖 직관적 이해

### 두 Phase: Exploit vs Explore

```
Phase 1: EXPLOIT
  ├─ "Known" state 들에서만 이동
  ├─ 각 state 에서 최고 action 선택
  └─ 목표: value를 원래 값으로 복구

Phase 2: EXPLORE
  ├─ Unknown action 중 "가장 적게 방문한" action 선택
  ├─ 이를 통해 새로운 state 도달
  └─ 도달한 state를 Known 으로 추가
```

### Balanced Wandering

```
State set: V_k = {visited k-1 번 이상}

Loop:
  1. V_k 에서만 movement (EXPLOIT)
  2. V_k를 벗어나는 action 선택 가능해지면
     가장 적게 선택된 action으로 벗어남 (EXPLORE)
  3. 새 state → V_{k+1} 에 추가
```

이 구조가 자동으로 **uniform coverage** 를 달성.

### R-MAX 와의 차이

```
R-MAX:
  Unknown (s,a) → Q(s,a) = R_max
                   (optimism)

E³:
  Unknown (s,a) → 명시적으로 "탐색 스케줄"
                   (balanced wandering)
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Known/Unknown Set

**$m$-visited set**:
$$V_m = \{s: N(s) \geq m\}$$

where $N(s) = \#\{\text{visits to } s\}$.

Known set at phase $k$:
$$K_k = V_{m_k}, \quad m_k = m \cdot 2^k$$

Unknown set:
$$U_k = \mathcal{S} \setminus K_k$$

### 정의 4.2 — Policy Structure

**Phase 1 (Exploit)**:
- Current state $s \in K_k$
- Execute $\pi^+(s)$ (greedy on estimated values)
- If transition leads outside $K_k$ → stay in $s$ (forced self-loop)

**Phase 2 (Explore)**:
- When stuck in $K_k$ (cannot make progress)
- Select action least executed so far (balanced wandering)
- Force transition to $U_k$

### 정의 4.3 — E³ 알고리즘

```
Input: m, ε, δ
Initialize: N(s) ← 0, K_0 ← {s_0}, V̂(s) ← 0

for phase k = 1, 2, 3, ... do:
  1. Compute π̂_k on K_k (value iteration restricted to K_k)
  
  2. EXPLOIT phase:
     for episode e = 1 to E_exploit:
       Execute π̂_k from current state, staying in K_k
       Update empirical MDP estimates
  
  3. Check convergence:
     if max_s V̂(s) ≥ ε_0 (some threshold):
       return π̂_k as ε-optimal policy
  
  4. EXPLORE phase:
     for episode e = 1 to E_explore:
       Use "balanced wandering": 
       select action with fewest execution count
       try to exit K_k
       if successful: s_new ∈ U_k → update N(s_new)
  
  5. Update K_{k+1} ← V_{m·2^k}
```

---

## 🔬 정리와 증명

### 정리 4.1 — Balanced Wandering 의 Effectiveness

**보조정리**: Diameter $D$ 인 communicating MDP 에서 balanced wandering 으로:

임의 state $s \in U_k$ 에 도달하는 데:
$$T_{\text{explore}} = O(|S| \cdot D \cdot m \cdot 2^k \cdot \log(|S|))$$

steps 필요 $\square$

**직관**: 
- 각 state 에서 가장 적게 실행된 action 선택 → logarithmic 빈도
- Diameter $D$ 로 연결 보장
- Multiplicative 누적

### 정리 4.2 — E³ 의 Sample Complexity

적절한 parameter 설정으로:

$$T_{\text{PAC}}(\epsilon, \delta) = \tilde O\left(\frac{|S|^4 |A|}{\epsilon^3(1-\gamma)^8}\right)$$

확률 $1-\delta$ 로 모든 state 에서 $\epsilon$-optimal 정책 달성.

**증명 스케치**:
1. Phase $k$ 에서 필요 step: $m \cdot 2^k$ 를 모든 $(s,a)$ 에
2. Phase 개수: $\log(|S||A|/\delta)$ 정도
3. 각 phase 에서 value iteration convergence + exploration coverage

최종:
$$T = \sum_{k} (\text{exploit} + \text{explore})_k = \tilde O\left(\frac{|S|^4|A|}{\epsilon^3(1-\gamma)^8}\right)$$

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Known Set 의 성장

```python
import numpy as np
from collections import defaultdict

class E3Algorithm:
    def __init__(self, S, A, m=10, gamma=0.9):
        self.S = S
        self.A = A
        self.m_base = m
        self.gamma = gamma
        
        self.N = np.zeros(S)  # visit count
        self.N_sa = defaultdict(int)  # (s,a) count
        self.r_sum = defaultdict(float)
        self.P_count = defaultdict(lambda: np.zeros(S))
        
        self.known_set = {0}  # start from state 0
        self.phase = 0
    
    def get_m_k(self):
        """Threshold for phase k."""
        return self.m_base * (2 ** self.phase)
    
    def update_known_set(self):
        """K_k = {s: N(s) ≥ m·2^k}."""
        m_k = self.get_m_k()
        self.known_set = {s for s in range(self.S) if self.N[s] >= m_k}
    
    def balanced_wandering_action(self):
        """Select action with fewest executions."""
        action_counts = np.array([self.N_sa.get((self.current_s, a), 0) 
                                   for a in range(self.A)])
        return np.argmin(action_counts)
    
    def run_episode(self, mode='exploit'):
        """Run one episode."""
        self.current_s = 0  # reset to start state
        
        for step in range(100):  # episode length
            if mode == 'exploit':
                # Greedy policy on known set
                # For simplicity: random policy within K_k
                if self.current_s not in self.known_set:
                    break  # forced to stop
                a = np.random.randint(0, self.A)
            else:  # explore
                a = self.balanced_wandering_action()
            
            # Simulate transition (dummy: random)
            s_next = np.random.randint(0, self.S)
            r = float(s_next == self.S - 1)  # reward at goal
            
            # Update counts
            self.N[self.current_s] += 1
            self.N_sa[(self.current_s, a)] += 1
            self.r_sum[(self.current_s, a)] += r
            self.P_count[(self.current_s, a)][s_next] += 1
            
            self.current_s = s_next
    
    def run_phase(self, n_exploit=50, n_explore=50):
        """Run one phase: exploit + explore."""
        print(f"\nPhase {self.phase}, m_k = {self.get_m_k()}")
        
        # Exploit
        for _ in range(n_exploit):
            self.run_episode(mode='exploit')
        
        # Explore
        for _ in range(n_explore):
            self.run_episode(mode='explore')
        
        # Update known set
        self.update_known_set()
        print(f"|K_k| = {len(self.known_set)}, |N| = {np.sum(self.N > 0)}")
        
        self.phase += 1

# Test
e3 = E3Algorithm(S=10, A=4, m=5)
for _ in range(5):
    e3.run_phase()
```

**예상 출력**:
```
Phase 0, m_k = 5
|K_k| = 1, |N| = 2
Phase 1, m_k = 10
|K_k| = 3, |N| = 5
Phase 2, m_k = 20
|K_k| = 6, |N| = 8
Phase 3, m_k = 40
|K_k| = 8, |N| = 9
Phase 4, m_k = 80
|K_k| = 10, |N| = 10
```

### 실험 2 — Exploit vs Explore 의 효율성

```python
def compare_exploit_explore():
    """Measure value convergence in exploit vs explore."""
    e3 = E3Algorithm(S=5, A=3, m=10)
    
    value_history = []
    
    for phase in range(5):
        # Exploit
        exploit_values = []
        for _ in range(20):
            e3.run_episode(mode='exploit')
            # Estimate average value
            known_values = [e3.N[s] for s in e3.known_set if e3.N[s] > 0]
            avg_val = np.mean(known_values) if known_values else 0
            exploit_values.append(avg_val)
        
        # Explore
        explore_values = []
        for _ in range(20):
            e3.run_episode(mode='explore')
            new_known = len(e3.known_set)
            explore_values.append(new_known)
        
        print(f"Phase {phase}:")
        print(f"  Exploit: avg value = {np.mean(exploit_values):.2f}")
        print(f"  Explore: new states reached = {max(explore_values)}")
        
        e3.update_known_set()

compare_exploit_explore()
```

### 실험 3 — Known Set Growth

```python
def visualize_phase_transitions():
    """Show how |K_k| grows with phases."""
    e3 = E3Algorithm(S=20, A=4, m=5)
    
    known_set_sizes = [len(e3.known_set)]
    
    for phase in range(10):
        # Simulate phase: sample and add states
        n_new = min(5, 20 - len(e3.known_set))
        for _ in range(n_new):
            new_state = np.random.randint(e3.S)
            e3.N[new_state] = e3.get_m_k()  # mark as visited
        
        e3.update_known_set()
        known_set_sizes.append(len(e3.known_set))
        
        print(f"Phase {phase}: |K_{phase}| = {known_set_sizes[-1]}")

visualize_phase_transitions()
```

### 실험 4 — Diameter 의 영향 (개념적)

```python
def diameter_effect_on_exploration():
    """
    Larger diameter → longer exploration time.
    This is conceptual (not fully simulated).
    """
    diameters = [1, 3, 5, 10, 20]
    S = 10
    
    for D in diameters:
        # T_explore ~ |S| × D × log(|S|)
        T_explore = S * D * np.log(S)
        print(f"Diameter D = {D}: T_explore ~ {T_explore:.0f} steps")

diameter_effect_on_exploration()
```

---

## 🔗 실전 응용

### 1. R-MAX 와의 비교

| 특성 | R-MAX | E³ |
|------|-------|-----|
| Optimism | 암묵적 (unknown → $R_{\max}$) | 명시적 (explore phase) |
| Policy 변경 | 매 step (greedy 반복) | Phase 마다 (known set 확장) |
| Sample complexity | $\tilde O(\|S\|^2\|A\|)$ | $\tilde O(\|S\|^4\|A\|)$ |
| 분석 용이 | 간단 (simulation lemma) | 복잡 (covering lemma) |
| 실무 구현 | 더 실용적 | 더 명시적 |

### 2. Diameter 의 중요성

**Communicating MDP**: 모든 상태가 서로 도달 가능.

이 때 diameter $D = \max_{s,s'} d(s, s')$ 는 exploration 시간에 직접 영향.

E³ 의 covering lemma 는 diameter 를 명시적으로 사용하지만, R-MAX 는 숨겨짐.

### 3. Modern Variants

**PSRL (Posterior Sampling RL)**: Bayesian 버전
**LSVI-UCB**: Linear MDP 에서 E³ 의 정신 상속

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|------------|
| Communicating MDP | Sparse graph 구조 → diameter 폭증 |
| Phase-based structure | Online adaptive 하지 않음 |
| Known set expansion | Threshold doubling 은 휴리스틱 |
| Balanced wandering | Action space 크면 수렴 느림 |

---

## 📌 핵심 정리

$$\boxed{\text{E³: } \text{Partition } \mathcal{S} = K_k \cup U_k, \text{ repeat: Exploit}(K_k) \to \text{Explore}(U_k)}$$

| Phase | 동작 | 목표 |
|-------|------|------|
| **Exploit** | Greedy in $K_k$ | Value 추정 개선 |
| **Explore** | Balanced wandering out of $K_k$ | New states 발견 |
| **Update** | $K_k \to K_{k+1} = V_{m \cdot 2^k}$ | Known set 확장 |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

E³ 에서 "balanced wandering" 은 정확히 어떤 action 을 선택하는가?

<details>
<summary>해설</summary>

**선택 규칙**:
$$a_t^* = \arg\min_a N_a(t)$$

즉, 현재까지 **가장 적게 실행된 action** 을 선택.

이를 통해:
1. 각 action 의 실행 빈도가 균등화 (logarithmic 수렴)
2. 자동으로 모든 action 을 시도하게 됨
3. 새 state 에 도달 확률 증가

**대안**:
- Uniform: $a \sim \text{Unif}(\mathcal{A})$ — 덜 효율적
- ε-greedy: 대부분 exploit, 가끔 random — explicit 아님

E³ 의 balanced wandering 이 **명시적 exploration** 의 정의.

$\square$

</details>

### 문제 2 (심화)

E³ 가 R-MAX 보다 sample complexity 가 큰 이유는? $|S|^4 vs |S|^2$ 의 원인?

<details>
<summary>해설</summary>

**Covering time 분석**:

R-MAX:
- Optimism → 자동으로 high-value action 선택
- State 방문은 $V^*$ 를 따라 (더 효율적)
- Covering: $|S||A| \times m = O(|S|^2)$

E³:
- Balanced wandering → 모든 action 을 균등하게 시도
- Diameter 영향: state pair 가 멀면 오래 걸림
- Covering: $|S|^2 \times D \times m = O(|S|^4)$ (worst-case diameter $D = O(|S|)$)

**Root cause**: 
- R-MAX: optimism 이 자동 prioritization
- E³: explicit balancing → 모든 action 기계적 시도

하지만 E³ 는 **더 명시적이고 분석하기 쉬움** (tradeoff).

$\square$

</details>

### 문제 3 (논문 비평)

Diameter $D$ 가 exploration 시간에 미치는 영향을 분석하라. Sparse graph 구조 (예: path graph) 에서 E³ 의 문제점은?

<details>
<summary>해설</summary>

**Path graph MDP** (1D line, $|S| = n$):
- Diameter $D = n-1$
- Balanced wandering 에서 state $n$ 에 도달하려면:
  - Action 1 (move right) 선택 필요 → 기대 log(n) 번 시도 후
  - n-1 번 move → total $O(n \log n)$ steps per state

**전체**:
$$T_{\text{explore}} = O(|S|^2 D \log |S|) = O(|S|^4 \log |S|)$$

(원래 $O(|S|^4)$ bound 에 log 추가)

**문제**:
- Graph 구조가 sparse 하면 diameter 폭증
- E³ bound 는 worst-case diameter 에 의존 → 큰 MDP 에서 impractical
- R-MAX 도 유사하지만 implicit → 실제로는 나을 수 있음

**대안** (modern):
- Optimism-based (UCRL2) — diameter-free 분석
- Thompson Sampling (PSRL) — empirical 에서 더 빠름

$\square$

</details>

---

<div align="center">

[◀ 이전: R-MAX Sample Complexity 증명](./03-rmax-sample-complexity-proof.md) | [📚 README](../README.md) | [다음 ▶: Lower Bound on Sample Complexity](./05-pac-mdp-lower-bound.md)

</div>
