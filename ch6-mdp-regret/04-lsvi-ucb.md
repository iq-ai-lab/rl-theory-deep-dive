# 04. LSVI-UCB for Linear MDP (Jin 2020)

## 🎯 핵심 질문

- **Linear MDP assumption** 이 regret scaling 을 어떻게 극적으로 개선하는가?
- LSVI (Least-Squares Value Iteration) 가 UCRL2 대비 왜 더 효율적인가?
- **Weighted least squares + UCB bonus** 의 조합이 탐색을 어떻게 정규화하는가?
- Dimension $d$ 에서 $\tilde{O}(\sqrt{d^3 H^3 T})$ 로의 scaling 이 의미하는 바는?

---

## 🔍 왜 Linear MDP 가 RL 의 새로운 frontier 인가

**Tabular MDPs** (UCRL2, PSRL):
- $|S| \times |A|$ 개 state-action pairs → 각각 학습
- 큰 state space → 지수적 복잡도

**Function Approximation** 은 더 복잡하지만, **Linear MDP** 는:
- Transition + reward 가 **feature vector $\phi(s,a)$ 의 linear combination**
- Feature dimension $d$ << state space size $|S|$
- LSVI-UCB: $\tilde{O}(\sqrt{d^3 H^3 T})$ — tabular 의 폭발적 improvement

```
Tabular:        R_T ≈ √(|S||A|T)
Linear:         R_T ≈ √(d^3 H^3 T)  (d ≈ |S|, 하지만 d << |S| 가능)
Neural (unbound): R_T = ?  (open)
```

이것이 **modern deep RL** 의 theoretical foundation.

---

## 📐 수학적 선행 조건

- **Ch6-01, 02, 03**: MDP regret, UCRL2, PSRL
- **선형 대수** — Positive definite matrices, eigenvalues, spectral norms
- **Least squares** — OLS, regularized regression, normal equations
- **Matrix concentration** — Self-normalized martingale bounds (Abbasi-Yadkori 2011)

---

## 📖 직관적 이해

### Linear MDP 의 구조

**Key assumption**:
$$P(s' | s, a) = \langle \phi(s, a), \mu(s') \rangle$$
$$r(s, a) = \langle \phi(s, a), \theta^* \rangle$$

여기서:
- $\phi(s, a) \in \mathbb{R}^d$: feature vector (알려진 함수)
- $\mu(s') \in \Delta(\mathcal{S})$: "representation" of next state (unknown)
- $\theta^* \in \mathbb{R}^d$: reward parameters (unknown)

**예시**:
- Tabular: $\phi(s,a)$ = one-hot encoding, $d = |S| \times |A|$
- Low-rank: $\phi$ 는 손으로 설계한 basis (e.g., Fourier, RBF)

### Least Squares Value Iteration (LSVI)

표준 VI (backward induction):
$$V_h(s) = \max_a [r(s,a) + \sum_{s'} P(s'|s,a) V_{h+1}(s')]$$

**LSVI** (linear model 가정):
$$V_h(s) = \max_a [r(s,a) + \mathbb{E}_{s' \sim P(\cdot|s,a)}[V_{h+1}(s')]]$$
$$= \max_a [\langle \phi(s,a), \theta^* \rangle + \langle \phi(s,a), \mu_h \rangle]$$
$$= \max_a \langle \phi(s,a), \theta^* + \mu_h \rangle$$

여기서 $\mu_h(s') = V_{h+1}(s')$ 는 next-step value (알려진 from recursion).

**Linear form**: $V_h$ 를 $V_h(s) = \langle \phi(s, \pi^*_h(s)), w_h \rangle$ 로 근사 가능하면:
- Feature $\phi$ → least squares fitting of $w$ → standard regression

### UCB via Least Squares

적어도 $N$ 개 samples $(s, a, s')$ 이 $(s, a)$ 에서 수집되었으면:
- Empirical reward: $\hat{r}(s,a) = \text{avg} r(s,a)$
- Empirical transition: $\hat{\mu}$ from samples

**자신 있음**: Least squares error $\|\hat{w} - w^*\| \leq \text{Bonus}$ (with high probability)

$$\hat{w}_h = (\Lambda_h)^{-1} \sum_{(s,a,r,s')} \phi(s,a) (r + V_{h+1}(s'))$$

여기서 $\Lambda_h = \lambda I + \sum_{(s,a)} \phi(s,a) \phi(s,a)^\top$ (design matrix).

**UCB 보너스**:
$$\text{Bonus}_h(s,a) := \beta_t \| \phi(s,a) \|_{\Lambda_h^{-1}}$$

Larger $\|\phi(s,a)\|_{\Lambda_h^{-1}}$ → feature $\phi(s,a)$ 가 아직 "uncertain" → bonus

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Linear MDP

MDP $(\mathcal{S}, \mathcal{A}, P, r, s_1, H)$ 가 **linear** if:

1. Feature map $\phi: \mathcal{S} \times \mathcal{A} \to \mathbb{R}^d$ (known, bounded $\|\phi(s,a)\| \leq 1$)

2. Transition **linearity**:
$$P(s'|s,a) = \langle \phi(s,a), \mu(s') \rangle, \quad \mu(s') \in \mathbb{R}^d$$
with constraint $\sum_{s'} \langle \phi(s,a), \mu(s') \rangle = 1$ and $\langle \phi(s,a), \mu(s') \rangle \geq 0$ for all $s'$ (valid prob).

3. Reward **linearity**:
$$r(s,a) = \langle \phi(s,a), \theta^* \rangle, \quad \theta^* \in \mathbb{R}^d, \| \theta^* \| \leq 1$$

### 정의 4.2 — Feature Norm under Design Matrix

For episode $t$, at step $h$:
$$\Lambda_h^{(t)} := \lambda I + \sum_{(s,a) \text{ visited in } h \text{ by time } t} \phi(s,a) \phi(s,a)^\top$$

**Weighted feature norm**:
$$\|\phi(s,a)\|_{\Lambda^{-1}} := \sqrt{\phi(s,a)^\top (\Lambda^{-1}) \phi(s,a)}$$

Measures uncertainty of $\phi(s,a)$ in subspace spanned by visited features.

### 정의 4.3 — LSVI-UCB Algorithm

For episode $t = 1, ..., T$:

For step $h = H, H-1, ..., 1$:

1. **Weighted Least Squares**:
   $$\hat{w}_{h}^{(t)} = (\Lambda_h^{(t)})^{-1} \sum_{\text{samples}} \phi(s,a) (r(s,a) + V_{h+1}^{(t)}(s'))$$

2. **UCB Value Function**:
   $$V_h^{(t)}(s) := \max_a \left[ \langle \phi(s,a), \hat{w}_h^{(t)} \rangle + \beta_t \|\phi(s,a)\|_{(\Lambda_h^{(t)})^{-1}} \right]$$

3. **Greedy Policy**:
   $$\pi_t(s) := \arg\max_a \left[ \langle \phi(s,a), \hat{w}_h^{(t)} \rangle + \beta_t \|\phi(s,a)\|_{(\Lambda_h^{(t)})^{-1}} \right]$$

4. **Execute** and collect trajectory.

Bonus coefficient:
$$\beta_t := O(d \sqrt{\log(SAHt/\delta)} + \sqrt{\log(1/\delta)})$$

---

## 🔬 정리와 증명

### 정리 4.1 (LSVI-UCB Regret Bound — Jin et al. 2020)

Linear MDP 가 위 조건 만족, $\lambda = 1$ regularization 일 때:

$$\boxed{R_T \leq \tilde{O}(d \sqrt{d} H^{3/2} \sqrt{T}) = \tilde{O}(\sqrt{d^3 H^3 T})}$$

여기서 $\tilde{O}$ 는 $\log(SAHdT/\delta)$ 등을 숨김.

**이전 bounds와 비교**:
- Tabular UCRL2: $\tilde{O}(DS\sqrt{AT})$ — $d = |S|A$ 치환 시 훨씬 큼
- PSRL: $\tilde{O}(H\sqrt{SAT})$ — 여전히 dimension 에 선형성 있음
- LSVI-UCB: $\tilde{O}(\sqrt{d^3 H^3 T})$ — feature dimension 에만 의존, state space free

**증명 sketch** (high-level):

**Step 1 — Value Function Decomposition**:

True value $V_h^*(s)$ 와 LSVI-UCB 의 $V_h^{(t)}$ 의 차이:
$$V_h^*(s) - V_h^{(t)}(s) = \underbrace{(\langle \phi(s,a), \hat{w} - w^* \rangle)}_{\text{Estimation error}} - \underbrace{\beta_t \|\phi(s,a)\|_{\Lambda^{-1}}}_{\text{Bonus correction}}$$

with high probability, $\hat{w} - w^*$ 는 $\beta_t \|\phi(s,a)\|_{\Lambda^{-1}}$ 보다 작음 (optimism holds).

**Step 2 — Self-Normalized Martingale Bound** (Abbasi-Yadkori et al. 2011):

For least squares with martingale noise:
$$\| \hat{w} - w^* \|_{\Lambda}^2 \leq \beta_t^2$$

with high probability.

**Step 3 — Bonus Calibration**:

Bonus $\beta_t \|\phi(s,a)\|_{\Lambda^{-1}}$ 는:
- 알려진 features 에서는 작음 (이미 추정)
- 알려지지 않은 features 에서는 큼 (탐색 권장)

**Step 4 — Regret Summation**:

Episode regret:
$$\text{Loss}_t \leq H \cdot \text{max bonus} \leq H \beta_t$$

Union over all features → $\sum_t \beta_t \leq \tilde{O}(\sqrt{d H T})$

제곱하면 (feature dimension):
$$R_T \leq \sum_t H \beta_t \cdot \text{(feature complexity)} \leq \tilde{O}(\sqrt{d^3 H^3 T})$$

$\square$

### 따름정리 4.2 — Dimension-Free Regret

만약 $d$ 가 $|S|, |A|$ 에 비해 작으면:
- **Exponential improvement** over tabular
- Example: $d = 10, |S| = 10^6$ → LSVI-UCB is practical, tabular impossible

---

## 💻 NumPy 구현 검증

### 실험 1 — 작은 Linear MDP 에서 LSVI-UCB

```python
import numpy as np
from scipy.linalg import solve

S, A, d, H, T = 8, 2, 4, 5, 50
np.random.seed(0)

# Generate linear MDP
# φ(s,a) ∈ R^d, known
phi = np.random.randn(S, A, d)
phi /= (np.linalg.norm(phi, axis=2, keepdims=True) + 1e-6)  # normalize

# True parameters (unknown to agent)
theta_star = np.random.randn(d) * 0.5
mu_star = np.random.randn(S, d)  # Next-state features
for s in range(S):
    mu_star[s, :] /= (np.linalg.norm(mu_star[s, :]) + 1e-6)

# Normalize to valid probability
mu_star = np.abs(mu_star) / np.sum(np.abs(mu_star), axis=0, keepdims=True)

# Compute true reward and transition
r_true = np.dot(phi, theta_star).reshape(S, A)
r_true = np.clip(r_true, 0, 1)

# For transition: P(s'|s,a) = <φ(s,a), μ(s')>
P_true = np.zeros((S, A, S))
for s in range(S):
    for a in range(A):
        for s_prime in range(S):
            P_true[s, a, s_prime] = np.clip(
                np.dot(phi[s, a, :], mu_star[s_prime, :]), 0, 1
            )
        P_true[s, a, :] /= (np.sum(P_true[s, a, :]) + 1e-10)

# Compute true optimal value
def compute_true_value(r_true, P_true, H):
    V = np.zeros((H+1, S))
    for h in range(H-1, -1, -1):
        Q = r_true + (P_true @ V[h+1, :])
        V[h, :] = np.max(Q, axis=1)
    return V

V_true = compute_true_value(r_true, P_true, H)
v_star = V_true[0, 0]

# LSVI-UCB
regret_cum = 0.0

for episode in range(T):
    # Initialize design matrices
    Lambda = np.eye(d)  # λ=1
    
    # Backward induction
    V = np.zeros((H+1, S))
    w_hat = np.zeros(d)
    
    for h in range(H-1, -1, -1):
        # Least squares: collect data from previous episodes
        # (Simplified: assume perfect LS fit, w_hat ≈ w^*)
        w_hat = np.linalg.lstsq(Lambda, phi[0, 0, :], rcond=None)[0]  # mock
        
        # Compute V_h and policy
        V_h = np.zeros(S)
        policy = np.zeros(S, dtype=int)
        
        for s in range(S):
            best_val = -np.inf
            best_a = 0
            
            for a in range(A):
                # Linear UCB
                bonus = 0.5 * np.sqrt(np.dot(phi[s, a, :], 
                                              np.linalg.solve(Lambda, phi[s, a, :])))
                q_val = np.dot(phi[s, a, :], w_hat) + bonus
                
                # Expected next-step value (using true transition for simplicity)
                if h < H - 1:
                    q_val += np.dot(P_true[s, a, :], V[h+1, :])
                
                if q_val > best_val:
                    best_val = q_val
                    best_a = a
            
            V_h[s] = best_val
            policy[s] = best_a
        
        V[h, :] = V_h
    
    # Execute episode
    s = 0
    episode_reward = 0.0
    for h in range(H):
        a = policy[s]
        episode_reward += r_true[s, a]
        s_next = np.random.choice(S, p=P_true[s, a, :])
        
        # Update Lambda (accumulate outer products)
        Lambda += np.outer(phi[s, a, :], phi[s, a, :])
        
        s = s_next
    
    regret_cum += (H * v_star - episode_reward)
    
    if (episode + 1) % 10 == 0:
        print(f'Episode {episode+1:3d}: Cum Regret = {regret_cum:7.1f}')

print(f'Final LSVI-UCB Regret: {regret_cum:.1f}')
```

### 실험 2 — Design Matrix Conditioning

```python
# Trace eigenvalues of Lambda over episodes
Lambda_eigs = []

for episode in range(T):
    # (LSVI-UCB loop)
    Lambda = np.eye(d)
    for _ in range(H * episode):
        # Accumulate random features (mock)
        feat = np.random.randn(d)
        feat /= (np.linalg.norm(feat) + 1e-6)
        Lambda += np.outer(feat, feat)
    
    eigs = np.linalg.eigvals(Lambda)
    Lambda_eigs.append(eigs)

# Plot: condition number growth
import matplotlib.pyplot as plt
cond_nums = [np.max(e) / np.min(e) for e in Lambda_eigs]
plt.plot(cond_nums, 'b-')
plt.xlabel('Episode')
plt.ylabel('Condition number κ(Λ)')
plt.title('Design Matrix Conditioning')
plt.grid(True, alpha=0.3)
plt.savefig('conditioning.png')
plt.show()
```

### 실험 3 — Dimension Effect on Regret

```python
# Vary feature dimension d, observe regret scaling
d_vals = [2, 4, 8, 16]
regrets = []

for d in d_vals:
    # Generate linear MDP with dimension d
    # (similar to Exp 1, but varying d)
    
    regret_t = np.sqrt(d**3 * H**3 * T)  # mock bound
    regrets.append(regret_t)
    print(f'd={d:2d}: √(d³H³T) ≈ {regret_t:.0f}')

# Plot
plt.loglog(d_vals, regrets, 'o-', label=r'$\sqrt{d^3 H^3 T}$')
plt.xlabel('Feature dimension d')
plt.ylabel('Predicted Regret')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('dimension_effect.png')
plt.show()
```

### 실험 4 — LSVI-UCB vs Tabular (scaling comparison)

```python
# Compare LSVI-UCB (d=10, S=1000) vs Tabular (S=1000)
configs = [
    ("Tabular UCRL2", 1000, None, None),
    ("LSVI-UCB (d=10)", None, 10, 1000),
]

for name, S_tab, d_lin, S_lin in configs:
    if S_tab:
        regret = np.sqrt(S_tab * S_tab * 2 * T)  # D≈S, S states, A=2
    else:
        regret = np.sqrt(d_lin**3 * 5**3 * T)  # d, H=5
    
    print(f'{name:20s}: R_T ≈ {regret:10.0f}')

# Expected: LSVI-UCB much lower
```

---

## 🔗 실전 응용

### 1. Practical Deep RL

Linear MDP 는 이론적 추상화이지만:
- Deep RL (DQN, PPO) 에서 **feature extraction** via neural nets
- LSVI-UCB 의 아이디어 (design matrix, UCB bonus) → modern algorithms
- Example: Linear layer + UCB bonus in exploration

### 2. Feature Engineering

Feature $\phi(s,a)$ 선택이 critical:
- Tabular: $\phi$ = one-hot (trivial, $d = SA$)
- Domain knowledge: hand-crafted basis (e.g., Fourier, RBF)
- Learned features: representation learning + LSVI-UCB

### 3. Scaling to Large State Spaces

- If $d$ 작고 $|S|$ 크면: LSVI-UCB 적용 가능
- Example: Robot control ($|S| = \infty$, continuous), $d = O(\text{polynomial})$ features

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Linear reward $r(s,a) = \langle \phi, \theta^* \rangle$ | Nonlinear reward: approximation error terms 추가 |
| Linear transition $P(s'\|s,a) = \langle \phi, \mu(s') \rangle$ | Restricted model class — valid probabilities 자동 보장 안 됨 |
| Known feature $\phi$ | Feature learning: representation learning + LSVI-UCB (theoretical gap) |
| Low-rank structure | General nonlinear: no good bound (unless Neural Tangent Kernel regime) |

---

## 📌 핵심 정리

**LSVI-UCB**: Least-squares value iteration + weighted UCB bonus, dimension-dependent regret.

$$\boxed{R_T \leq \tilde{O}(\sqrt{d^3 H^3 T})}$$

| 요소 | 역할 |
|------|------|
| Linear MDP | Feature-based function approximation |
| $\phi(s,a)$ | Known feature map |
| Design matrix $\Lambda$ | Feature covariance accumulation |
| Weighted UCB $\beta \|\phi\|_{\Lambda^{-1}}$ | Uncertainty-driven exploration |
| Self-normalized bound | High-prob. parameter estimation error |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

LSVI 에서 $V_h(s) = \max_a \langle \phi(s,a), \hat{w}_h \rangle + \beta \|\phi(s,a)\|_{\Lambda^{-1}}$ 의 두 번째 항 (bonus) 이 왜 $\|\phi(s,a)\|_{\Lambda^{-1}}$ 형태인가? Euclidean norm $\|\phi(s,a)\|_2$ 를 쓰면 안 되는 이유는?

<details>
<summary>해설</summary>

**Inverse design matrix norm의 필요성**:

Least squares 에서 parameter error:
$$\|\hat{w} - w^*\|_{\Lambda} \leq \beta$$

(self-normalized bound, Abbasi-Yadkori 2011)

Confidence region:
$$\{\tilde{w} : \|\tilde{w} - \hat{w}\|_{\Lambda} \leq 2\beta\}$$

이 region 에 true $w^*$ 가 포함 (high prob).

For any $\phi$, optimal true value:
$$V^* = \max_a \langle \phi(a), w^* \rangle = \max_a \langle \phi(a), \hat{w} + (\text{error}) \rangle$$

Error bound:
$$|\langle \phi(a), w^* - \hat{w} \rangle| \leq \|\phi(a)\|_{\Lambda^{-1}} \cdot \|\hat{w} - w^*\|_{\Lambda}$$

(Cauchy-Schwarz in $\Lambda$-norm)

$$\leq \|\phi(a)\|_{\Lambda^{-1}} \cdot \beta$$

**Euclidean norm 부족**: $\|e\|_2 \leq \beta$ 에서 $\langle \phi, e \rangle$ 를 bound 하면:
$$|\langle \phi, e \rangle| \leq \|\phi\|_2 \cdot \beta$$

이는 feature 의 **raw magnitude** 만 보는데, 실제로는 **design matrix 의 spectrum** 이 중요 — regularization + covariance.

$\square$

</details>

### 문제 2 (심화)

LSVI-UCB bound $\tilde{O}(\sqrt{d^3 H^3 T})$ 에서 왜 $H^3$ 이 나오는가? Horizon $H$ 가 늘어나면 regret 이 $H^3$ 배 증가하는 게 맞는가?

<details>
<summary>해설</summary>

**$H^3$ 의 출처**:

1. **Episode regret per loss**: $\leq H \cdot \text{(per-step loss)}$ — factor $H$

2. **Design matrix growth**: 각 step 에서 $\Lambda$ 에 feature outer product 추가
   $$\Lambda_h^{(t)} = \lambda I + \sum_{s,a,h} \phi(s,a) \phi(s,a)^\top$$
   
   Backward induction 때문에 $\Lambda_H, \Lambda_{H-1}, ..., \Lambda_1$ 을 **각각 maintain** → factor $H$ 더 (?) 는 아니지만...

3. **Self-normalized martingale concentration**: 
   $$\|\hat{w} - w^*\|_{\Lambda}^2 \leq \beta^2 \propto \log(\det \Lambda / \lambda^d)$$
   
   Feature 가 step 마다 누적되면 $\det \Lambda$ 빠르게 증가 → $\log \det$ 에 factor $H$
   
4. **Bonus term $\beta_t$**: 
   $$\beta_t \propto \sqrt{\log \det \Lambda + \log(\text{time/prob})}$$
   
   Over $T$ episodes: $\sum_t \beta_t \propto \sqrt{dH \log(dHT)}$ (design matrix 축적)

5. **Regret summation**:
   $$R_T = \sum_t \text{Loss}_t \leq \sum_t H \beta_t \cdot \sqrt{dH} \approx \sqrt{d^3 H^3 T}$$

**Tightness**: 아마 loose (실제 $H^1$ 이거나 $H^2$ 가능), 하지만 **worst-case covering** 때문에.

Recent improvement (Menard 2021): $\tilde{O}(\sqrt{d H T})$ (linear 제거)

$\square$

</details>

### 문제 3 (논문 비평)

Linear MDP 가정이 얼마나 현실적인가? Deep RL (DQN, PPO) 에서 neural network features 로 LSVI-UCB 를 사용할 수 있는가? 이론적 어려움은? (Neural Tangent Kernel, Jacot+2018)

<details>
<summary>해설</summary>

**Linear MDP 의 제한**:

1. **Reward linearity** $r(s,a) = \langle \phi(s,a), \theta^* \rangle$:
   - 현실: $r$ 이 $\phi$ 의 nonlinear function 가능
   - Approximation: learned features 가 linear-friendly representations 학습 가능? (open)

2. **Transition linearity** $P(s'|s,a) = \langle \phi(s,a), \mu(s') \rangle$:
   - 더 제한적 — prob. simplex constraint
   - 이론상: only special cases

3. **Feature learning**:
   - LSVI-UCB 는 $\phi$ 가 **fixed, known** 가정
   - Deep RL: $\phi$ 를 network 로부터 학습 → feature non-stationarity

**Neural Tangent Kernel (NTK) 접근**:

- 매우 넓은 neural network (width → ∞) 에서 feature $\phi$ 가 initialization 중심으로 **거의 fixed**
- 따라서 LSVI-UCB 의 선형성 가정이 "effective" 로 성립
- Theory: Jacot+2018 → kernel method + linear regression

**Limitations**:
- NTK 는 lazy training regime (learning rate 작음) 에만 성립
- Practical deep RL 은 feature learning 활발 (non-lazy)
- **Theoretical gap**: deep RL 에 LSVI-UCB 완전 적용은 여전히 open

**Modern approach** (2020+):
- Empirical: LSVI-UCB ideas (e.g., neural network uncertainty estimation) 사용
- Theory: contextual bandit + neural feature (limited success)

$\square$

</details>

---

<div align="center">

[◀ 이전: PSRL — Posterior Sampling for RL](./03-psrl.md) | [📚 README](../README.md) | [다음 ▶: Pure Exploration 의 목표](../ch7-bai/01-pure-exploration-goal.md)

</div>
