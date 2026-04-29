# 03. OFUL / LinUCB (Abbasi-Yadkori 2011, Li 2010)

## 🎯 핵심 질문

- Linear bandit 에서 parameter $\theta^*$ 의 confidence ellipsoid 를 어떻게 구성하는가?
- Self-normalized martingale inequality (Abbasi 2011) 를 사용하면 왜 $\tilde O(d\sqrt T)$ regret 이 가능한가?
- LinUCB (Li 2010) 의 UCB $\hat\theta_t^\top\phi + \beta_t\|\phi\|_{V_t^{-1}}$ 는 어디서 유래하는가?
- Optimism in face of uncertainty 가 linear model 에서 어떻게 적용되는가?

---

## 🔍 왜 이 Confidence Ellipsoid 가 RL Theory 의 전환점인가

**Linear UCB (LinUCB)** 는 2010 년 Li 등이 Yahoo! 에서 제안했고, 동시에 **OFUL** (Optimism in Face of Uncertainty for Linear bandits, Abbasi-Yadkori et al. 2011) 이 이론적으로 정당화했습니다. 둘 다 동일한 아이디어입니다:

**Optimistic Estimation**: 모든 가능한 $\theta$ 를 confidence ellipsoid 로 포함하는 집합을 구성 → 매 step 에서 가장 낙관적인 $\theta$ 선택 → UCB.

이는 **non-linear MDP + function approximation** 시대의 RL 이론으로 진입하는 분기점입니다 (Ch5 LSVI-UCB). Feature space 가 제한되면 linear parameter 만으로 충분하다는 이해.

---

## 📐 수학적 선행 조건

- **Linear Bandit 모델**: feature map, parameter, least squares
- **자기정규화 부등식** (self-normalized concentration): Abbasi 2011 martingale inequality
- **Matrix determinant**: $\log\det(V_T)$, matrix perturbation lemma
- **Elliptical potential lemma**: ellipsoid 의 크기 bound

---

## 📖 직관적 이해

### Confidence Ellipsoid 의 직관

**Least squares** 에서 $\hat\theta_t$ 는 data-driven estimate. Noise 때문에 $\hat\theta_t \neq \theta^*$ 이지만, concentration inequality 로부터:

$$\|\hat\theta_t - \theta^*\|_{V_t} \leq \beta_t$$

with high probability. 여기서 $V_t = \lambda I + \sum_{s=1}^t \phi_s \phi_s^\top$ 는 **Gram matrix** 이고, $\|\cdot\|_{V_t}$ 는 **weighted norm**:

$$\|u\|_V := \sqrt{u^\top V u}$$

이는 **ellipsoid** $\{\theta: \|\theta - \hat\theta_t\|_{V_t} \leq \beta_t\}$ 를 그립니다.

### UCB 의 유도

**Optimism**: 매 step 에서 위 ellipsoid 내에서 **regret 을 최대화하는** $\theta$ 를 선택:

$$\theta_t^{\text{opt}} \in \arg\max_{\|\theta - \hat\theta_t\|_{V_t} \leq \beta_t} \max_a \langle\phi_a, \theta\rangle$$

Solution: $\theta_t^{\text{opt}} = \hat\theta_t + \beta_t \frac{V_t^{-1} \phi_a}{\|V_t^{-1} \phi_a\|}$ for chosen arm $a$.

따라서:
$$\text{UCB}_a = \langle\hat\theta_t, \phi_a\rangle + \beta_t \|V_t^{-1} \phi_a\|$$

---

## ✏️ 엄밀한 정의

### 정의 1.1 — OFUL (Optimism in Face of Uncertainty for Linear bandits)

**입력**:
- Feature map $\phi: \mathcal{A} \to \mathbb{R}^d$, $\|\phi_a\| \leq L$
- Regularization $\lambda > 0$
- Confidence radius $\beta_t$ (정의 1.3)

**알고리즘**:
```
t = 1, ..., T:
  1. V_t = λI + Σ_{s<t} φ_{a_s} φ_{a_s}^T   (Gram matrix)
  2. θ̂_t = V_t^{-1} Σ_{s<t} φ_{a_s} r_s   (least squares)
  3. a_t ∈ argmax_a { <θ̂_t, φ_a> + β_t · ||V_t^{-1} φ_a|| }   (UCB)
  4. Observe r_t = <φ_{a_t}, θ*> + η_t
```

### 정의 1.2 — Confidence Ellipsoid

$$\mathcal{E}_t := \{\theta \in \mathbb{R}^d: \|\theta - \hat\theta_t\|_{V_t} \leq \beta_t\}$$

with high probability $\theta^* \in \mathcal{E}_t$ (모든 $t$ 에 대해).

### 정의 1.3 — Confidence Radius (Self-normalized version)

$$\beta_t := \sqrt{\lambda} S + 2\sigma\sqrt{d \log(1 + t L^2/\lambda) + \log(2/\delta)}$$

where:
- $\theta^*$ 는 $\|\theta^*\| \leq S$
- Noise $\eta_t$ 는 $\sigma$-sub-Gaussian
- $\delta$ confidence parameter

**Source**: Abbasi-Yadkori et al. (2011) 의 self-normalized martingale concentration.

---

## 🔬 정리와 증명

### 정리 1.1 (Self-Normalized Martingale Concentration — Abbasi 2011)

$\eta_t$ i.i.d. $\sigma$-sub-Gaussian, $\|\phi_t\| \leq L$. Define:

$$M_t := \sum_{s=1}^t \phi_s \eta_s, \quad V_t := \lambda I + \sum_{s=1}^t \phi_s \phi_s^\top$$

Then w.p. $\geq 1-\delta$:

$$\|M_t\|_{V_t^{-1}} \leq 2\sigma\sqrt{d \log(1 + tL^2/\lambda) + \log(2/\delta)}$$

**증명 sketch**: 
- Martingale norm bound: $\mathbb{E}[\|M_t\|_2^2] = \text{trace}(V_t - \lambda I) \leq tL^2 + \lambda$
- Elliptical potential lemma 적용 ($d$ 차원이므로 worst-case $d$ 의존)

자세한 증명은 원논문 또는 Lattimore & Szepesvári (2020) Ch.20.

**결과**: ellipsoid 내에 $\theta^*$ 포함:

$$\|\hat\theta_t - \theta^*\|_{V_t} = \|V_t^{-1}(\sum_s \phi_s \eta_s - \lambda\theta^*)\|_{V_t} \leq \|V_t^{-1}\|_{V_t} \cdot (\|M_t\|_{V_t^{-1}} + \lambda S) \leq \beta_t$$

$\square$

### 정리 1.2 (OFUL Regret Bound)

**Theorem (Abbasi-Yadkori 2011)**:

OFUL algorithm with $\beta_t$ as Defn 1.3 achieves:

$$\boxed{\mathbb{E}[R_T] \leq O(\beta_T d \sqrt{T \log T})}$$

or simplified:

$$\mathbb{E}[R_T] \leq \tilde O(d \sqrt T)$$

**증명 아이디어**:

**Step 1 — Optimism**: 각 step 에서,

$$\text{UCB}_t(a) \geq \max_a \langle\theta^*, \phi_a\rangle \text{ (w.h.p.)}$$

(confidence ellipsoid 때문)

**Step 2 — Regret decomposition**:

$$R_T = \sum_t (\text{Opt}(x_t) - \text{Reward}_t) = \sum_t (\text{UCB}_t(a_t^*) - \text{Reward}_t) + \sum_t (\text{UCB}_t(a_t) - \text{UCB}_t(a_t^*))$$

첫 항은 optimism 으로 bound, 두 번째는 chosen arm 이 regret 을 최소화했으므로 작음.

**Step 3 — Elliptical Potential Lemma** (다음 장에서 자세히):

$$\sum_{t=1}^T \min(1, \|\phi_t\|_{V_{t-1}^{-1}}^2) \leq 2\log\frac{\det(V_T)}{\det(\lambda I)} \leq 2d\log(1 + TL^2/(d\lambda))$$

이를 통해 각 arm 의 활용 횟수를 bound 하고, cumulative regret 계산. $\square$

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Confidence Ellipsoid 시각화 (2D)

```python
import numpy as np
import matplotlib.pyplot as plt

# 2D linear bandit
d = 2
K = 3
T = 100
sigma = 0.1
lambda_reg = 0.1

np.random.seed(42)

# Arms (3개)
phi = np.array([
    [1.0, 0.0],
    [-0.5, np.sqrt(3)/2],
    [-0.5, -np.sqrt(3)/2]
])

# True parameter
theta_true = np.array([1.0, 0.5])

# OFUL simulation
V_t = lambda_reg * np.eye(d)
sum_phi_r = np.zeros(d)

history_theta_hat = []
history_V_t = []

for t in range(1, T+1):
    # UCB arm selection
    theta_hat = np.linalg.solve(V_t, sum_phi_r) if t > 1 else np.zeros(d)
    
    # Confidence radius (simplified)
    beta_t = 2 * sigma * np.sqrt(d * np.log(1 + t)) + np.sqrt(lambda_reg)
    
    # UCB for each arm
    V_t_inv = np.linalg.inv(V_t + 1e-8 * np.eye(d))
    ucb = np.array([
        np.dot(theta_hat, phi[a]) + beta_t * np.sqrt(np.dot(phi[a], V_t_inv @ phi[a]))
        for a in range(K)
    ])
    
    a_t = np.argmax(ucb)
    
    # Reward
    r_t = np.dot(phi[a_t], theta_true) + np.random.randn() * sigma
    
    # Update
    V_t += np.outer(phi[a_t], phi[a_t])
    sum_phi_r += phi[a_t] * r_t
    
    history_theta_hat.append(theta_hat.copy())
    history_V_t.append(V_t.copy())

# Plot confidence ellipsoid at several time steps
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
time_steps = [10, 50, 100]

for idx, t_plot in enumerate(time_steps):
    ax = axes[idx]
    
    theta_hat = history_theta_hat[t_plot-1]
    V = history_V_t[t_plot-1]
    beta = 2 * sigma * np.sqrt(d * np.log(1 + t_plot)) + np.sqrt(lambda_reg)
    
    # Ellipsoid: ||θ - θ̂||_V ≤ β
    # Parameterize: θ = θ̂ + (V^{-1/2}) u, ||u|| ≤ β
    V_inv_half = np.linalg.cholesky(np.linalg.inv(V + 1e-8 * np.eye(d)))
    
    angles = np.linspace(0, 2*np.pi, 100)
    ellipse = theta_hat[:, None] + beta * V_inv_half @ np.array([
        np.cos(angles),
        np.sin(angles)
    ])
    
    ax.plot(ellipse[0], ellipse[1], 'b-', linewidth=2, label='Confidence ellipsoid')
    ax.plot(theta_hat[0], theta_hat[1], 'r*', markersize=15, label='θ̂_t')
    ax.plot(theta_true[0], theta_true[1], 'g*', markersize=15, label='θ*')
    
    # Arms
    for a in range(K):
        ax.arrow(0, 0, phi[a, 0]*2, phi[a, 1]*2, head_width=0.1, color='gray', alpha=0.5)
    
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title(f't={t_plot}')
    ax.legend()

plt.tight_layout()
plt.savefig('/tmp/oful_ellipsoid.png', dpi=100, bbox_inches='tight')
plt.close()
print('Ellipsoid visualization saved')
```

### 실험 2 — OFUL 알고리즘 regret 추적

```python
def oful_algorithm(T, d, K, phi, theta_true, sigma, lambda_reg, delta=0.1):
    """OFUL algorithm simulation."""
    V_t = lambda_reg * np.eye(d)
    sum_phi_r = np.zeros(d)
    
    rewards = []
    regret_hist = []
    
    for t in range(1, T+1):
        # Estimate
        if np.linalg.matrix_rank(V_t) == d:
            theta_hat = np.linalg.solve(V_t, sum_phi_r)
        else:
            theta_hat = np.zeros(d)
        
        # Confidence radius
        beta_t = 2*sigma*np.sqrt(d*np.log(1 + t) + np.log(2/delta)) + np.sqrt(lambda_reg)
        
        # UCB selection
        V_t_inv = np.linalg.inv(V_t + 1e-8 * np.eye(d))
        ucb_values = np.array([
            np.dot(theta_hat, phi[a]) + beta_t * np.sqrt(phi[a] @ V_t_inv @ phi[a])
            for a in range(K)
        ])
        
        a_t = np.argmax(ucb_values)
        
        # Reward and update
        r_t = np.dot(phi[a_t], theta_true) + np.random.randn() * sigma
        rewards.append(r_t)
        
        V_t += np.outer(phi[a_t], phi[a_t])
        sum_phi_r += phi[a_t] * r_t
        
        # Regret
        optimal_reward = np.max([np.dot(phi[a], theta_true) for a in range(K)])
        regret_step = optimal_reward - r_t
        regret_hist.append(regret_step)
    
    return np.cumsum(regret_hist)

# Run OFUL vs uniform
T = 200
regret_oful = oful_algorithm(T, d, K, phi, theta_true, sigma, lambda_reg)
regret_uniform = np.cumsum([
    np.max([np.dot(phi[a], theta_true) for a in range(K)]) - 
    np.dot(phi[np.random.randint(0, K)], theta_true)
    for _ in range(T)
])

plt.figure(figsize=(10, 5))
plt.plot(regret_oful, label='OFUL', linewidth=2)
plt.plot(regret_uniform, label='Uniform', linewidth=2)
plt.plot(np.sqrt(np.arange(1, T+1)), 'k--', alpha=0.5, label='O(√T)')
plt.xlabel('Time step t')
plt.ylabel('Cumulative regret')
plt.legend()
plt.grid(True, alpha=0.3)
plt.title('OFUL vs Uniform exploration')
plt.savefig('/tmp/oful_regret.png', dpi=100, bbox_inches='tight')
plt.close()
print('OFUL regret plot saved')
```

### 실험 3 — Gram matrix 성장 및 determinant

```python
# log(det(V_T)) 추적
log_det_hist = []
V_demo = lambda_reg * np.eye(d)

for t in range(T):
    a = np.random.randint(0, K)
    V_demo += np.outer(phi[a], phi[a])
    log_det = np.log(np.linalg.det(V_demo) + 1e-10)
    log_det_hist.append(log_det)

plt.figure(figsize=(10, 5))
plt.plot(log_det_hist, label='log(det(V_T))')
plt.plot(d * np.log(1 + np.arange(T) / d), 'r--', label='d·log(1+T/d)')
plt.xlabel('Time step t')
plt.ylabel('log(det(V_t))')
plt.legend()
plt.grid(True, alpha=0.3)
plt.title('Gram matrix determinant growth')
plt.savefig('/tmp/det_vt.png', dpi=100, bbox_inches='tight')
plt.close()
```

### 실험 4 — Confidence radius 수렴

```python
# β_t 가 시간에 따라 어떻게 변하는가
beta_hist = []
for t in range(1, T+1):
    beta_t = 2*sigma*np.sqrt(d*np.log(1+t) + np.log(2/0.1)) + np.sqrt(lambda_reg)
    beta_hist.append(beta_t)

plt.figure(figsize=(10, 5))
plt.plot(beta_hist, label='β_t', linewidth=2)
plt.plot(2*sigma*np.sqrt(d*(np.log(1+np.arange(1, T+1)))), 'r--', label='O(√(d·log(t)))')
plt.xlabel('Time step t')
plt.ylabel('Confidence radius β_t')
plt.legend()
plt.grid(True, alpha=0.3)
plt.title('Confidence radius over time')
plt.savefig('/tmp/beta_t.png', dpi=100, bbox_inches='tight')
plt.close()
```

---

## 🔗 실전 응용

### 1. **Yahoo! News Recommendation** (Li et al. 2010 원논문)

- Context: user features (age, location, reading history)
- Arms: news articles
- Feature: φ(context, article) = context ⊗ article embedding
- LinUCB implementation: 직접 위 알고리즘 실행

### 2. **Contextual Pricing**

- Confidence ellipsoid: 가격-반응성 parameter 의 uncertainty
- UCB: 가격 책정 전략의 optim ism

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Linear model | Non-linear: kernel bandit, NN (Ch5) |
| Feature $φ$ known | Feature learning: end-to-end optimization |
| Sub-Gaussian noise | Heavy-tailed, adversarial |
| Bounded $\|\phi\| \leq L$ | Infinite features (RKHS) |

---

## 📌 핵심 정리

$$\boxed{\text{UCB}_a(t) = \langle\hat\theta_t, \phi_a\rangle + \beta_t \|V_t^{-1}\phi_a\|}$$

where:
- $V_t = \lambda I + \sum_{s<t} \phi_{a_s}\phi_{a_s}^\top$ (Gram)
- $\hat\theta_t = V_t^{-1}\sum_{s<t}\phi_{a_s}r_s$ (least squares)
- $\beta_t$ = confidence radius from self-normalized concentration

**Regret**: $\tilde O(d\sqrt T)$ (dimension 만의존, arm count 무관!)

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

$\|\phi_a\|_{V_t^{-1}} = \sqrt{\phi_a^\top V_t^{-1} \phi_a}$ 는 무엇을 측정하는가?

<details>
<summary>해설</summary>

**Uncertainty in parameter prediction**: 
- $V_t^{-1}$ 는 parameter estimate 의 covariance (정확히는 fisher information inverse)
- $\|\phi_a\|_{V_t^{-1}}$ 는 arm $a$ 의 feature 가 current uncertainty 상에서 얼마나 "새로운" 정보를 주는가

$V_t^{-1}$ 가 작으면 (정보 많음) 항 전체가 작음 → exploration bonus 작음 (이미 알려짐). $\square$

</details>

### 문제 2 (심화)

Regularization $\lambda I$ 가 필요한 이유는? $\lambda=0$ 이면 문제가 무엇인가?

<details>
<summary>해설</summary>

**Numerical stability**: $V_t$ 가 singular 할 수 있음.

**이론적**: self-normalized concentration bound 에 $\sqrt{\lambda}S$ term 필요 (Abbasi Theorem 1.1).

$\lambda = 0$ 시 $V_T$ 가 rank < d → inversion 불가능. 또한 bound 에서 $\inf_{t} \lambda_{\min}(V_t)$ 항이 필요. $\square$

</details>

### 문제 3 (논문 비평)

Abbasi-Yadkori (2011) 의 self-normalized concentration 은 왜 elliptical potential lemma 를 필요로 하는가? 간단한 union bound 로 충분하지 않은가?

<details>
<summary>해설</summary>

**Union bound weakness**: $T$ step 이면 $T$ 개 event 에 union → $\log(T)$ factor 필수. 각 ellipsoid 의 반지름이 $\sqrt{\log(T \cdot T)} = \Omega(\sqrt{\log T^2})$ 가 됨.

**Elliptical potential lemma**: $\sum_t \min(1, \|φ_t\|_{V_{t-1}^{-1}}^2)$ 를 bound. 이는 "overlapping" 을 고려 → $\log(\det V_T / \det V_0)$ 로 tighter bound.

Result: confidence radius $\beta_t \sim O(\sqrt{d\log t})$ (vs $\Omega(\sqrt{d\log^2 T})$ union bound). $\square$

</details>

---

<div align="center">

[◀ 이전: Linear Bandit 모델](./02-linear-bandit-model.md) | [📚 README](../README.md) | [다음 ▶: Regret Bound — O(d√(T log T))](./04-linear-bandit-regret.md)

</div>
