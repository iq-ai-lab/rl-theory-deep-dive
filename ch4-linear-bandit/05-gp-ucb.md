# 05. Gaussian Process Bandit (Srinivas 2010)

## 🎯 핵심 질문

- Gaussian Process (GP) 를 bandit problem 에 사용하면 무엇이 달라지는가?
- GP-UCB: $\mu_t(x) + \beta_t\sigma_t(x)$ 가 왜 자연스러운 선택인가?
- Information gain $\gamma_T$ 는 무엇이고, 왜 regret bound 에 등장하는가?
- RBF kernel 에서 $\gamma_T = O((\log T)^{d+1})$ 이면, regret 은 어떻게 되는가?

---

## 🔍 왜 Gaussian Process Bandit 이 Continuous 최적화의 핵심인가

**Linear bandit** 은 $\phi(x, a)$ 가 given (known feature map) 이어야 합니다. 만약 feature space 자체를 학습해야 한다면?

**Gaussian Process Bandit** (Srinivas et al. 2010) 는:
- Function $f: \mathcal{X} \to \mathbb{R}$ 를 직접 학습 (feature engineering 불필요)
- **Posterior distribution** 으로 uncertainty 표현
- UCB: mean + confidence (credible interval)
- Regret: information-theoretic (information gain)

이는 **modern Bayesian optimization** 의 이론적 기반이며, hyperparameter tuning, A/B testing, drug discovery 에 적용됩니다.

---

## 📐 수학적 선행 조건

- **Gaussian Process 기초**: kernel, posterior mean/variance, credible interval
- **Information theory**: entropy, information gain, mutual information
- **Concentration inequality**: sub-Gaussian, Gaussian tail bound
- **Kernel methods**: RBF, Matérn, spectral density

---

## 📖 직관적 이해

### Gaussian Process Posterior 의 역할

**관측 data**: $(x_1, y_1), \ldots, (x_t, y_t)$, $y_i = f(x_i) + \epsilon_i$

**GP posterior** (Bayesian):
$$f(x) \mid \text{data} \sim \mathcal{N}(\mu_t(x), \sigma_t^2(x))$$

- $\mu_t(x)$: posterior mean (best estimate)
- $\sigma_t(x)$: posterior std (uncertainty)

### GP-UCB 의 직관

**매 step 에서**:

$$a_t \in \arg\max_x [\mu_t(x) + \beta_t \sigma_t(x)]$$

- **Exploitation**: $\mu_t$ 가 큼 (이미 알려진 좋은 점)
- **Exploration**: $\sigma_t$ 가 큼 (불확실한 점)
- **Trade-off**: $\beta_t$ 로 제어

이는 linear bandit 의 $\hat\theta + \beta\|\phi\|_{V^{-1}}$ 과 형태가 동일합니다.

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Gaussian Process Bandit

**Setup**:
- Search space $\mathcal{X} \subseteq \mathbb{R}^d$
- Kernel $k: \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ (RBF, Matérn, etc.)
- Prior: $f \sim \mathcal{GP}(0, k)$ (zero mean)
- Noise: $\epsilon_t \sim \mathcal{N}(0, \sigma_n^2)$ (observation noise)

**Observation**:

At step $t$:
1. Choose $x_t \in \mathcal{X}$
2. Observe $y_t = f(x_t) + \epsilon_t$
3. Update posterior $f \mid y_{1:t}$

### 정의 1.2 — GP-UCB Algorithm

$$a_t = \arg\max_{x \in \mathcal{X}} [\mu_t(x) + \beta_t \sigma_t(x)]$$

where:
- $\mu_t(x) = k(x, x_t)^\top (K_t + \sigma_n^2 I)^{-1} y_t$
- $\sigma_t^2(x) = k(x, x) - k(x, x_t)^\top (K_t + \sigma_n^2 I)^{-1} k(x, x_t)$
- $K_t$ = kernel matrix on observed points

### 정의 1.3 — Information Gain

Maximum mutual information between function values on **any** finite point set $S$:

$$\gamma_T = \max_{|S|=T} \mathbb{I}(y_S; f_S)$$

or equivalently:

$$\gamma_T = \frac{1}{2}\max_{|S|=T} \log\det(I + \sigma_n^{-2} K_S)$$

(information-theoretic quantity, depends on kernel).

### 정의 1.4 — Regret

$$R_T = \sum_{t=1}^T [f^* - f(x_t)]$$

where $f^* = \max_x f(x)$ (unknown).

---

## 🔬 정리와 증명

### 정리 1.1 (GP-UCB Regret Bound — Srinivas et al. 2010)

**Theorem**:

Assume $\|f\|_\infty \leq M$ (function is bounded). Choose $\beta_t = 2\log(T\pi^2/(3\delta))$.

Then:

$$\mathbb{E}[R_T] \leq \tilde O(\sqrt{T \gamma_T})$$

More precisely:

$$\mathbb{E}[R_T] \leq (M + 1)\sqrt{2\gamma_T T\log T}$$

**Proof sketch**:

**Step 1 — Confidence bound** (using self-normalized concentration on GP):

With probability $\geq 1-\delta$, for all $t, x$:

$$|f(x) - \mu_t(x)| \leq \beta_t \sigma_t(x)$$

**Step 2 — Optimism**:

$$f^* \leq f(x_t) + f^* - f(x_t) \leq \mu_t(x_t) + \beta_t\sigma_t(x_t) + (f^* - \mu_t(x_t^*))$$

where $x_t^* = \arg\max_x f(x)$.

이제 $f(x_t^*) \leq \mu_t(x_t^*) + \beta_t\sigma_t(x_t^*)$ 이므로 (optimism):

$$f^* - f(x_t) \leq 2\beta_t\sigma_t(x_t)$$

**Step 3 — Entropy-based bound**:

Information gain 의 정의로부터:

$$\sum_{t=1}^T \sigma_t^2(x_t) \leq C\gamma_T$$

(더 정확히는, $\sum_t 1 = T$ 이고, 각 $\sigma_t$ 는 diminish. "information budget" 은 $\gamma_T$).

**Step 4 — Cauchy-Schwarz**:

$$\sum_{t=1}^T \sigma_t(x_t) \leq \sqrt{T \sum_{t=1}^T \sigma_t^2(x_t)} \leq \sqrt{T \gamma_T}$$

**결론**:

$$R_T \leq 2\beta_T\sum_t\sigma_t(x_t) \leq 2\beta_T\sqrt{T\gamma_T} = \tilde O(\sqrt{T\gamma_T}) \quad \square$$

### 정리 1.2 (Kernel-dependent Information Gain)

**Examples**:

| Kernel | $\gamma_T$ | Regret |
|--------|-----------|--------|
| Linear (infinite dim) | $O(d\log T)$ | $\tilde O(d\sqrt T)$ |
| RBF ($d$ dim) | $O((\log T)^{d+1})$ | $\tilde O((\log T)^{(d+1)/2}\sqrt{T})$ |
| Matérn ($d$ dim, $\nu$) | $O(T^{d/(2\nu+d)}(\log T)^{2+d/(2\nu)})$ | worse |

**핵심**: 차원에 exponential! (curse of dimensionality). RBF in $d=10$ → $(\log T)^{11}/2$ 배 느림.

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — GP posterior 시각화 및 UCB

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# 1D function bandit
np.random.seed(42)

# RBF kernel
def rbf_kernel(x1, x2, length_scale=0.5):
    """RBF kernel: exp(-||x1-x2||^2 / (2*l^2))"""
    return np.exp(-0.5 * np.sum((x1 - x2)**2) / (length_scale**2))

# True function (unknown)
def true_f(x):
    return np.sin(x) + 0.1*np.cos(3*x)

# GP posterior
def gp_posterior(x_train, y_train, x_test, sigma_n=0.1, length_scale=0.5):
    """GP posterior mean and variance."""
    # Kernel matrices
    K = np.array([[rbf_kernel(xi, xj, length_scale) for xj in x_train] 
                  for xi in x_train])
    K_test = np.array([[rbf_kernel(xi, xj, length_scale) for xi in x_train] 
                       for xj in x_test])
    K_test_test = np.array([[rbf_kernel(xi, xj, length_scale) for xj in x_test] 
                            for xi in x_test])
    
    # Posterior
    alpha = np.linalg.solve(K + sigma_n**2 * np.eye(len(x_train)), y_train)
    
    mu = K_test @ alpha
    cov = K_test_test - K_test @ np.linalg.solve(K + sigma_n**2 * np.eye(len(x_train)), K_test.T)
    sigma = np.sqrt(np.diag(cov) + 1e-8)
    
    return mu, sigma

# Simulate GP-UCB for T steps
T = 20
x_train = np.array([])
y_train = np.array([])

x_test = np.linspace(-3, 3, 100)
history_x = []
history_ucb_max = []

for t in range(T):
    # Posterior
    if len(x_train) > 0:
        mu, sigma = gp_posterior(x_train, y_train, x_test)
    else:
        mu = np.zeros_like(x_test)
        sigma = np.ones_like(x_test)
    
    # UCB
    beta_t = 2 * np.sqrt(np.log(t+1) + 1) + 0.1
    ucb = mu + beta_t * sigma
    
    # Choose x_t
    x_t = x_test[np.argmax(ucb)]
    
    # Observe
    y_t = true_f(x_t) + np.random.randn() * 0.1
    
    x_train = np.append(x_train, x_t)
    y_train = np.append(y_train, y_t)
    
    history_x.append(x_t)
    history_ucb_max.append(np.max(ucb))

# Plot
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Final posterior
mu_final, sigma_final = gp_posterior(x_train, y_train, x_test)
beta_final = 2 * np.sqrt(np.log(T) + 1) + 0.1

ax = axes[0, 0]
ax.plot(x_test, true_f(x_test), 'g-', linewidth=2, label='True function')
ax.plot(x_test, mu_final, 'b-', linewidth=2, label='GP mean')
ax.fill_between(x_test, mu_final - beta_final*sigma_final, 
                mu_final + beta_final*sigma_final, alpha=0.3, label='Confidence band')
ax.plot(x_train, y_train, 'rx', markersize=8, label='Observed points')
ax.set_title('Final GP posterior with confidence band')
ax.legend()
ax.grid(True, alpha=0.3)

# UCB evolution
ax = axes[0, 1]
for t in range(min(3, T)):
    mu_t, sigma_t = gp_posterior(x_train[:t+1], y_train[:t+1], x_test)
    beta_t = 2 * np.sqrt(np.log(t+1) + 1) + 0.1
    ucb_t = mu_t + beta_t * sigma_t
    ax.plot(x_test, ucb_t, label=f't={t+1}')
ax.set_title('UCB evolution over time')
ax.legend()
ax.grid(True, alpha=0.3)

# Regret
ax = axes[1, 0]
f_max = np.max([true_f(x) for x in x_test])
regret_cum = np.cumsum([f_max - true_f(x) for x in history_x])
ax.plot(regret_cum, linewidth=2, label='Cumulative regret')
ax.plot(np.sqrt(np.arange(1, T+1)) * 2, 'r--', label='√T upper bound')
ax.set_xlabel('Time step t')
ax.set_ylabel('Cumulative regret')
ax.legend()
ax.grid(True, alpha=0.3)

# Observed point progression
ax = axes[1, 1]
ax.scatter(range(T), history_x, s=100, alpha=0.6)
ax.set_xlabel('Step t')
ax.set_ylabel('Chosen x_t')
ax.set_title('Exploration trajectory')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/gp_ucb_bandit.png', dpi=100, bbox_inches='tight')
plt.close()
print('GP-UCB visualization saved')
```

### 실험 2 — Information gain 계산 (RBF kernel)

```python
def information_gain(x_points, length_scale=0.5, sigma_n=0.1):
    """Compute information gain γ_T = (1/2)log(det(I + σ_n^{-2} K))."""
    K = np.array([[rbf_kernel(xi, xj, length_scale) for xj in x_points] 
                  for xi in x_points])
    
    M = np.eye(len(x_points)) + (1/sigma_n**2) * K
    log_det = np.linalg.slogdet(M)[1]
    
    return 0.5 * log_det

# Measure γ_T for random point sets
gamma_hist = []

x_random_accumulated = np.array([])
for t in range(1, T+1):
    x_new = np.random.uniform(-3, 3, 1)
    x_random_accumulated = np.append(x_random_accumulated, x_new)
    gamma_t = information_gain(x_random_accumulated)
    gamma_hist.append(gamma_t)

plt.figure(figsize=(10, 5))
plt.plot(gamma_hist, linewidth=2, label='γ_T (random points)')
plt.plot(np.log(np.arange(1, T+1))**2, 'r--', label='(log T)^2')
plt.xlabel('Time step t')
plt.ylabel('Information gain')
plt.legend()
plt.grid(True, alpha=0.3)
plt.title('Information gain for 1D RBF kernel')
plt.savefig('/tmp/information_gain.png', dpi=100, bbox_inches='tight')
plt.close()
print('Information gain plot saved')
```

### 실험 3 — GP-UCB vs Random search

```python
def gp_ucb_sim(T, beta_fn):
    """GP-UCB algorithm."""
    x_train = np.array([])
    y_train = np.array([])
    regret_hist = []
    f_max = np.max([true_f(x) for x in np.linspace(-3, 3, 200)])
    
    x_test = np.linspace(-3, 3, 200)
    
    for t in range(1, T+1):
        if len(x_train) > 0:
            mu, sigma = gp_posterior(x_train, y_train, x_test)
        else:
            mu = np.zeros_like(x_test)
            sigma = np.ones_like(x_test)
        
        beta_t = beta_fn(t)
        ucb = mu + beta_t * sigma
        x_t = x_test[np.argmax(ucb)]
        
        y_t = true_f(x_t) + np.random.randn() * 0.1
        x_train = np.append(x_train, x_t)
        y_train = np.append(y_train, y_t)
        
        regret_hist.append(f_max - y_t)
    
    return np.cumsum(regret_hist)

def random_search_sim(T):
    """Random exploration baseline."""
    f_max = np.max([true_f(x) for x in np.linspace(-3, 3, 200)])
    x_random = np.random.uniform(-3, 3, T)
    regret_hist = [f_max - true_f(x) for x in x_random]
    return np.cumsum(regret_hist)

# Compare
T_test = 50
regret_gp_ucb = gp_ucb_sim(T_test, lambda t: 2*np.sqrt(np.log(t)) + 0.1)
regret_random = random_search_sim(T_test)

plt.figure(figsize=(10, 5))
plt.plot(regret_gp_ucb, label='GP-UCB', linewidth=2)
plt.plot(regret_random, label='Random search', linewidth=2)
plt.xlabel('Time step t')
plt.ylabel('Cumulative regret')
plt.legend()
plt.grid(True, alpha=0.3)
plt.title('GP-UCB vs Random search')
plt.savefig('/tmp/gp_ucb_vs_random.png', dpi=100, bbox_inches='tight')
plt.close()
print('GP-UCB comparison saved')
```

### 실험 4 — Length scale effect

```python
# RBF kernel의 length scale이 regret에 영향
length_scales = [0.2, 0.5, 1.0, 2.0]
regrets_by_ls = {}

for ls in length_scales:
    x_train = np.array([])
    y_train = np.array([])
    regret_cum = 0.0
    f_max = np.max([true_f(x) for x in np.linspace(-3, 3, 200)])
    x_test = np.linspace(-3, 3, 200)
    
    for t in range(T):
        if len(x_train) > 0:
            mu, sigma = gp_posterior(x_train, y_train, x_test, length_scale=ls)
        else:
            mu = np.zeros_like(x_test)
            sigma = np.ones_like(x_test)
        
        ucb = mu + 2*np.sqrt(np.log(t+1))*sigma
        x_t = x_test[np.argmax(ucb)]
        y_t = true_f(x_t) + np.random.randn()*0.1
        
        regret_cum += f_max - y_t
        x_train = np.append(x_train, x_t)
        y_train = np.append(y_train, y_t)
    
    regrets_by_ls[ls] = regret_cum

plt.figure(figsize=(10, 5))
lss = list(regrets_by_ls.keys())
rs = list(regrets_by_ls.values())
plt.bar(range(len(lss)), rs, color='steelblue')
plt.xticks(range(len(lss)), [f'l={ls}' for ls in lss])
plt.ylabel('Cumulative regret')
plt.title('Effect of RBF kernel length scale')
plt.grid(True, alpha=0.3, axis='y')
plt.savefig('/tmp/length_scale_effect.png', dpi=100, bbox_inches='tight')
plt.close()
```

---

## 🔗 실전 응용

### 1. **Hyperparameter Optimization** (Bayesian Optimization)

- Search space: hyperparameter values (learning rate, batch size, etc.)
- Objective: validation accuracy
- GP-UCB: sequentially choose next hyperparameter to evaluate

### 2. **Clinical Trial Design** (Adaptive Experimentation)

- Search space: drug dosage
- Objective: efficacy vs side effect
- GP for modeling dose-response curve

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Kernel known | Kernel learning: GP with hyperprior |
| Bounded function | Unbounded: requires weaker assumption |
| Low-dimensional ($d \lesssim 5$) | High-dim: information gain explodes (curse of dimensionality) |
| No cost | Cost-aware: regret per sample |

---

## 📌 핵심 정리

**GP-UCB**: 매 step $x_t = \arg\max_x [\mu_t(x) + \beta_t\sigma_t(x)]$

**Regret**:
$$\mathbb{E}[R_T] \leq \tilde O(\sqrt{T \gamma_T})$$

**Examples**:
- Linear (infinite dim): $\gamma_T = O(d\log T)$ → $\tilde O(d\sqrt T)$
- RBF (1D): $\gamma_T = O((\log T)^2)$ → $\tilde O(\sqrt{T}\log T)$
- RBF ($d$D): $\gamma_T = O((\log T)^{d+1})$ → exponential in $d$

---


$$\boxed{\,\mathbb{E}[R_T] \leq \tilde O(\sqrt{T\,\gamma_T}),\quad \gamma_T = \max_{|S|\leq T}\tfrac{1}{2}\log\det(I + \sigma^{-2}K_S)\,}$$

Information gain $\gamma_T$ 가 RKHS effective dimension 척도 — RBF, Matérn 등 kernel 별 $\gamma_T$ 가 regret 결정.

## 🤔 생각해볼 문제

### 문제 1 (기초)

GP posterior 에서 $\sigma_t^2(x)$ 가 무엇을 의미하는가? 데이터를 더 모으면 어떻게 변하는가?

<details>
<summary>해설</summary>

$\sigma_t^2(x)$ = posterior variance, 즉 $f(x)$ 의 conditional uncertainty given $(x_1, y_1), \ldots, (x_t, y_t)$.

More data → $\sigma_t$ 감소 (불확실성 감소, exploitation 증가).

관측하지 않은 점: $\sigma_t$ 높음 (exploration 필요). $\square$

</details>

### 문제 2 (심화)

Information gain $\gamma_T = (1/2)\log\det(I + \sigma_n^{-2}K_S)$ 가 왜 mutual information 과 동일한가?

<details>
<summary>해설</summary>

$$\gamma_T = \mathbb{I}(y_S; f_S) = H(y_S) - H(y_S \mid f_S)$$

$$= \frac{1}{2}\log\det(2\pi e \Sigma) - \frac{1}{2}\log\det(2\pi e \sigma_n^2 I)$$

$$= \frac{1}{2}[\log\det(K_S + \sigma_n^2 I) - \log\det(\sigma_n^2 I)]$$

$$= \frac{1}{2}\log\det(I + \sigma_n^{-2}K_S) \quad \square$$

</details>

### 문제 3 (논문 비평)

Srinivas et al. (2010) 이 왜 information gain 에 기반한 bound 를 제안했는가? 왜 dimension $d$ 대신 $\gamma_T$ 를 사용했는가?

<details>
<summary>해설</summary>

**Kernel-dependent complexity**: RBF, Matérn, Sobolev 등 다양한 kernel → dimension-dependent upper bound 일일이 계산 필요.

**Universal bound**: information gain $\gamma_T$ 는 kernel 과 독립적으로 정의 → 어떤 kernel 도 regret bound 적용 가능.

**Trade-off**: $\gamma_T$ 계산은 어려울 수 있으나 (NP-hard 일반적), **algorithm은 kernel-agnostic** 이고 **이론만 kernel-specific**. Modern Bayesian optimization 의 표준. $\square$

</details>

---

<div align="center">

[◀ 이전: Regret Bound — O(d√(T log T))](./04-linear-bandit-regret.md) | [📚 README](../README.md) | [다음 ▶: PAC-MDP Framework](../ch5-pac-mdp/01-pac-mdp-framework.md)

</div>
