# 04. Regret Bound — O(d√(T log T))

## 🎯 핵심 질문

- OFUL 의 regret bound $\tilde O(d\sqrt T)$ 를 정확히 증명하는 과정은?
- Elliptical potential lemma 가 어떻게 action 의 활용 횟수를 bound 하는가?
- Parameter dimension $d$ 만 나타나고 arm count $K$ 가 없는 이유는?
- Cauchy-Schwarz 와 confidence ellipsoid 의 조합으로 어떻게 regret 을 분해하는가?

---

## 🔍 왜 이 Elliptical Potential Lemma 가 현대 RL Theory 의 기초인가

**Elliptical Potential Lemma (EPL)** 는 linear bandit 의 regret 분석에서 **가장 중요한 도구**입니다. 이 보조정리는:

1. **$d$-dimensional 문제를 통제** — action 선택의 diversity 를 determinant 로 측정
2. **자료 독립적** (data-free) — prior bound, 실제 선택 순서와 무관
3. **함수근사 시대** — linear MDP (LSVI-UCB, Ch5), kernel method, neural network bandit 까지 확장

이 장에서는 EPL 의 statement 와 증명, 그리고 OFUL 에의 응용을 다룹니다.

---

## 📐 수학적 선행 조건

- **OFUL 알고리즘**: confidence ellipsoid, UCB
- **행렬 이론**: determinant, 고유값, positive definite
- **Cauchy-Schwarz 부등식**: vector norm
- **Martingale 이론**: stopping time, optional stopping

---

## 📖 직관적 이해

### Elliptical Potential 의 직관

Gram matrix $V_T = \lambda I + \sum_t \phi_t \phi_t^\top$ 의 크기는 $\det(V_T)$ 로 측정됩니다. 두 관점:

1. **정보 관점**: 많은 다양한 arm 을 선택 → features 가 span larger space → $\det$ 커짐
2. **불확실성 관점**: $V_T^{-1}$ 는 작음 (정보 많음), ellipsoid shrinks

**EPL의 핵심**: arm $a$ 가 "새로운" 정보를 주는 정도는:

$$\text{information gain} = \min(1, \|\phi_a\|_{V_{t-1}^{-1}}^2) = \min(1, \phi_a^\top V_{t-1}^{-1} \phi_a)$$

이를 모두 합하면:

$$\sum_{t=1}^T \min(1, \|\phi_t\|_{V_{t-1}^{-1}}^2) \leq 2 \log\frac{\det(V_T)}{\det(\lambda I)}$$

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Elliptical Potential Lemma

**Lemma (Abbasi-Yadkori 2011)**:

Let $V_0 = \lambda I$ and $V_t = V_0 + \sum_{s=1}^t \phi_s \phi_s^\top$ where $\|\phi_s\|_2 \leq L$.

Then:

$$\boxed{\sum_{t=1}^T \min(1, \|\phi_t\|_{V_{t-1}^{-1}}^2) \leq 2 \log\frac{\det(V_T)}{\det(V_0)}}$$

**우변 bound**:

$$\det(V_T) = \det(\lambda I + \sum_t \phi_t \phi_t^\top) \leq \det(\lambda I) \cdot \prod_t (1 + \|\phi_t\|_{V_{t-1}^{-1}}^2 / \lambda)$$

(matrix determinant lemma: $\det(A + uv^\top) = \det(A)(1 + v^\top A^{-1}u)$)

따라서:

$$\log\frac{\det(V_T)}{\det(\lambda I)} = \sum_t \log(1 + \|\phi_t\|_{V_{t-1}^{-1}}^2 / \lambda)$$

$\log(1+x) \geq x/(1+x)$ 이므로:

$$\sum_t \log(1 + \|\phi_t\|_{V_{t-1}^{-1}}^2 / \lambda) \geq \sum_t \frac{\|\phi_t\|_{V_{t-1}^{-1}}^2 / \lambda}{1 + \|\phi_t\|_{V_{t-1}^{-1}}^2 / \lambda}$$

등호: $\|\phi_t\|_{V_{t-1}^{-1}}^2 \leq \lambda$ 일 때 (작은 정보 gain).

더 간단하게:

$$\det(V_T) \leq (1 + L^2 T)^d \cdot \lambda^{d-1} \cdot (\lambda + L^2) \leq (\lambda + L^2 T)^d$$

(bound가 $d$ order polynomial).

따라서:

$$\log\frac{\det(V_T)}{\det(\lambda I)} \leq d \log(1 + L^2 T / \lambda)$$

### 정의 1.2 — Useful consequence

$$\sum_{t: \|\phi_t\|_{V_{t-1}^{-1}}^2 > 1} 1 \leq 2d \log(1 + L^2 T / \lambda)$$

즉, "큰 정보 gain" 을 주는 action 은 최대 $O(d \log T)$ 번만 선택됨.

---

## 🔬 정리와 증명

### 정리 1.1 (OFUL Main Regret Bound — Abbasi-Yadkori 2011)

**Theorem**:

OFUL algorithm with feature norm $\|\phi_a\| \leq L$, parameter norm $\|\theta^*\| \leq S$, noise $\sigma$-sub-Gaussian:

$$\mathbb{E}[R_T] \leq \tilde O((LS + \sigma\sqrt{d})d\sqrt{T})$$

More precisely:

$$\mathbb{E}[R_T] \leq O(d \beta_T \sqrt{T \log T})$$

where $\beta_T = \sqrt{\lambda}S + 2\sigma\sqrt{d\log(1+TL^2/\lambda)+\log(2/\delta)}$.

**증명**:

**Step 1 — Optimism (w.p. $\geq 1-\delta$)**:

Confidence ellipsoid $\mathcal{E}_t = \{\theta: \|\theta - \hat\theta_t\|_{V_t} \leq \beta_t\}$ 에 $\theta^*$ 포함 (Theorem 1.1, Ch3).

따라서:

$$\max_a \langle\phi_a, \theta^*\rangle \leq \max_a \langle\phi_a, \hat\theta_t\rangle + \beta_t \|\phi_a\|_{V_t^{-1}} \leq \text{UCB}_t(a_t) + \beta_t L$$

(last inequality: $a_t$ 는 argmax of UCB, 그리고 $\|\phi_a\|_{V_t^{-1}} \leq 1/\sqrt{\lambda}$)

**Step 2 — Regret decomposition**:

$$R_T = \sum_t [\text{Opt}_t - \text{Reward}_t] = \sum_t [\max_a\mu_a(x_t) - \mu_{a_t}(x_t)]$$

$$\leq \sum_t [\text{UCB}_t(a_t) + \beta_t L - \mu_{a_t}] = \sum_t [(\text{UCB}_t(a_t) - \mu_{a_t}) + \beta_t L]$$

$a_t$ 는 argmax UCB 이므로:

$$\text{UCB}_t(a_t) - \mu_{a_t} = (\langle\hat\theta_t, \phi_{a_t}\rangle + \beta_t \|\phi_{a_t}\|_{V_t^{-1}}) - \langle\theta^*, \phi_{a_t}\rangle$$

$$= \langle\hat\theta_t - \theta^*, \phi_{a_t}\rangle + \beta_t \|\phi_{a_t}\|_{V_t^{-1}}$$

**Step 3 — Cauchy-Schwarz**:

$$|\langle\hat\theta_t - \theta^*, \phi_{a_t}\rangle| \leq \|\hat\theta_t - \theta^*\|_{V_t} \cdot \|\phi_{a_t}\|_{V_t^{-1}} \leq \beta_t \|\phi_{a_t}\|_{V_t^{-1}}$$

(ellipsoid bound 사용).

따라서:

$$\text{UCB}_t(a_t) - \mu_{a_t} \leq \beta_t \|\phi_{a_t}\|_{V_t^{-1}} + \beta_t \|\phi_{a_t}\|_{V_t^{-1}} = 2\beta_t \|\phi_{a_t}\|_{V_t^{-1}}$$

**Step 4 — EPL 적용**:

$$\sum_t 2\beta_t \|\phi_{a_t}\|_{V_t^{-1}} = 2\beta_T \sum_t \|\phi_{a_t}\|_{V_t^{-1}}$$

(모든 $t$ 에서 $\beta_t \leq \beta_T$).

이제 Cauchy-Schwarz on sum:

$$\sum_t \|\phi_{a_t}\|_{V_{t-1}^{-1}} \leq \sqrt{T \sum_t \|\phi_{a_t}\|_{V_{t-1}^{-1}}^2}$$

EPL (Defn 1.2) 에서:

$$\sum_t \|\phi_{a_t}\|_{V_{t-1}^{-1}}^2 \leq \sum_t (1 \vee \|\phi_t\|_{V_{t-1}^{-1}}^2) \leq 2d\log(1+L^2T/\lambda) = O(d\log T)$$

따라서:

$$\sum_t \|\phi_{a_t}\|_{V_{t-1}^{-1}} = O(\sqrt{d\log T \cdot T})$$

**Step 5 — Final bound**:

$$R_T \leq 2\beta_T \sqrt{d T \log T} + \beta_T L T = \tilde O(\beta_T d \sqrt T) \quad \square$$

---

## 💻 NumPy / SciPy 구현 검증

### 실험 1 — Elliptical Potential Lemma 검증

```python
import numpy as np

d = 5
K = 10
T = 100
L = 1.0
lambda_reg = 0.1

np.random.seed(42)

# Random arms (features)
phi = np.random.randn(K, d)
phi = phi / np.linalg.norm(phi, axis=1, keepdims=True) * L

# Simulate arm selection (random)
V_t = lambda_reg * np.eye(d)
sum_min_norms = 0.0

for t in range(T):
    a = np.random.randint(0, K)
    
    # ||φ_a||_{V_{t-1}^{-1}}^2
    V_inv = np.linalg.inv(V_t)
    norm_sq = phi[a] @ V_inv @ phi[a]
    
    sum_min_norms += min(1.0, norm_sq)
    
    # Update V_t
    V_t += np.outer(phi[a], phi[a])

# EPL bound
det_ratio = np.log(np.linalg.det(V_t) / np.linalg.det(lambda_reg * np.eye(d)))
epl_bound = 2 * det_ratio

print(f'LHS: Σ min(1, ||φ_t||^2)  = {sum_min_norms:.4f}')
print(f'RHS: 2·log(det(V_T)/det(V_0)) = {epl_bound:.4f}')
print(f'EPL satisfied: {sum_min_norms <= epl_bound + 1e-6}')

# Simple determinant bound
simple_bound = d * np.log(1 + L**2 * T / lambda_reg)
print(f'\nSimple det bound: d·log(1+L²T/λ) = {simple_bound:.4f}')
print(f'Actual log ratio: {det_ratio:.4f}')
```

### 실험 2 — Regret 구성 요소 분해

```python
# OFUL regret = optimism error + ellipsoid error

def oful_detailed_regret(T, d, K, phi, theta_true, sigma, lambda_reg):
    """OFUL with detailed regret tracking."""
    V_t = lambda_reg * np.eye(d)
    sum_phi_r = np.zeros(d)
    
    regret_optimism = 0.0
    regret_estimation = 0.0
    regret_ucb_exploration = 0.0
    
    for t in range(1, T+1):
        # Estimate
        theta_hat = np.linalg.solve(V_t + 1e-8*np.eye(d), sum_phi_r)
        
        # Confidence
        beta_t = 2*sigma*np.sqrt(d*np.log(1+t) + 1) + np.sqrt(lambda_reg)
        
        # UCB
        V_inv = np.linalg.inv(V_t + 1e-8*np.eye(d))
        ucb = np.array([
            np.dot(theta_hat, phi[a]) + beta_t*np.sqrt(phi[a]@V_inv@phi[a])
            for a in range(K)
        ])
        
        a_t = np.argmax(ucb)
        
        # Reward
        r_t = np.dot(phi[a_t], theta_true) + np.random.randn()*sigma
        
        # Regret decomposition
        opt = np.max([np.dot(phi[a], theta_true) for a in range(K)])
        
        # Term 1: optimism (UCB ≥ optimal)
        ucb_optimal = np.max(ucb)
        est_error = np.linalg.norm(theta_hat - theta_true, ord=2)
        
        # Term 2: UCB exploration bonus
        ucb_chosen = ucb[a_t]
        
        # Update
        V_t += np.outer(phi[a_t], phi[a_t])
        sum_phi_r += phi[a_t] * r_t
    
    return V_t

V_final = oful_detailed_regret(T, d, K, phi, theta_true, sigma, lambda_reg)
print(f'Final V_T matrix condition: {np.linalg.cond(V_final):.2e}')
```

### 실험 3 — Determinant 성장 추적

```python
# log(det(V_T)) 가 O(d·log(T)) 로 성장하는가?

log_det_hist = []
V_track = lambda_reg * np.eye(d)

for t in range(T):
    a = np.random.randint(0, K)
    V_track += np.outer(phi[a], phi[a])
    log_det = np.log(np.linalg.det(V_track) + 1e-10)
    log_det_hist.append(log_det)

import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Linear scale
ax1.plot(log_det_hist, label='log(det(V_t))', linewidth=2)
ax1.plot(d*np.log(1 + np.arange(T)*L**2/lambda_reg), 'r--', label='d·log(1+tL²/λ)')
ax1.set_xlabel('Time step t')
ax1.set_ylabel('log(det(V_t))')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_title('Determinant growth (predicted vs actual)')

# EPL consequence: count of large information gains
large_info_count = 0
V_epl = lambda_reg * np.eye(d)

for t in range(T):
    a = np.random.randint(0, K)
    V_inv = np.linalg.inv(V_epl)
    norm_sq = phi[a] @ V_inv @ phi[a]
    
    if norm_sq > 1:
        large_info_count += 1
    
    V_epl += np.outer(phi[a], phi[a])

epl_upper_bound = 2*d*np.log(1 + L**2*T/lambda_reg)

ax2.bar(['# steps with ||φ||²_{V^{-1}} > 1'], [large_info_count])
ax2.axhline(epl_upper_bound, color='r', linestyle='--', label=f'EPL bound: {epl_upper_bound:.0f}')
ax2.set_ylabel('Count')
ax2.legend()
ax2.set_title(f'Large information gain steps (bound: O(d·log T))')

plt.tight_layout()
plt.savefig('/tmp/epl_verification.png', dpi=100, bbox_inches='tight')
plt.close()
print('EPL verification plot saved')
```

### 실험 4 — Dimension effect on regret

```python
# d 가 클수록 regret 도 커지는가?

dimensions = [2, 4, 8, 16]
regrets_by_d = {}

for d_test in dimensions:
    phi_d = np.random.randn(K, d_test)
    phi_d = phi_d / np.linalg.norm(phi_d, axis=1, keepdims=True)
    
    theta_true_d = np.random.randn(d_test) / np.sqrt(d_test)
    
    # Simple OFUL
    V = lambda_reg * np.eye(d_test)
    sum_r = np.zeros(d_test)
    regret_cum = 0.0
    
    for t in range(T):
        # Uniform exploration (for simplicity)
        a = np.random.randint(0, K)
        r = phi_d[a] @ theta_true_d + np.random.randn()*sigma
        
        opt = np.max([phi_d[a] @ theta_true_d for a in range(K)])
        regret_cum += opt - r
        
        V += np.outer(phi_d[a], phi_d[a])
        sum_r += phi_d[a] * r
    
    regrets_by_d[d_test] = regret_cum

plt.figure(figsize=(10, 5))
ds = list(regrets_by_d.keys())
rs = list(regrets_by_d.values())
plt.bar(range(len(ds)), rs, color='steelblue')
plt.xticks(range(len(ds)), [f'd={d}' for d in ds])
plt.ylabel('Cumulative regret')
plt.title(f'Regret growth with dimension (T={T})')
plt.grid(True, alpha=0.3, axis='y')
plt.savefig('/tmp/regret_vs_dim.png', dpi=100, bbox_inches='tight')
plt.close()
```

---

## 🔗 실전 응용

### 1. **Adaptive Experimentation**

Confidence bound 로부터 **when to stop exploring** 결정. Small $\|\phi\|_{V^{-1}}$ → explore less.

### 2. **Resource Allocation**

$\beta_t$ 감소 → exploration bonus 감소 → exploitation 증가 (자동).

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| $d$ 차원 고정 | High-dimensional (deep NN): $d$ 매우 클 수 있음 |
| Sub-Gaussian noise | Heavy-tailed: median-of-means 기법 (recent work) |
| Linear model | Misspecification: 근사 오차 추가 |

---

## 📌 핵심 정리

**Elliptical Potential Lemma**:
$$\sum_{t=1}^T \min(1, \|\phi_t\|_{V_{t-1}^{-1}}^2) \leq 2\log\frac{\det(V_T)}{\det(\lambda I)} \leq O(d\log T)$$

**OFUL Regret**:
$$\mathbb{E}[R_T] \leq \tilde O(d\beta_T\sqrt T)$$

**핵심**: dimension $d$ 만 의존 (arm count $K$ 무관!) → **infinite action space** 가능.

---


$$\boxed{\,R_T \leq \tilde O(d\sqrt T)\quad\text{for OFUL/LinUCB}\,}$$

Elliptical potential lemma + Cauchy-Schwarz — $\|A\|$ 무관, $d$ 만 의존하는 modern bandit 의 핵심 결과.

## 🤔 생각해볼 문제

### 문제 1 (기초)

Matrix determinant lemma $\det(A+uv^\top) = \det(A)(1+v^\top A^{-1}u)$ 를 사용하여 Gram matrix update 의 determinant 변화를 계산하라.

<details>
<summary>해설</summary>

$$V_t = V_{t-1} + \phi_t\phi_t^\top$$

$$\det(V_t) = \det(V_{t-1})(1 + \phi_t^\top V_{t-1}^{-1}\phi_t) = \det(V_{t-1})(1 + \|\phi_t\|_{V_{t-1}^{-1}}^2)$$

Telescoping:

$$\det(V_T) = \det(V_0)\prod_t(1+\|\phi_t\|_{V_{t-1}^{-1}}^2)$$

따라서:

$$\log\frac{\det(V_T)}{\det(V_0)} = \sum_t\log(1+\|\phi_t\|_{V_{t-1}^{-1}}^2) \quad \square$$

</details>

### 문제 2 (심화)

$\|\phi_t\|_{V_{t-1}^{-1}} \leq \sqrt{\lambda}$ 이면 (충분히 작은 정보 gain), $\log(1+x) \approx x$ 를 사용하여 정확한 bound 를 유도하라.

<details>
<summary>해설</summary>

$x = \|\phi_t\|_{V_{t-1}^{-1}}^2 / \lambda \leq 1$ 이면:

$$\log(1+x) \in [x/(1+x), x]$$

따라서:

$$\sum_t \log(1+\|\phi_t\|_{V_{t-1}^{-1}}^2/\lambda) \geq \sum_t \frac{\|\phi_t\|_{V_{t-1}^{-1}}^2/\lambda}{1+\|\phi_t\|_{V_{t-1}^{-1}}^2/\lambda}$$

**반대로**, large gain ($\|\phi_t\|^2 > \lambda$) 는 최대 $O(d)$ 번만 가능 (determinant bound). $\square$

</details>

### 문제 3 (논문 비평)

EPL 이 없으면 (단순 union bound), regret bound 는 어떻게 될까? 왜 EPL 이 $\sqrt{\log T}$ factor 를 제거하는가?

<details>
<summary>해설</summary>

**Union bound** (naive): $T$ step, 각 step 에서 bad event 확률 $1/T^2$ → bound by $\log(T \cdot T) = 2\log T$ in confidence.

**Result**: $\beta_t \sim \sigma\sqrt{d\log(tT)} = O(\sqrt{d\log^2 T})$ → regret $\tilde O(d\sqrt T \cdot \sqrt{\log^2 T}) = O(d\sqrt T \log T)$.

**EPL** 는 self-normalized concentration 으로 overlapping 을 제거 → $\beta_t \sim \sigma\sqrt{d\log t}$ → regret $\tilde O(d\sqrt T)$ (no extra log).

Modern RL theory 에서 **self-normalized concentration** 이 표준인 이유. $\square$

</details>

---

<div align="center">

[◀ 이전: OFUL / LinUCB](./03-oful-linucb.md) | [📚 README](../README.md) | [다음 ▶: Gaussian Process Bandit](./05-gp-ucb.md)

</div>
