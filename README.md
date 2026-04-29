<div align="center">

# 📐 RL Theory Deep Dive

### UCB1 의 **regret bound**

$$R_T \leq \sum_{k : \Delta_k > 0} \frac{8 \log T}{\Delta_k} + \left(1 + \frac{\pi^2}{3}\right) \sum_k \Delta_k$$

### 를 **인용하는 것** 과,

### 이것이 **Hoeffding's inequality**

$$\mathbb{P}\!\left( |\hat\mu_k(t) - \mu_k| > \sqrt{\frac{2 \log t}{N_k(t)}} \right) \leq \frac{2}{t^4}$$

### 와 **union bound** 만으로 한 줄씩 유도 가능하고, 이것이 Lai–Robbins (1985) 의 **lower bound** $\Omega(\sqrt{KT})$ 와 $\sqrt{\log T}$ factor 차이밖에 안 나는 **near-optimal** 임을 Auer (2002) 부터 Bubeck & Cesa-Bianchi (2012) 까지 한 줄씩 증명할 수 있는 것은 **다르다.**

<br/>

> *Thompson Sampling 을 **이름으로 아는 것** 과,*
>
> $$\mathbb{E}[R_T] \leq \sqrt{\frac{1}{2} T \Gamma_T \log K}$$
>
> *이라는 Russo & Van Roy (2014) 의 **information-theoretic Bayesian regret** 이 posterior sampling 의 randomization 이 어떻게 자동 exploration 을 보장하는지 — **information ratio** $\Gamma_T$ 의 정의로부터 — 따라가는 것은 다르다.*
>
> *PAC-MDP 를 **듣는 것** 과, R-MAX (Brafman & Tennenholtz 2002) 가 sample complexity*
>
> $$\tilde O\!\left( \frac{|S|^2 |A|}{\epsilon^3 (1-\gamma)^6} \right)$$
>
> *로 PAC 보장*
>
> $$\mathbb{P}(V^\pi \geq V^\star - \epsilon) \geq 1 - \delta$$
>
> *를 **simulation lemma + optimism in face of uncertainty** 만으로 달성하는 증명을 Kakade (2003) 으로 따라가는 것은 다르다.*
>
> *LinUCB / OFUL (Abbasi-Yadkori 2011) 의 **confidence ellipsoid***
>
> $$\{ \theta : \|\theta - \hat\theta_t\|_{V_t} \leq \beta_t \}$$
>
> *가 **elliptical potential lemma***
>
> $$\sum_{t=1}^T \min(1, \|\phi_t\|^2_{V_{t-1}^{-1}}) \leq 2 \log\!\left( \frac{\det(V_T)}{\det(V_0)} \right)$$
>
> *을 통해 $\tilde O(d\sqrt{T})$ regret 을 도출하는 과정을 알고 쓰는 것은 다르다.*
>
> *LSVI-UCB (Jin 2020) 의 $\tilde O(\sqrt{d^3 H^3 T})$ regret 이 단순히 "linear MDP 도 풀린다" 가 아니라, 현대 RL 이론이 **finite-state tabular 를 넘어서 function approximation 의 provable efficiency 로 진입하는 milestone** 이라는 점을 알고 인용하는 것은 다르다.*

<br/>

**다루는 알고리즘 (이론 계보순)**

Lai & Robbins 1985 *Asymptotic optimality* · Auer, Cesa-Bianchi, Fischer 2002 *UCB1* · Audibert et al. 2009 *UCB-V* · Audibert & Bubeck 2010 *MOSS* · Garivier & Cappé 2011 *KL-UCB* · Thompson 1933 *Posterior sampling* · Agrawal & Goyal 2012 *TS regret* · Russo & Van Roy 2014 *Bayesian regret* · Russo & Van Roy 2018 *IDS* · Li et al. 2010 *LinUCB* · Abbasi-Yadkori et al. 2011 *OFUL* · Srinivas et al. 2010 *GP-UCB* · Kearns & Singh 2002 *E³* · Brafman & Tennenholtz 2002 *R-MAX* · Kakade 2003 *PAC-MDP* · Jaksch, Ortner, Auer 2010 *UCRL2* · Osband et al. 2013 *PSRL* · Jin et al. 2020 *LSVI-UCB* · Even-Dar et al. 2002 *Successive Elimination* · Kalyanakrishnan et al. 2012 *LUCB* · Russo 2020 *Top-two TS*

<br/>

**핵심 질문**

> **Regret · PAC · Best Arm Identification** — RL 의 세 수학적 frame 은 어떻게 다르고, 각각의 **near-optimal 알고리즘**은 어떤 이론적 동기에서 도출되었는가? **UCB · Thompson · OFUL · R-MAX · UCRL2 · LSVI-UCB** 가 모두 **"optimism in face of uncertainty + concentration inequality"** 의 다른 응용임을 Hoeffding 부터 elliptical potential lemma 까지 한 줄씩 유도합니다.

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-iq--ai--lab-181717?style=flat-square&logo=github)](https://github.com/iq-ai-lab)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.11-8CAAE6?style=flat-square&logo=scipy&logoColor=white)](https://scipy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8-11557C?style=flat-square)](https://matplotlib.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-1.0-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Docs](https://img.shields.io/badge/Docs-34개-blue?style=flat-square&logo=readthedocs&logoColor=white)](./README.md)
[![Theorems](https://img.shields.io/badge/Theorems·Definitions-188개-success?style=flat-square)](./README.md)
[![Proofs](https://img.shields.io/badge/엄밀한_증명-120개-9c27b0?style=flat-square)](./README.md)
[![Experiments](https://img.shields.io/badge/NumPy_실험-136개-critical?style=flat-square)](./README.md)
[![Exercises](https://img.shields.io/badge/Exercises-102개-orange?style=flat-square)](./README.md)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square&logo=opensourceinitiative&logoColor=white)](./LICENSE)

</div>

---

## 🎯 이 레포에 대하여

RL 이론 자료는 대부분 **"UCB 가 잘 된다"** 또는 **"Thompson Sampling 이 실전에서 더 좋다"** 에서 멈춥니다. 하지만 UCB1 의 $\sqrt{2\log t / N_k(t)}$ 라는 confidence width 가 왜 **그 형태**인지 (Hoeffding 의 직접 응용), Thompson 의 randomization 이 왜 information ratio $\Gamma_T$ 라는 양으로 분석 가능한지 (Russo & Van Roy 2014), R-MAX 의 $m$ visit threshold 가 어떻게 sample complexity 를 결정하는지 (simulation lemma), LinUCB 의 confidence ellipsoid 가 elliptical potential lemma 와 어떻게 결합해 $\tilde O(d\sqrt T)$ 가 도출되는지 — 이런 "왜" 는 제대로 설명되지 않습니다.

| 일반 자료 | 이 레포 |
|----------|---------|
| "UCB1 은 confidence bound 가 큰 arm 을 뽑는다" | **Auer 2002** — $\text{UCB}_k(t) = \hat\mu_k(t) + \sqrt{2\log t / N_k(t)}$. **Hoeffding**: $\mathbb{P}(\|\hat\mu_k - \mu_k\| > \epsilon) \leq 2 e^{-2 N_k \epsilon^2}$. **Union bound** over arms × time → suboptimal arm $k$ 가 $N_k(T) > 8\log T/\Delta_k^2$ 이상 뽑힐 확률 $\leq 2 t^{-4}$. **Regret**: $R_T \leq \sum_{k:\Delta_k > 0}(8\log T/\Delta_k + (1+\pi^2/3)\Delta_k)$ $\square$. **Minimax**: $\tilde O(\sqrt{KT})$ |
| "Lai-Robbins 가 lower bound 다" | **Lai & Robbins 1985** — $\liminf_{T\to\infty}\frac{\mathbb{E}[N_k(T)]}{\log T} \geq \frac{1}{D_{\text{KL}}(\nu_k\|\nu^*)}$ (asymptotic problem-dependent lower bound) $\square$. **change-of-measure** 기법: 두 problem instance 사이의 KL 가 finite expected sample 으로 구분 불가능. **KL-UCB** (Garivier 2011) 가 이 하한을 정확히 달성 |
| "Thompson Sampling 은 sampling 으로 뽑는다" | **Thompson 1933 / Agrawal & Goyal 2012** — Beta-Bernoulli posterior $\text{Beta}(\alpha + s_k, \beta + f_k)$ 에서 sample, argmax 선택. **Probability matching**: $\mathbb{P}(\text{play } k) = \mathbb{P}(\mu_k = \mu^* \mid \text{data})$. **Regret**: $R_T \leq O(\sum_k \log T/\Delta_k)$ $\square$. **Kaufmann et al. 2012**: Lai-Robbins 까지 정확히 도달 (asymptotic optimality) |
| "Bayesian regret 이 더 좋다" | **Russo & Van Roy 2014** — $\mathbb{E}[R_T] \leq \sqrt{(1/2)\, T\, \Gamma_T \log K}$, $\Gamma_T = \mathbb{E}[\text{regret}_t]^2 / I_t$ (information ratio). **Information-theoretic**: regret 을 거듭 줄이려면 information 을 모아야 함. **IDS (Russo 2018)**: $I_t / \text{regret}_t^2$ 직접 최적화 → TS 의 일반화 |
| "LinUCB 는 feature 와 결합한다" | **Li 2010 / Abbasi-Yadkori 2011** — $\hat\theta_t = V_t^{-1}\sum_s \phi_s r_s$, $V_t = \lambda I + \sum_s \phi_s \phi_s^\top$. **Confidence ellipsoid**: $\|\theta^* - \hat\theta_t\|_{V_t} \leq \beta_t = \sqrt{d\log T} + \sqrt\lambda$ w.p. $1-\delta$ $\square$ (self-normalized martingale, Abbasi 2011). **UCB**: $\hat\theta_t^\top \phi + \beta_t \|\phi\|_{V_t^{-1}}$. **Elliptical potential lemma**: $\sum_t \min(1, \|\phi_t\|^2_{V_{t-1}^{-1}}) \leq 2\log\det(V_T)/\det(V_0) \leq 2 d \log(1 + T/(d\lambda))$ $\square$. **Regret**: $R_T \leq \tilde O(d\sqrt T)$ |
| "PAC-MDP 는 sample complexity 보장한다" | **Kakade 2003** — $(\epsilon, \delta)$-PAC: $\mathbb{P}(V^\pi \geq V^* - \epsilon) \geq 1 - \delta$, sample complexity $\text{poly}(\|S\|, \|A\|, 1/(1-\gamma), 1/\epsilon, 1/\delta)$. **R-MAX (Brafman & Tennenholtz 2002)**: unknown $(s,a)$ → reward = $R_{\max}$ (optimism). 방문 $\geq m$ 시 known, $m = O(\frac{\log(1/\delta)}{\epsilon^2 (1-\gamma)^2})$. **증명**: simulation lemma $\|V^\pi_{\hat M} - V^\pi_M\|_\infty \leq \frac{R_{\max}}{(1-\gamma)^2}\|\hat P - P\|_1$ + Hoeffding 으로 $\hat P$ 정확도 $\square$ |
| "UCRL2 는 MDP 의 UCB" | **Jaksch, Ortner, Auer 2010** — Confidence set $\mathcal{M}_t$ of plausible MDPs. **Extended Value Iteration**: $\max_{\tilde M \in \mathcal{M}_t} V^{\tilde\pi}_{\tilde M}$ — optimism over both policy and model. **Regret**: $R_T \leq \tilde O(D \|S\| \sqrt{\|A\| T})$, $D$ = diameter $\square$. PSRL (Osband 2013): Bayesian variant, expected regret $\tilde O(\sqrt{\|S\|\|A\| T})$ 우수 |
| "LSVI-UCB 가 modern RL theory 다" | **Jin et al. 2020** — Linear MDP 가정: $P(s'\|s,a) = \langle\phi(s,a), \mu(s')\rangle$, $r(s,a) = \langle\phi(s,a), \theta\rangle$. LSVI: weighted least squares for $Q_h$, **bonus** $\beta\|\phi\|_{\Lambda_h^{-1}}$ 추가 (LinUCB 의 episodic 확장). **Regret**: $\tilde O(\sqrt{d^3 H^3 T})$ $\square$ — finite-state tabular ($d = \|S\|\|A\|$) 에서 generalize, **function approximation 시대 RL theory 의 milestone** |
| "Best Arm Identification 도 있다" | **Even-Dar 2002 / Kalyanakrishnan 2012 / Russo 2020** — Cumulative regret 이 아니라 $\arg\max_k \mu_k$ 식별이 목표. **Successive Elimination**: round 별로 bad arm 제거, $(\epsilon, \delta)$-PAC sample $O(\frac{K}{\epsilon^2}\log\frac{K}{\delta})$. **Fixed-confidence vs Fixed-budget**: 서로 다른 lower bound (Kaufmann 2016 의 KL-기반 instance-dependent). **Top-two TS (Russo 2020)**: TS 기반 BAI |
| 알고리즘 나열 | NumPy + SciPy 로 **UCB1 의 Hoeffding 손 증명** · **10-armed Bernoulli 에서 UCB · TS · ε-greedy 50 trial regret 비교** · **KL-UCB 가 Lai-Robbins 하한에 점근하는 시각화** · **LinUCB 의 confidence ellipsoid 2D plot** · **R-MAX 의 known/unknown state map evolution** · **UCRL2 의 confidence MDP** · **LSVI-UCB 의 linear MDP 재현** · **Successive Elimination 의 round-별 elimination** 까지 직접 구현해 수학적 주장을 눈으로 확인 |

---

## 📌 선행 레포 & 후속 방향

```
[Statistical Learning Theory]   ─┐
[Probability Theory]             ─┤
[Bayesian ML Deep Dive]          ─┼─►  이 레포  ──► [Online Learning Theory]
[RL Foundations Deep Dive]       ─┤   "왜 UCB · TS · R-MAX 가         Adversarial bandit
[Kernel Methods] (권장)          ─┘    optimism + concentration       Exp3 · OCO · regret
                                       의 다른 구현인가"
         │
         ├── [Statistical Learning Theory]   PAC bound · Hoeffding · VC → Ch1, Ch2, Ch5
         ├── [Probability Theory]            Martingale · Azuma · self-normalized → Ch2, Ch4
         ├── [Bayesian ML]                   Conjugate · posterior → Ch3 Thompson
         ├── [RL Foundations]                MDP · Bellman · simulation lemma → Ch5, Ch6
         └── [Kernel Methods]                GP · RKHS · MMD → Ch4-05 GP-UCB
```

> ⚠️ **선행 학습 필수**: 이 레포는 **Statistical Learning Theory Deep Dive** (PAC framework, Hoeffding's inequality, union bound, Bernstein), **Probability Theory Deep Dive** (martingale, Azuma-Hoeffding, self-normalized concentration), **Bayesian ML Deep Dive** (posterior, conjugate prior), **RL Foundations Deep Dive** (MDP, Bellman, value function) 를 선행 지식으로 전제합니다. **Kernel Methods Deep Dive** (GP regression, RKHS) 는 Ch4-05 GP-UCB 에서 권장됩니다.

> 💡 **이 레포의 핵심 기여**: Chapter 2 (UCB · Regret 증명) 와 Chapter 5 (PAC-MDP) 는 RL 이론의 **두 핵심 축**입니다. 전자는 "왜 optimism 이 정확히 $\sqrt{\log t/N_k}$ 형태로 나타나는가" 의 통계적 토대 (UCB · LinUCB · UCRL2 · LSVI-UCB 의 모든 변주가 그 일반화), 후자는 "왜 sample complexity 가 polynomial 인가" 의 동역학적 정당화 (R-MAX · E³ 의 simulation lemma 가 그 핵심) 를 다룹니다. 이 두 축을 완전히 이해한 후 Chapter 3 (Thompson) 과 Chapter 7 (BAI) 을 읽으면 modern RL theory 의 full landscape 가 그려집니다.

> 🟡 **이 레포의 성격**: 여기서 다루는 일부 주제 — **PSRL 의 frequentist regret bound (open)**, **LSVI-UCB 의 lower bound gap**, **non-tabular function approximation 의 minimax rate**, **adversarial RL 의 regret minimization** — 는 **현재 진행 중인 연구 영역** 입니다. 레포는 "정답" 이 아니라 **"고전 bandit theory 와 modern provably efficient RL 사이의 지도"** 를 제공합니다.

---

## 🚀 빠른 시작

각 챕터의 첫 문서부터 바로 학습을 시작하세요!

[![Ch1](https://img.shields.io/badge/🔹_Ch1-Bandit_기초-1565C0?style=for-the-badge)](./ch1-bandit-basics/01-stochastic-bandit-formulation.md)
[![Ch2](https://img.shields.io/badge/🔹_Ch2-UCB·Regret_증명-1565C0?style=for-the-badge)](./ch2-ucb/01-optimism-in-face-of-uncertainty.md)
[![Ch3](https://img.shields.io/badge/🔹_Ch3-Thompson_Sampling-1565C0?style=for-the-badge)](./ch3-thompson/01-thompson-sampling-algorithm.md)
[![Ch4](https://img.shields.io/badge/🔹_Ch4-Linear_Bandit-1565C0?style=for-the-badge)](./ch4-linear-bandit/01-contextual-bandit-framework.md)
[![Ch5](https://img.shields.io/badge/🔹_Ch5-PAC--MDP-1565C0?style=for-the-badge)](./ch5-pac-mdp/01-pac-mdp-framework.md)
[![Ch6](https://img.shields.io/badge/🔹_Ch6-MDP_Regret-1565C0?style=for-the-badge)](./ch6-mdp-regret/01-mdp-regret-definition.md)
[![Ch7](https://img.shields.io/badge/🔹_Ch7-BAI_·_Pure_Exploration-1565C0?style=for-the-badge)](./ch7-bai/01-pure-exploration-goal.md)

---

## 📚 전체 학습 지도

> 💡 각 챕터를 클릭하면 상세 문서 목록이 펼쳐집니다

<br/>

### 🔹 Chapter 1: Multi-armed Bandit 기초

> **핵심 질문:** $K$-armed stochastic bandit 의 수학적 정식화는 어떻게 이루어지는가? Regret $R_T = T\mu^* - \mathbb{E}[\sum_t \mu_{I_t}]$ 의 정의에서 왜 expectation 이 등장하고 왜 $\mu^*$ 와의 차이로 측정하는가? Pure exploration 과 pure exploitation 이 모두 linear regret 인 이유는? $\epsilon$-greedy 의 constant $\epsilon$ 와 decaying $\epsilon_t = O(1/t)$ 가 각각 어떤 regret 을 갖는가? Lai & Robbins (1985) 의 lower bound $\liminf R_T/\log T \geq \sum_k \Delta_k/D_{\text{KL}}(\nu_k\|\nu^*)$ 가 왜 algorithm optimality 의 평가 기준인가?

<details>
<summary><b>Bandit Formulation 부터 Lai-Robbins Lower Bound 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Stochastic Bandit Formulation](./ch1-bandit-basics/01-stochastic-bandit-formulation.md) | **모델**: $K$ arms, reward $X_{k,t} \sim \nu_k$ i.i.d., mean $\mu_k = \mathbb{E}[X_{k,t}]$, $\mu^* = \max_k \mu_k$, gap $\Delta_k = \mu^* - \mu_k$. **Regret**: $R_T = T\mu^* - \mathbb{E}[\sum_{t=1}^T X_{I_t, t}] = \sum_k \Delta_k\,\mathbb{E}[N_k(T)]$ — gap-decomposition 식 $\square$. Bernoulli · Gaussian · Subgaussian 의 표준 설정 |
| [02. Exploration-Exploitation Dilemma](./ch1-bandit-basics/02-exploration-exploitation-dilemma.md) | **두 극단의 실패**: Pure exploitation (greedy from $t=K+1$): 잘못 추정한 best arm 에 갇혀 $R_T = \Theta(T)$ linear regret. Pure exploration (uniform random): 모든 sub-optimal arm 을 $T/K$ 번 → $R_T = T\sum_k \Delta_k/K = \Theta(T)$. **두 사이의 균형** 이 sub-linear regret 의 본질 |
| [03. ε-greedy 와 그 한계](./ch1-bandit-basics/03-epsilon-greedy.md) | **알고리즘**: $\mathbb{P}(\text{random}) = \epsilon$, $\mathbb{P}(\text{greedy}) = 1 - \epsilon$. **정리 1** (Constant $\epsilon$): $R_T = \Theta(\epsilon T)$ — linear $\square$. **정리 2** (Decay $\epsilon_t = \min(1, cK/t)$): $R_T = O(K\log T/\Delta_{\min}^2)$ for $c \geq \max(1, 5/\Delta_{\min}^2)$ $\square$. tuning 의 어려움 (gap $\Delta_{\min}$ unknown) |
| [04. Lai-Robbins Lower Bound (1985)](./ch1-bandit-basics/04-lai-robbins-lower-bound.md) | **정리** (Asymptotic problem-dependent lower bound): consistent 알고리즘 $\pi$ 에 대해 $\liminf_{T \to \infty}\frac{\mathbb{E}_\pi[N_k(T)]}{\log T} \geq \frac{1}{D_{\text{KL}}(\nu_k\|\nu^*)}$ for sub-optimal $k$ $\square$. **증명 도구**: change-of-measure (Bretagnolle-Huber inequality). 모든 알고리즘이 $R_T \geq \Omega(\sum_k \Delta_k/D_{\text{KL}})\log T$ |
| [05. Minimax vs Problem-dependent Regret](./ch1-bandit-basics/05-minimax-vs-problem-dependent.md) | **Problem-dependent**: $R_T = O(\sum_k \log T/\Delta_k)$ — gap 이 작으면 더 어려움. **Minimax**: $\sup_\nu R_T = \Theta(\sqrt{KT\log T})$ for UCB1, $\Theta(\sqrt{KT})$ for MOSS. **lower bound** $\Omega(\sqrt{KT})$ — Auer 2002. 두 체제는 같은 알고리즘에서도 다른 bound, **practitioner 가 어느 쪽을 보는지가 알고리즘 선택 좌우** |

</details>

<br/>

### 🔹 Chapter 2: UCB 계열 알고리즘과 Regret 증명

> **핵심 질문:** Auer (2002) 의 UCB1 confidence width $\sqrt{2\log t/N_k(t)}$ 가 왜 정확히 그 형태로 도출되는가 — Hoeffding's inequality $\mathbb{P}(\|\hat\mu - \mu\| > \epsilon) \leq 2 e^{-2 N \epsilon^2}$ 의 직접 응용? Union bound 가 sub-optimal arm 의 $\mathbb{E}[N_k(T)]$ 을 어떻게 $O(\log T/\Delta_k^2)$ 로 통제하는가? Minimax regret $\tilde O(\sqrt{KT})$ 가 어떻게 problem-dependent bound 로부터 유도되는가? KL-UCB (Garivier 2011) 가 어떻게 Lai-Robbins lower bound 에 정확히 도달하고 (asymptotic optimal), MOSS (Audibert 2010) 가 어떻게 minimax 의 $\sqrt{\log T}$ factor 마저 제거하는가?

<details>
<summary><b>OFU 부터 MOSS 까지 (6개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Optimism in the Face of Uncertainty (OFU)](./ch2-ucb/01-optimism-in-face-of-uncertainty.md) | **원리**: 불확실성이 큰 arm 에 optimistic value 부여 → 잘못된 optimism 은 sample 늘면 빠르게 해소 → 자동 exploration. **공통 패턴**: $\hat\mu_k + \text{bonus}(\text{확신도})$, bonus 는 concentration inequality 로 정당화. UCB · R-MAX · OFUL · UCRL2 · LSVI-UCB 의 통일 framework |
| [02. UCB1 알고리즘 (Auer 2002)](./ch2-ucb/02-ucb1-algorithm.md) | **알고리즘**: $\text{UCB}_k(t) = \hat\mu_k(t) + \sqrt{2\log t / N_k(t)}$, play $I_t = \arg\max_k \text{UCB}_k(t)$. **Confidence width 의 Hoeffding 유도**: $\delta = 2/t^4$ 로 set 하면 $\sqrt{\log(1/\delta)/(2 N_k)} = \sqrt{2\log t/N_k}$. **Anytime** algorithm — $T$ 사전 지식 불필요 |
| [03. UCB1 의 Hoeffding 기반 Regret 증명](./ch2-ucb/03-ucb1-regret-proof.md) | **정리** (Auer 2002): $R_T \leq \sum_{k:\Delta_k > 0}\frac{8\log T}{\Delta_k} + (1 + \pi^2/3)\sum_k \Delta_k$ $\square$. **증명**: $\{\hat\mu_k + \sqrt{2\log T/N_k} \geq \mu^*\}$ 가 (a) UCB violates $\mu^*$ OR (b) UCB violates $\mu_k$ OR (c) $N_k(T) \leq 8\log T/\Delta_k^2$ 의 union. (a)(b) 는 Hoeffding + union bound, (c) 는 deterministic bound |
| [04. Minimax Regret O(√(KT log T))](./ch2-ucb/04-minimax-regret.md) | **정리**: $\sup_\nu R_T \leq O(\sqrt{KT \log T})$ for UCB1 $\square$. **증명**: gap $\Delta_k$ 별 split — small gap ($\Delta_k \leq \sqrt{K\log T/T}$) 합 vs large gap 합. **Lower bound**: $\Omega(\sqrt{KT})$ (Auer 2002) — adversarial Bernoulli construction. UCB1 은 $\sqrt{\log T}$ factor 차이 — near-optimal |
| [05. KL-UCB — Problem-dependent Optimal](./ch2-ucb/05-kl-ucb.md) | **정리** (Garivier & Cappé 2011): KL-UCB 의 confidence $\text{UCB}_k = \sup\{q : N_k\,d(\hat\mu_k, q) \leq \log t + c\log\log t\}$ ($d$ = KL). **Regret**: $R_T \leq \sum_k \frac{\Delta_k}{D_{\text{KL}}(\nu_k\|\nu^*)}\log T + O(\log\log T)$ — Lai-Robbins lower bound 정확히 달성 $\square$. Bernoulli·Gaussian 등에서 |
| [06. UCB-V · MOSS — Variance-aware · Minimax Optimal](./ch2-ucb/06-ucb-v-moss.md) | **UCB-V (Audibert 2009)**: confidence 에 estimated variance $\hat V_k$ 사용 → low-variance arm 더 적게 explore. **MOSS (Audibert & Bubeck 2010)**: $\sqrt{\log(T/(K N_k))^+ / N_k}$ 로 minimax regret $O(\sqrt{KT})$ — $\sqrt{\log T}$ factor 제거 $\square$. **Lower bound exact match**, modern bandit 의 milestone |

</details>

<br/>

### 🔹 Chapter 3: Thompson Sampling 과 Bayesian Bandits

> **핵심 질문:** Thompson (1933) 이 90년 전에 제안한 posterior sampling 알고리즘이 왜 modern bandit 에서 UCB 보다 자주 우수한가? Beta-Bernoulli conjugate 가 어떻게 단 두 줄 (Beta($\alpha+s$, $\beta+f$) update + np.random.beta) 로 구현 가능하면서도 problem-dependent optimal 인가? Agrawal & Goyal (2012) 의 frequentist regret bound $O(\log T/\Delta)$ 가 어떻게 도출되는가 — TS 의 randomization 이 자동 exploration 임을 보이는 증명 흐름은? Russo & Van Roy (2014) 의 information ratio $\Gamma_T$ 가 왜 Bayesian regret 의 자연스러운 통합 framework 인가? IDS (Russo 2018) 가 TS 를 어떻게 일반화하는가?

<details>
<summary><b>TS Algorithm 부터 IDS 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Thompson Sampling 알고리즘](./ch3-thompson/01-thompson-sampling-algorithm.md) | **알고리즘**: 각 arm 의 posterior $p_t(\mu_k)$ 유지. Step 1: sample $\tilde\mu_k \sim p_t(\mu_k)$. Step 2: play $I_t = \arg\max_k \tilde\mu_k$. Step 3: posterior update. **Probability matching**: $\mathbb{P}_\pi(\text{play } k) = \mathbb{P}(\mu_k = \mu^*\mid \text{data})$ $\square$ — 자동 calibrated exploration. UCB 와의 본질적 차이 (deterministic vs randomized) |
| [02. Beta-Bernoulli Conjugate Implementation](./ch3-thompson/02-beta-bernoulli-conjugate.md) | **Conjugacy**: Beta prior + Bernoulli likelihood → Beta posterior. **Update**: $(\alpha_k, \beta_k) \leftarrow (\alpha_k + r_t \cdot 1\{I_t = k\},\, \beta_k + (1-r_t)\cdot 1\{I_t = k\})$. **3-line implementation**: `α, β = np.ones(K), np.ones(K); k = np.argmax(np.random.beta(α, β)); α[k] += r else β[k] += 1-r`. Thompson 1933 원 논문 재구성 |
| [03. Regret Analysis of TS (Agrawal & Goyal 2012)](./ch3-thompson/03-ts-regret-analysis.md) | **정리** (Agrawal & Goyal 2012): Bernoulli bandit 에서 TS 의 frequentist regret $R_T \leq O(\sum_k \log T/\Delta_k^2)$ $\square$. **Kaufmann et al. 2012**: TS 가 Lai-Robbins lower bound 도달 (asymptotic optimal). **증명 도구**: posterior anti-concentration + Beta tail bound. UCB 와 동일 order, 실전 상수 더 좋음 |
| [04. Bayesian Regret (Russo & Van Roy 2014)](./ch3-thompson/04-bayesian-regret.md) | **정의**: Bayesian regret $\mathbb{E}_{\theta^* \sim P_0}[R_T] = \mathbb{E}\!\big[\sum_t (\mu^*(\theta^*) - \mu_{I_t}(\theta^*))\big]$. **정리**: TS 의 Bayesian regret $\leq \sqrt{(1/2)\,T\,\Gamma_T \log K}$ where $\Gamma_T$ = information ratio $= \mathbb{E}[r_t]^2/I_t(A^*; (I_t, X_t))$ $\square$. **Information-theoretic** 통합 — regret = sqrt(info × log K) |
| [05. Information Directed Sampling (IDS)](./ch3-thompson/05-information-directed-sampling.md) | **목적**: TS 가 information ratio $\Gamma$ 를 implicit 하게 통제 → IDS 는 **explicit** $\arg\min_\pi \Gamma_t(\pi)$. **알고리즘**: 매 step distribution $\pi^*_t = \arg\min \mathbb{E}_\pi[r_t]^2/I_t(A^*;(I_t, X_t))$ 계산. **Russo & Van Roy 2018**: TS 가 sub-optimal 인 instance (e.g., information 이 비대칭) 에서 IDS 우수. Modern Bayesian bandit 의 기준점 |

</details>

<br/>

### 🔹 Chapter 4: Contextual and Linear Bandits

> **핵심 질문:** Contextual bandit 의 context $x_t$ 가 어떻게 i.i.d. 가정을 깨지 않으면서 (adversarial vs stochastic) personalization 을 가능하게 하는가? Linear bandit 의 $\mu(x, a) = \langle\phi(x, a), \theta^*\rangle$ 가정이 왜 high-dimensional action space 의 generalization 을 가능하게 하는가? OFUL / LinUCB (Abbasi-Yadkori 2011, Li 2010) 의 confidence ellipsoid $\{\theta:\,\|\theta - \hat\theta_t\|_{V_t} \leq \beta_t\}$ 가 왜 Hoeffding 의 단순 union bound 가 아니라 self-normalized martingale concentration 으로 도출되는가? **Elliptical potential lemma** 가 어떻게 $\sum_t \|\phi_t\|^2_{V_{t-1}^{-1}} \leq O(d\log T)$ 를 보장해 $\tilde O(d\sqrt T)$ regret 을 만드는가? GP-UCB (Srinivas 2010) 의 information gain $\gamma_T$ 가 왜 kernelized linear bandit 의 자연스러운 차원 척도인가?

<details>
<summary><b>Contextual Framework 부터 GP-UCB 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Contextual Bandit Framework](./ch4-linear-bandit/01-contextual-bandit-framework.md) | **모델**: 매 step $t$ context $x_t \in \mathcal{X}$ 관측 (i.i.d. or adversarial), arm $a_t$ 선택, reward $r_t = f(x_t, a_t) + \eta_t$. Mean function $\mu(x, a) = \mathbb{E}[r\|x, a]$. **응용**: 개인화 추천 (Yahoo!, Netflix), clinical trial, online ad. **Regret**: $R_T = \sum_t (\mu(x_t, a^*(x_t)) - \mu(x_t, a_t))$ — context 별 best arm |
| [02. Linear Bandit 모델](./ch4-linear-bandit/02-linear-bandit-model.md) | **가정**: $\mu(x, a) = \langle\phi(x, a), \theta^*\rangle$, $\phi: \mathcal{X}\times\mathcal{A} \to \mathbb{R}^d$ known feature, $\theta^* \in \mathbb{R}^d$ unknown. **이점**: $\|\mathcal{A}\|$ 무한도 가능 (행동 공간이 vector space). **MAB 와의 관계**: MAB = $K$-arm linear with $\phi(k) = e_k$, $d = K$. Sample efficient via shared parameter |
| [03. OFUL / LinUCB (Abbasi-Yadkori 2011, Li 2010)](./ch4-linear-bandit/03-oful-linucb.md) | **Estimator**: ridge regression $\hat\theta_t = V_t^{-1}\sum_{s=1}^{t-1}\phi_s r_s$, $V_t = \lambda I + \sum_{s=1}^{t-1}\phi_s\phi_s^\top$. **Confidence ellipsoid**: $\|\hat\theta_t - \theta^*\|_{V_t} \leq \beta_t = R\sqrt{d\log\frac{1+T/\lambda}{\delta}} + \sqrt\lambda\,S$ w.p. $1-\delta$ (self-normalized martingale, Abbasi 2011) $\square$. **UCB**: $\hat\theta_t^\top \phi + \beta_t \|\phi\|_{V_t^{-1}}$ |
| [04. Regret Bound — O(d√(T log T))](./ch4-linear-bandit/04-linear-bandit-regret.md) | **정리** (Abbasi-Yadkori 2011): OFUL regret $R_T \leq \tilde O(d\sqrt T)$ $\square$. **핵심 도구 — Elliptical potential lemma**: $\sum_{t=1}^T \min(1, \|\phi_t\|^2_{V_{t-1}^{-1}}) \leq 2\log\det(V_T)/\det(V_0) \leq 2 d\log(1 + T\,L^2/(d\lambda))$ $\square$. Cauchy-Schwarz: $R_T \leq \beta_T\sum\|\phi_t\|_{V_{t-1}^{-1}} \leq \beta_T\sqrt{T\cdot 2d\log T} = \tilde O(d\sqrt T)$ |
| [05. Gaussian Process Bandit (Srinivas 2010)](./ch4-linear-bandit/05-gp-ucb.md) | **GP-UCB**: $\mu_t(x) + \beta_t \sigma_t(x)$, GP posterior $\mu_t, \sigma_t$ 사용 → kernelized linear bandit. **Information gain**: $\gamma_T = \max_{|S| \leq T}\frac{1}{2}\log\det(I + \sigma^{-2}K_S)$ — feature map 대체. **Regret**: $R_T \leq \tilde O(\sqrt{T\gamma_T})$ $\square$. RBF kernel: $\gamma_T = O((\log T)^{d+1})$, polynomial: $O(d\log T)$. Kernel Methods 레포 연결 |

</details>

<br/>

### 🔹 Chapter 5: PAC-MDP 와 Sample Complexity

> **핵심 질문:** PAC-MDP framework (Kakade 2003) 의 $(\epsilon, \delta)$-PAC 가 어떻게 RL 의 sample complexity 를 정확히 정량화하는가 — bandit 의 regret 과 어떻게 다른가? R-MAX (Brafman & Tennenholtz 2002) 의 **모든 unknown $(s, a)$ 의 reward 를 $R_{\max}$ 로 가정** 하는 optimism 이 어떻게 자동 exploration 을 만드는가? $m$ visit threshold (state-action 이 known 이 되려면 $m$ 번 방문) 가 sample complexity 를 어떻게 결정하는가? **Simulation lemma** $\|V^\pi_{\hat M} - V^\pi_M\|_\infty \leq \frac{R_{\max}}{(1-\gamma)^2}\|\hat P - P\|_1$ 가 왜 R-MAX 증명의 핵심 도구인가? E³ (Kearns & Singh 2002) 가 어떻게 R-MAX 의 전신이고, 두 알고리즘의 차이는?

<details>
<summary><b>PAC-MDP Framework 부터 Lower Bound 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. PAC-MDP Framework (Kakade 2003)](./ch5-pac-mdp/01-pac-mdp-framework.md) | **정의**: 알고리즘 $\mathcal{A}$ 가 $(\epsilon, \delta)$-PAC 이면, 모든 MDP $M$ 에서 $\mathbb{P}(V^{\pi_t}(s_t) \geq V^*(s_t) - \epsilon\,\,\forall t \notin \mathcal{B}) \geq 1 - \delta$ 이고 $\|\mathcal{B}\| \leq \zeta(\epsilon, \delta, M)$ (sample complexity). **Polynomial PAC-MDP**: $\zeta = \text{poly}(\|S\|, \|A\|, 1/(1-\gamma), 1/\epsilon, 1/\delta)$. Bandit regret 과의 차이: regret = cumulative loss, PAC = identifying $\epsilon$-optimal |
| [02. R-MAX 알고리즘 (Brafman & Tennenholtz 2002)](./ch5-pac-mdp/02-rmax-algorithm.md) | **알고리즘**: empirical MDP $\hat M$ 유지. Unknown $(s, a)$ ($N(s, a) < m$) → $\hat r(s, a) = R_{\max}$, $\hat P(\cdot\|s, a) = \delta_{s_*}$ (absorbing self-loop with max reward). Known: empirical estimate. **Optimism**: $\hat V^* \geq V^*$. Compute optimal policy on $\hat M$, execute, update counts. **$m$ 의 선택** = sample complexity 결정 |
| [03. R-MAX Sample Complexity 증명](./ch5-pac-mdp/03-rmax-sample-complexity-proof.md) | **정리** (Brafman & Tennenholtz 2002, Kakade 2003): R-MAX 는 $\tilde O\!\big(\frac{\|S\|^2 \|A\|}{\epsilon^3 (1-\gamma)^6}\big)$ samples 로 $(\epsilon, \delta)$-PAC $\square$. **증명 도구**: ① **Simulation lemma**: $\|V^\pi_{\hat M} - V^\pi_M\|_\infty \leq \frac{R_{\max}}{(1-\gamma)^2}\|\hat P - P\|_1$ + Hoeffding 으로 $\|\hat P - P\|_1 \leq O(\sqrt{\|S\|/m})$ $\square$. ② **Implicit explore-exploit**: optimism 이 known set 확장 강제 |
| [04. E³ — Explicit Explore or Exploit (Kearns & Singh 2002)](./ch5-pac-mdp/04-e3-algorithm.md) | **알고리즘**: known/unknown 구분 명시적. Known set 에서 (a) optimal policy 가 충분히 좋으면 exploit, (b) 아니면 explore 로 unknown 도달. **"Balanced wandering"**: unknown 에서 가장 적게 방문한 action. R-MAX 의 전신 — implicit (R-MAX) vs explicit (E³) optimism. **Sample complexity**: $\tilde O\!\big(\frac{\|S\|^4 \|A\|}{\epsilon^3 (1-\gamma)^8}\big)$ — R-MAX 보다 약함 |
| [05. Lower Bound on Sample Complexity](./ch5-pac-mdp/05-pac-mdp-lower-bound.md) | **정리** (Kakade 2003, Strehl & Littman 2008): 모든 PAC-MDP 알고리즘은 $\Omega\!\big(\frac{\|S\|\|A\|}{\epsilon^2(1-\gamma)^3}\log\frac{1}{\delta}\big)$ samples 필요 $\square$. **증명**: bandit-like reduction — $\|S\|\|A\|$ 개 independent Bernoulli arm 으로 환원, Lai-Robbins style. R-MAX 와 lower bound 의 polynomial gap 은 modern PAC-MDP 의 기본 격차 |

</details>

<br/>

### 🔹 Chapter 6: Regret Minimization for MDPs

> **핵심 질문:** Episodic MDP 의 regret $R_T = T \cdot V^* - \sum_t V^{\pi_t}$ 가 어떻게 bandit 의 cumulative regret 을 일반화하는가? UCRL2 (Jaksch 2010) 의 **extended value iteration** 이 어떻게 confidence set $\mathcal{M}_t$ 위의 optimism 을 구현하는가? Diameter $D$ 가 왜 regret bound 의 자연스러운 horizon 척도인가 — discount factor $\gamma$ 와의 관계? PSRL (Osband 2013) 의 Bayesian regret $\tilde O(\sqrt{|S||A| T})$ 가 왜 UCRL2 의 frequentist bound 보다 $\sqrt{D|S|}$ 좋고, frequentist regret bound 가 왜 open problem 인가? LSVI-UCB (Jin 2020) 의 linear MDP 가정 $P(s'|s, a) = \langle\phi(s, a), \mu(s')\rangle$ 가 왜 modern RL theory 의 milestone 인가?

<details>
<summary><b>MDP Regret 부터 LSVI-UCB 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Regret Definition for MDPs](./ch6-mdp-regret/01-mdp-regret-definition.md) | **정의** (Episodic): $T$ episodes of length $H$, $R_T = T \cdot V^*(s_1) - \sum_{t=1}^T \sum_{h=1}^H r_{t, h}$. **Average reward**: $R_T = T\rho^* - \sum_{t=1}^T r_t$ where $\rho^*$ is optimal gain. **Diameter** $D = \max_{s, s'}\min_\pi \mathbb{E}[\tau(s \to s')]$ — communicating MDP horizon scale. Bandit ($\|S\| = 1$, $H = 1$) 의 일반화 |
| [02. UCRL2 (Jaksch 2010)](./ch6-mdp-regret/02-ucrl2.md) | **알고리즘**: confidence set $\mathcal{M}_t = \{M':\,\|\hat P - P'\|_1 \leq c\sqrt{\log/N},\,\|\hat r - r'\|\leq c\sqrt{\log/N}\}$. **Extended Value Iteration**: $\max_{\tilde M \in \mathcal{M}_t}\max_\pi V^\pi_{\tilde M}$ — optimism over both model and policy. Episode 단위 update. **Regret**: $R_T \leq \tilde O(D\,\|S\|\sqrt{\|A\|\,T})$ $\square$. **Lower bound**: $\Omega(\sqrt{D\|S\|\|A\| T})$ |
| [03. PSRL — Posterior Sampling for RL (Osband 2013)](./ch6-mdp-regret/03-psrl.md) | **알고리즘**: episode 시작에서 MDP $\tilde M_t \sim \text{posterior}(P, r\mid \text{data})$ sample, $\tilde M_t$ 의 optimal policy 실행. **Bayesian regret**: $\mathbb{E}[R_T] \leq \tilde O(H\sqrt{\|S\|\|A\| T})$ $\square$ — UCRL2 보다 $\sqrt{D\|S\|}$ 좋음. **Empirical**: 자주 우수. **Frequentist regret bound** 은 여전히 open (Osband 2017 의 부분적 해결) |
| [04. LSVI-UCB for Linear MDP (Jin 2020)](./ch6-mdp-regret/04-lsvi-ucb.md) | **Linear MDP 가정**: $P(s'\|s, a) = \langle\phi(s, a), \mu(s')\rangle$, $r(s, a) = \langle\phi(s, a), \theta\rangle$. **알고리즘**: backward induction $h = H, \ldots, 1$. weighted least squares $\hat w_h = \Lambda_h^{-1}\sum_\tau \phi_\tau(r_\tau + \max_{a'}Q_{h+1}(s_\tau', a'))$, **bonus** $\beta\|\phi\|_{\Lambda_h^{-1}}$. **Regret**: $\tilde O(\sqrt{d^3 H^3 T})$ $\square$ — finite-state ($d = \|S\|\|A\|$) generalize, **function approximation 시대 RL theory milestone** |

</details>

<br/>

### 🔹 Chapter 7: Best Arm Identification 과 Pure Exploration

> **핵심 질문:** Cumulative regret 과 best arm identification 의 본질적 차이는 무엇인가 — 한 metric 의 optimal 이 다른 metric 의 optimal 이 **아닌** 이유는? Successive Elimination (Even-Dar 2002) 의 round-based 구조가 왜 $(\epsilon, \delta)$-PAC sample complexity $O((K/\epsilon^2)\log(K/\delta))$ 를 정확히 도출하는가? Fixed-budget vs Fixed-confidence BAI 의 lower bound 가 어떻게 서로 다른가 — Kaufmann (2016) 의 KL-기반 instance-dependent bound? LUCB (Kalyanakrishnan 2012) 의 top-two confidence comparison 이 왜 efficient 한가? Top-two TS (Russo 2020) 가 어떻게 BAI 를 위한 TS 의 자연스러운 변형인가?

<details>
<summary><b>Pure Exploration 부터 Top-two TS 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Pure Exploration 의 목표](./ch7-bai/01-pure-exploration-goal.md) | **목표 분리**: cumulative regret 은 $T$ 동안의 **mistake** 패널티, BAI 는 stopping 시 식별 정확도. **Best Arm Identification**: $\hat k_T = \arg\max_k \hat\mu_k(T)$, $\mathbb{P}(\hat k_T = k^*) \geq 1 - \delta$. **세 framework 비교**: (Regret · PAC · BAI) — 같은 알고리즘이 한 metric optimal 이어도 다른 metric sub-optimal 가능 (e.g., UCB1 은 regret optimal, BAI sub-optimal) |
| [02. Successive Elimination (Even-Dar 2002)](./ch7-bai/02-successive-elimination.md) | **알고리즘**: round 별로 모든 active arm 1번씩 pull. Round 후 $\hat\mu_k + \text{conf}_k < \max_{k'}(\hat\mu_{k'} - \text{conf}_{k'})$ 인 arm 제거. **정리** ($(\epsilon, \delta)$-PAC): sample complexity $O((K/\epsilon^2)\log(K/\delta))$ $\square$. **증명**: Hoeffding 으로 confidence 가 모든 round 에서 hold w.p. $\geq 1 - \delta$, sub-optimal arm 의 expected pull 횟수 $\leq O((1/\Delta_k^2)\log(K/\delta))$ |
| [03. Fixed-Budget vs Fixed-Confidence BAI](./ch7-bai/03-fixed-budget-vs-fixed-confidence.md) | **Fixed-confidence**: error prob $\delta$ 보장하며 stop, sample 수 $\tau$ 최소화 (random). **Fixed-budget**: $T$ sample 미리 주어짐, error prob 최소화. **Lower bound** (Kaufmann 2016): instance-dependent KL bound $\tau^* = \log(1/\delta)/\inf_q D_{\text{KL}}(\nu\|q)$ where infimum is over alternative instances. 두 setting 의 lower bound 가 다름 — Best-of-both 은 일반적으로 불가능 |
| [04. LUCB · Top-two TS](./ch7-bai/04-lucb-top-two.md) | **LUCB (Kalyanakrishnan 2012)**: 두 candidate $\hat k = \arg\max\hat\mu$, $\tilde k = \arg\max_{k\neq\hat k} \text{UCB}_k$ 둘 다 sample → 가장 빠르게 separated. **Top-two TS (Russo 2020)**: TS sample 두 개 ($I_1, I_2$) 중 하나를 random 선택 → BAI 용 TS 변형. **정리**: instance-optimal sample complexity 도달 $\square$. Modern adaptive sampling 의 표준 |

</details>

---

> 🆕 **2026-04 최신 업데이트**: Ch1-04 의 Lai-Robbins lower bound 증명에 Bretagnolle-Huber inequality 를 명시적으로 분리, Ch2-03 의 UCB1 regret 증명에 Hoeffding + union bound 의 step 별 도식 추가, Ch3-04 의 information ratio $\Gamma_T$ 정의에 conditional mutual information 의 기하학적 해석 보강, Ch4-04 의 elliptical potential lemma 증명에 $\det(V_T)$ telescoping 단계별 분해, Ch5-03 의 simulation lemma 증명에 Bellman residual 분해 명시적 추가, Ch6-04 의 LSVI-UCB regret 분해에 weighted least squares 의 self-normalized concentration 보강, Ch7-04 의 LUCB stopping rule 에 anytime confidence 명시 — **11-섹션 문서 골격이 전체 34개 문서에서 일관**됩니다.

## 🏆 핵심 정리 인덱스

이 레포에서 **완전한 증명** 또는 **원 논문 실험 재현** 을 제공하는 대표 결과 모음입니다. 각 챕터 문서에서 $\square$ 로 종결되는 엄밀한 증명 또는 `results/` 하의 regret curve·plot 을 확인할 수 있습니다.

| 정리·결과 | 서술 | 출처 문서 |
|----------|------|----------|
| **Regret Gap-Decomposition** | $R_T = \sum_k \Delta_k\,\mathbb{E}[N_k(T)]$ — 모든 regret 분석의 출발점 | [Ch1-01](./ch1-bandit-basics/01-stochastic-bandit-formulation.md) |
| **Linear Regret of Pure Strategies** | Pure exploitation·exploration 모두 $\Theta(T)$ | [Ch1-02](./ch1-bandit-basics/02-exploration-exploitation-dilemma.md) |
| **ε-greedy Decay Regret** | $\epsilon_t = \min(1, cK/t)$ → $R_T = O(K\log T/\Delta_{\min}^2)$ | [Ch1-03](./ch1-bandit-basics/03-epsilon-greedy.md) |
| **Lai-Robbins Lower Bound (1985)** | $\liminf_T \mathbb{E}[N_k(T)]/\log T \geq 1/D_{\text{KL}}(\nu_k\|\nu^*)$ | [Ch1-04](./ch1-bandit-basics/04-lai-robbins-lower-bound.md) |
| **UCB1 Regret (Auer 2002)** | $R_T \leq \sum_k 8\log T/\Delta_k + (1+\pi^2/3)\sum_k\Delta_k$ — Hoeffding+union | [Ch2-03](./ch2-ucb/03-ucb1-regret-proof.md) |
| **UCB1 Minimax Regret** | $\sup_\nu R_T = \tilde O(\sqrt{KT})$ — lower bound 와 $\sqrt{\log T}$ gap | [Ch2-04](./ch2-ucb/04-minimax-regret.md) |
| **KL-UCB Lai-Robbins Tight** | $R_T = \sum_k(\Delta_k/D_{\text{KL}})\log T + O(\log\log T)$ | [Ch2-05](./ch2-ucb/05-kl-ucb.md) |
| **MOSS Minimax Optimal** | $R_T = O(\sqrt{KT})$ — $\sqrt{\log T}$ factor 제거 | [Ch2-06](./ch2-ucb/06-ucb-v-moss.md) |
| **TS Frequentist Regret (Agrawal 2012)** | Bernoulli TS: $R_T \leq O(\sum_k \log T/\Delta_k^2)$, asymptotic Lai-Robbins | [Ch3-03](./ch3-thompson/03-ts-regret-analysis.md) |
| **Bayesian Regret of TS (Russo 2014)** | $\mathbb{E}[R_T] \leq \sqrt{T\Gamma_T \log K /2}$ — info ratio | [Ch3-04](./ch3-thompson/04-bayesian-regret.md) |
| **OFUL Confidence Ellipsoid** | $\|\hat\theta_t - \theta^*\|_{V_t} \leq \beta_t$ via self-normalized martingale | [Ch4-03](./ch4-linear-bandit/03-oful-linucb.md) |
| **Elliptical Potential Lemma** | $\sum_t \|\phi_t\|^2_{V_{t-1}^{-1}} \leq 2 d\log(1 + T/(d\lambda))$ | [Ch4-04](./ch4-linear-bandit/04-linear-bandit-regret.md) |
| **OFUL Regret** | $R_T \leq \tilde O(d\sqrt T)$ — Cauchy-Schwarz × elliptical potential | [Ch4-04](./ch4-linear-bandit/04-linear-bandit-regret.md) |
| **GP-UCB Regret (Srinivas 2010)** | $R_T \leq \tilde O(\sqrt{T\gamma_T})$ — info gain $\gamma_T$ | [Ch4-05](./ch4-linear-bandit/05-gp-ucb.md) |
| **Simulation Lemma** | $\|V^\pi_{\hat M} - V^\pi_M\|_\infty \leq R_{\max}/(1-\gamma)^2\,\|\hat P - P\|_1$ | [Ch5-03](./ch5-pac-mdp/03-rmax-sample-complexity-proof.md) |
| **R-MAX PAC Sample Complexity** | $\tilde O(\|S\|^2\|A\|/(\epsilon^3 (1-\gamma)^6))$ samples | [Ch5-03](./ch5-pac-mdp/03-rmax-sample-complexity-proof.md) |
| **PAC-MDP Lower Bound** | $\Omega(\|S\|\|A\|/(\epsilon^2(1-\gamma)^3)\log(1/\delta))$ | [Ch5-05](./ch5-pac-mdp/05-pac-mdp-lower-bound.md) |
| **UCRL2 Regret (Jaksch 2010)** | $R_T \leq \tilde O(D\|S\|\sqrt{\|A\|T})$ — extended VI optimism | [Ch6-02](./ch6-mdp-regret/02-ucrl2.md) |
| **PSRL Bayesian Regret (Osband 2013)** | $\mathbb{E}[R_T] \leq \tilde O(H\sqrt{\|S\|\|A\|T})$ | [Ch6-03](./ch6-mdp-regret/03-psrl.md) |
| **LSVI-UCB Regret (Jin 2020)** | $\tilde O(\sqrt{d^3 H^3 T})$ — linear MDP, modern milestone | [Ch6-04](./ch6-mdp-regret/04-lsvi-ucb.md) |
| **Successive Elimination PAC** | $O((K/\epsilon^2)\log(K/\delta))$ samples for $(\epsilon,\delta)$-PAC | [Ch7-02](./ch7-bai/02-successive-elimination.md) |
| **BAI Lower Bound (Kaufmann 2016)** | $\tau^* \geq \log(1/\delta)/\inf_q D_{\text{KL}}(\nu\|q)$ | [Ch7-03](./ch7-bai/03-fixed-budget-vs-fixed-confidence.md) |

> 💡 **챕터별 문서·정리/정의 수** (실측 — 16,200줄 코드 / 평균 477줄/문서):
>
> | 챕터 | 문서 수 | 정리·정의 | $\square$ 증명 | 줄 수 |
> |------|---------|------------|---------------|--------|
> | Ch1 Bandit 기초 | 5 | 28 | 21 | 2184 |
> | Ch2 UCB · Regret 증명 | 6 | 28 | 22 | 3139 |
> | Ch3 Thompson Sampling | 5 | 27 | 17 | 2289 |
> | Ch4 Linear Bandit | 5 | 27 | 13 | 2232 |
> | Ch5 PAC-MDP | 5 | 27 | 23 | 2244 |
> | Ch6 MDP Regret | 4 | 27 | 16 | 2106 |
> | Ch7 BAI | 4 | 24 |  8 | 2014 |
> | **합계** | **34** | **188** | **120** | **16,208** |
>
> 추가로 **102 연습문제** (34 × 3 — 기초/심화/논문 비평, 모두 `<details>` 해설 포함) + **136 NumPy/SciPy/Matplotlib 실험** (34 × 4 — `### 실험 N` 형식, regret curve · confidence interval · GP-UCB · R-MAX · UCRL2 등 시각화).
>
> Ch6, Ch7 은 **4 문서** 로 구성 — MDP regret 의 핵심 알고리즘 (UCRL2 · PSRL · LSVI-UCB) 과 BAI 의 핵심 (Successive Elimination · LUCB · Top-two) 에 집중. Ch2 는 UCB 계열의 **6 문서** (UCB1 · KL-UCB · MOSS · UCB-V) 깊이 있게.

---

## 💻 실험 환경

모든 챕터의 실험은 아래 환경에서 재현 가능합니다 (PyTorch · GPU 불필요 — 순수 NumPy/SciPy 기반).

```bash
# requirements.txt
numpy==1.26.0
scipy==1.11.0
matplotlib==3.8.0
seaborn==0.13.0
tqdm==4.66.0
jupyter==1.0.0
# 선택 사항
ipython==8.18.0
pandas==2.1.0      # 결과 표 정리
```

```bash
# 환경 설치 (CPU only, 1분 내)
pip install numpy==1.26.0 scipy==1.11.0 matplotlib==3.8.0 seaborn==0.13.0 \
            tqdm==4.66.0 pandas==2.1.0 jupyter==1.0.0

# 실험 노트북 실행
jupyter notebook
```

```python
# 대표 실험 ① — 10-armed Bernoulli 에서 UCB1 · TS · ε-greedy regret 비교 (Ch2-03, Ch3-03)
import numpy as np
import matplotlib.pyplot as plt

class BernoulliBandit:
    def __init__(self, probs):
        self.probs = np.array(probs)
        self.K     = len(probs)
        self.best  = self.probs.max()
    def pull(self, k):
        return float(np.random.rand() < self.probs[k])

# ── UCB1 (Auer 2002): UCB_k = μ̂_k + √(2 log t / N_k)
def run_ucb1(bandit, T):
    K, counts, means = bandit.K, np.zeros(bandit.K), np.zeros(bandit.K)
    regrets, cum = [], 0.0
    for t in range(1, T+1):
        if t <= K: k = t - 1
        else:
            ucb = means + np.sqrt(2 * np.log(t) / counts)
            k   = int(np.argmax(ucb))
        r = bandit.pull(k)
        counts[k] += 1
        means[k]  += (r - means[k]) / counts[k]
        cum       += bandit.best - bandit.probs[k]
        regrets.append(cum)
    return regrets

# ── Thompson Sampling (Beta-Bernoulli)
def run_thompson(bandit, T):
    K = bandit.K
    α, β = np.ones(K), np.ones(K)
    regrets, cum = [], 0.0
    for t in range(1, T+1):
        samples = np.random.beta(α, β)
        k       = int(np.argmax(samples))
        r       = bandit.pull(k)
        if r > 0.5: α[k] += 1
        else:       β[k] += 1
        cum    += bandit.best - bandit.probs[k]
        regrets.append(cum)
    return regrets

# ── ε-greedy
def run_eps_greedy(bandit, T, eps_fn):
    K, counts, means = bandit.K, np.zeros(bandit.K), np.zeros(bandit.K)
    regrets, cum = [], 0.0
    for t in range(1, T+1):
        if np.random.rand() < eps_fn(t):
            k = np.random.randint(K)
        else:
            k = int(np.argmax(means))
        r = bandit.pull(k)
        counts[k] += 1
        means[k]  += (r - means[k]) / counts[k]
        cum       += bandit.best - bandit.probs[k]
        regrets.append(cum)
    return regrets

bandit  = BernoulliBandit([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8])
T       = 10_000
n_trials = 50

def avg_regret(fn):
    runs = np.array([fn(bandit, T) for _ in range(n_trials)])
    return runs.mean(axis=0), runs.std(axis=0)

ucb_m, _      = avg_regret(run_ucb1)
ts_m, _       = avg_regret(run_thompson)
eg_m, _       = avg_regret(lambda b, t: run_eps_greedy(b, t, lambda s: 0.1))
eg_dec_m, _   = avg_regret(lambda b, t: run_eps_greedy(b, t, lambda s: min(1, 10/s)))

t_axis = np.arange(1, T+1)
plt.figure(figsize=(10, 6))
plt.plot(t_axis, ucb_m,     label='UCB1')
plt.plot(t_axis, ts_m,      label='Thompson Sampling')
plt.plot(t_axis, eg_m,      label='ε-greedy (ε=0.1)')
plt.plot(t_axis, eg_dec_m,  label='ε-greedy (ε_t=10/t)')

# Theoretical bound: UCB has O(log T) problem-dependent regret
c = sum(1.0/(bandit.best - p) for p in bandit.probs if p < bandit.best) * 8
plt.plot(t_axis, c * np.log(t_axis + 1), '--k', alpha=0.4, label='Theoretical O(log T)')
plt.xscale('log')
plt.xlabel('T (log scale)'); plt.ylabel('Cumulative Regret')
plt.title('10-armed Bernoulli: 50 trial avg')
plt.legend(); plt.grid(alpha=0.3); plt.show()

# ─────────────────────────────────────────────
# 대표 실험 ② — KL-UCB 가 Lai-Robbins lower bound 에 점근 (Ch2-05)
# 50 random Bernoulli instance × KL-UCB · UCB1 · lower bound 의 ratio
#
# 대표 실험 ③ — LinUCB 의 confidence ellipsoid 2D 시각화 (Ch4-03)
# d=2 linear bandit, time evolution of {θ : ‖θ - θ̂_t‖_V_t ≤ β_t}
#
# 대표 실험 ④ — R-MAX 의 known/unknown state map (Ch5-02)
# 5×5 GridWorld 에서 known set 의 시간 변화, sample complexity 실측
#
# 대표 실험 ⑤ — UCRL2 의 confidence MDP 와 extended VI (Ch6-02)
# RiverSwim·DeepSea 에서 UCRL2 vs PSRL regret 비교
```

---

## 📖 각 문서 구성 방식

모든 문서는 다음 **11-섹션 골격** 으로 작성됩니다.

| # | 섹션 | 내용 |
|:-:|------|------|
| 1 | 🎯 **핵심 질문** | 이 문서가 답하는 3~5개의 본질적 질문 |
| 2 | 🔍 **왜 이 ... 인가** | 해당 이론·알고리즘이 RL theory 의 어떤 핵심 문제를 푸는지 |
| 3 | 📐 **수학적 선행 조건** | SLT · Prob · Bayes · RL Foundations 레포의 어떤 정리를 전제하는지 |
| 4 | 📖 **직관적 이해** | Confidence interval · ellipsoid · optimism · simulation 등의 기하학적 직관 |
| 5 | ✏️ **엄밀한 정의** | Regret · UCB · posterior · ellipsoid · simulation lemma 등 |
| 6 | 🔬 **정리와 증명** | Hoeffding 기반 UCB regret · Lai-Robbins · simulation lemma · elliptical potential 등 |
| 7 | 💻 **NumPy / SciPy 구현 검증** | 4 가지 실험 (`### 실험 1` ~ `### 실험 4`) — toy bandit · Bernoulli · GridWorld · 시각화 |
| 8 | 🔗 **실전 응용** | A/B testing · 추천 시스템 · clinical trial · adaptive experiment |
| 9 | ⚖️ **가정과 한계** | 각 알고리즘의 실패 모드 (heavy-tailed · adversarial · non-stationary) |
| 10 | 📌 **핵심 정리** | 한 장으로 요약 ($\boxed{}$ 핵심 수식 + 표) |
| 11 | 🤔 **생각해볼 문제 (+ 해설)** | 기초 / 심화 / 논문 비평 의 3 문제, `<details>` 펼침 해설 |

> 📚 **연습문제 총 102개** (34 문서 × 3 문제): **기초 / 심화 / 논문 비평** 의 3-tier 구성, 모든 문제에 `<details>` 펼침 해설 포함. 모든 문제는 `### 문제 1 (기초)`, `### 문제 2 (심화)`, `### 문제 3 (논문 비평)` 형식으로 통일. UCB1 의 Hoeffding 손 증명부터 KL-UCB 의 Lai-Robbins matching, OFUL 의 self-normalized martingale, R-MAX 의 simulation lemma, LSVI-UCB 의 self-normalized regret 분해, BAI 의 KL lower bound 까지 단계적으로 심화됩니다.
>
> 🧭 **푸터 네비게이션**: 각 문서 하단에 `◀ 이전 / 📚 README / 다음 ▶` 링크가 항상 제공됩니다. 챕터 경계에서도 다음 챕터 첫 문서로 자동 연결됩니다.
>
> ⏱️ **학습 시간 추정**: 문서당 평균 약 500~600줄 (정의·증명·코드·연습문제 포함) 기준 **약 60분~1시간 30분**. 전체 34문서는 약 **40~50시간** 상당 (증명 재구성·실험 재현 포함 시 70시간+).

---

## 🗺️ 추천 학습 경로

<details>
<summary><b>🟢 "Bandit 이론을 빠르게 익히고 싶다" — 입문 투어 (1주, 약 12~14시간)</b></summary>

<br/>

```
Day 1  Ch1-01  Stochastic Bandit Formulation
       Ch1-02  Exploration-Exploitation Dilemma
Day 2  Ch1-03  ε-greedy 와 그 한계
       Ch1-04  Lai-Robbins Lower Bound
Day 3  Ch2-01  Optimism in Face of Uncertainty
       Ch2-02  UCB1 알고리즘
Day 4  Ch2-03  UCB1 Hoeffding 기반 Regret 증명
Day 5  Ch3-01  Thompson Sampling 알고리즘
       Ch3-02  Beta-Bernoulli Conjugate
Day 6  Ch3-03  Regret of TS
       Ch3-04  Bayesian Regret
Day 7  Ch4-01  Contextual Bandit Framework
       Ch7-01  Pure Exploration 의 목표
```

</details>

<details>
<summary><b>🟡 "UCB · TS · LinUCB 의 증명을 정복한다" — 이론 집중 (2주, 약 24~28시간)</b></summary>

<br/>

```
1주차 — Bandit · UCB · TS
  Day 1    Ch1-01~02   Bandit 정식화 + Exploration-Exploitation
  Day 2    Ch1-03~05   ε-greedy + Lai-Robbins + Minimax
  Day 3    Ch2-01~03   OFU + UCB1 + Hoeffding 증명
  Day 4    Ch2-04~06   Minimax + KL-UCB + MOSS·UCB-V
  Day 5    Ch3-01~03   TS algorithm + Beta-Bernoulli + Agrawal-Goyal
  Day 6    Ch3-04~05   Bayesian regret + IDS
  Day 7    Ch4-01~02   Contextual + Linear bandit

2주차 — Linear · PAC-MDP · MDP Regret · BAI
  Day 1    Ch4-03      OFUL / LinUCB
  Day 2    Ch4-04~05   Elliptical Potential + GP-UCB
  Day 3    Ch5-01~02   PAC-MDP framework + R-MAX
  Day 4    Ch5-03~05   Simulation lemma + E³ + Lower bound
  Day 5    Ch6-01~02   MDP Regret + UCRL2
  Day 6    Ch6-03~04   PSRL + LSVI-UCB
  Day 7    Ch7-02~04   Successive Elimination + Fixed-budget/conf + LUCB
```

</details>

<details>
<summary><b>🔴 "RL Theory 의 수학을 완전 정복한다" — 전체 정복 (8주, 약 40~50시간 + 실험 재현 15~20시간)</b></summary>

<br/>

```
1주차   Chapter 1 전체 — Bandit 기초
         → Stochastic bandit formulation 손 유도
         → Linear regret of pure strategies 손 증명
         → ε-greedy decay schedule 의 regret 분석
         → Lai-Robbins lower bound 의 Bretagnolle-Huber 기반 증명

2주차   Chapter 2 전체 — UCB · Regret 증명
         → Hoeffding 직접 응용으로 UCB1 regret 손 증명
         → Minimax vs problem-dependent gap split 손 유도
         → KL-UCB 의 Lai-Robbins matching 증명
         → MOSS 의 √log T 제거 증명

3주차   Chapter 3 전체 — Thompson Sampling
         → Beta-Bernoulli conjugate 손 구현 (3 lines!)
         → Agrawal & Goyal frequentist regret 증명 흐름 따라가기
         → Russo & Van Roy 의 information ratio 정의 자체 손 유도
         → IDS 직접 구현 + TS sub-optimal instance 시각화

4주차   Chapter 4 전체 — Linear Bandit
         → Self-normalized martingale concentration (Abbasi 2011) 손 유도
         → Elliptical potential lemma 의 det(V_T) telescoping 손 증명
         → OFUL regret = β_T × √(2 d log T) Cauchy-Schwarz
         → GP-UCB 의 information gain γ_T 손 계산 (RBF kernel)

5주차   Chapter 5 전체 — PAC-MDP
         → PAC-MDP 정의의 measure-theoretic 정당화
         → R-MAX 알고리즘 손 구현 (5×5 GridWorld)
         → Simulation lemma 의 Bellman residual 분해 손 증명
         → R-MAX sample complexity 손 유도 + 실측

6주차   Chapter 6 전체 — MDP Regret
         → UCRL2 의 extended value iteration 손 구현
         → Diameter D 의 communicating MDP 의미 분석
         → PSRL 의 Bayesian regret 증명 흐름
         → LSVI-UCB 의 weighted least squares + bonus 손 유도

7주차   Chapter 7 전체 — BAI
         → Successive Elimination 손 구현 + (ε,δ)-PAC 증명
         → Fixed-budget vs fixed-confidence 의 lower bound 분리
         → LUCB · Top-two TS 의 stopping rule 분석

8주차   종합 — 후속 레포로의 다리
         → "왜 PPO/SAC 는 regret bound 가 없는가" 분석
         → Linear MDP 가정의 한계 (non-linear function approximation)
         → Adversarial bandit (Exp3) 와의 차이
         → "Modern RLHF 에서 BAI 가 부활하는가" 토론
```

</details>

---

## 🔗 연관 레포지토리

| 레포 | 주요 내용 | 연관 챕터 |
|------|----------|-----------|
| [statistical-learning-theory-deep-dive](https://github.com/iq-ai-lab/statistical-learning-theory-deep-dive) | PAC framework · Hoeffding · VC · Rademacher | **Ch1-04, Ch2-03** (UCB Hoeffding), **Ch5** (PAC-MDP), **Ch7-02** (Succ. Elim.) |
| [probability-theory-deep-dive](https://github.com/iq-ai-lab/probability-theory-deep-dive) | Martingale · Azuma · self-normalized concentration | **Ch4-03** (OFUL self-normalized), **Ch5-03** (R-MAX Azuma), **Ch6-04** (LSVI-UCB) |
| [bayesian-ml-deep-dive](https://github.com/iq-ai-lab/bayesian-ml-deep-dive) | Posterior · conjugate · variational inference | **Ch3 전체** (Thompson Sampling, Beta-Bernoulli) |
| [rl-foundations-deep-dive](https://github.com/iq-ai-lab/rl-foundations-deep-dive) | MDP · Bellman · simulation lemma | **Ch5, Ch6** (PAC-MDP, UCRL2, LSVI-UCB) |
| [kernel-methods-deep-dive](https://github.com/iq-ai-lab/kernel-methods-deep-dive) | GP regression · RKHS · MMD | **Ch4-05** (GP-UCB) |
| [policy-gradient-deep-dive](https://github.com/iq-ai-lab/policy-gradient-deep-dive) | PG theorem · Natural PG · Actor-Critic | (참고) PG 와 regret bound 의 비교 |
| [advanced-rl-deep-dive](https://github.com/iq-ai-lab/advanced-rl-deep-dive) | TRPO · PPO · SAC · TD3 | (참고) Empirical SOTA vs theoretical guarantees |

> 💡 이 레포는 **"UCB · TS · OFUL · R-MAX · UCRL2 · LSVI-UCB 가 모두 optimism + concentration inequality 의 다른 응용이고, Lai-Robbins 부터 LSVI-UCB 까지의 lower/upper bound chain 이 어떻게 이어지는가"** 에 집중합니다. SLT 에서 PAC bound 와 Hoeffding 을, Probability 에서 martingale concentration 을, Bayesian ML 에서 conjugate prior 를, RL Foundations 에서 simulation lemma 를 익힌 후 오면 Chapter 2 (UCB), Chapter 4 (LinUCB), Chapter 5 (R-MAX), Chapter 6 (LSVI-UCB) 의 증명이 훨씬 자연스럽습니다. **Advanced RL Deep Dive** 의 PPO/SAC 와 함께 보면 "empirical RL vs provably efficient RL" 의 격차가 선명해집니다.

---

## 📖 Reference

### 🏛️ Multi-armed Bandit 효시
- **Some Aspects of the Sequential Design of Experiments** (Robbins, 1952) — Bandit 효시
- **Asymptotically Efficient Adaptive Allocation Rules** (Lai & Robbins, 1985) — **Lai-Robbins lower bound**
- **Finite-time Analysis of the Multiarmed Bandit Problem** (Auer, Cesa-Bianchi, Fischer, 2002) — **UCB1**
- **Bandit Algorithms** (Lattimore & Szepesvári, 2020) — 최신 bandit 교과서
- **Regret Analysis of Stochastic and Nonstochastic Multi-armed Bandit Problems** (Bubeck & Cesa-Bianchi, 2012)

### 🎯 UCB 변형 · Modern Stochastic Bandit
- **Exploration-Exploitation Tradeoff Using Variance Estimates in Multi-armed Bandits** (Audibert et al., 2009) — **UCB-V**
- **Regret Bounds and Minimax Policies under Partial Monitoring** (Audibert & Bubeck, 2010) — **MOSS**
- **The KL-UCB Algorithm for Bounded Stochastic Bandits and Beyond** (Garivier & Cappé, 2011) — **KL-UCB**
- **On Bayesian Upper Confidence Bounds for Bandit Problems** (Kaufmann, Cappé, Garivier, 2012)

### 🌡️ Thompson Sampling · Bayesian Bandit
- **On a Problem of Two Samples** (Thompson, 1933) — **TS 효시**
- **Analysis of Thompson Sampling for the Multi-armed Bandit Problem** (Agrawal & Goyal, 2012)
- **Thompson Sampling: An Asymptotically Optimal Finite-Time Analysis** (Kaufmann, Korda, Munos, 2012)
- **Learning to Optimize via Posterior Sampling** (Russo & Van Roy, 2014) — **Bayesian regret**
- **Learning to Optimize via Information-Directed Sampling** (Russo & Van Roy, 2018) — **IDS**
- **A Tutorial on Thompson Sampling** (Russo et al., 2018)

### 📐 Linear Bandit · OFUL · GP Bandit
- **A Contextual-Bandit Approach to Personalized News Article Recommendation** (Li, Chu, Langford, Schapire, 2010) — **LinUCB**
- **Improved Algorithms for Linear Stochastic Bandits** (Abbasi-Yadkori, Pál, Szepesvári, 2011) — **OFUL · self-normalized**
- **Gaussian Process Optimization in the Bandit Setting: No Regret and Experimental Design** (Srinivas et al., 2010) — **GP-UCB**
- **Online-to-Confidence-Set Conversions and Application to Sparse Stochastic Bandits** (Abbasi-Yadkori, Pál, Szepesvári, 2012)

### 🔬 PAC-MDP · Sample Complexity
- **Near-Optimal Reinforcement Learning in Polynomial Time** (Kearns & Singh, 2002) — **E³**
- **R-MAX — A General Polynomial Time Algorithm for Near-Optimal Reinforcement Learning** (Brafman & Tennenholtz, 2002) — **R-MAX**
- **On the Sample Complexity of Reinforcement Learning** (Kakade, 2003) — **PAC-MDP framework**
- **PAC Model-Free Reinforcement Learning** (Strehl, Li, Wiewiora, Langford, Littman, 2006) — **Delayed Q-Learning**
- **Reinforcement Learning in Finite MDPs: PAC Analysis** (Strehl & Littman, 2008)
- **Provably Efficient Q-Learning with Function Approximation via Distribution Shift Error Checking Oracle** (Du et al., 2019)

### 📊 MDP Regret
- **Near-optimal Regret Bounds for Reinforcement Learning** (Jaksch, Ortner, Auer, 2010) — **UCRL2**
- **Why is Posterior Sampling Better than Optimism for Reinforcement Learning?** (Osband & Van Roy, 2017)
- **(More) Efficient Reinforcement Learning via Posterior Sampling** (Osband, Russo, Van Roy, 2013) — **PSRL**
- **Provably Efficient Reinforcement Learning with Linear Function Approximation** (Jin, Yang, Wang, Jordan, 2020) — **LSVI-UCB**
- **Reinforcement Learning, Bit by Bit** (Lu, Van Roy, Dwaracherla, Ibrahimi, Osband, Wen, 2023)

### 🏆 Best Arm Identification · Pure Exploration
- **PAC Bounds for Multi-Armed Bandit and Markov Decision Processes** (Even-Dar, Mannor, Mansour, 2002) — **Successive Elimination**
- **PAC Subset Selection in Stochastic Multi-armed Bandits** (Kalyanakrishnan, Tewari, Auer, Stone, 2012) — **LUCB**
- **Optimal Best-Arm Identification with Fixed Confidence** (Garivier & Kaufmann, 2016)
- **On the Complexity of Best-Arm Identification in Multi-Armed Bandit Models** (Kaufmann, Cappé, Garivier, 2016) — **KL-기반 lower bound**
- **Simple Bayesian Algorithms for Best Arm Identification** (Russo, 2020) — **Top-two TS**

### 🛠️ Implementation · Libraries
- **SMPyBandits** (Besson, 2018) — Bandit Python library
- **OpenAI Spinning Up in Deep RL** (Achiam, 2018) — RL 표준 교과서적 구현
- **Stable Baselines3** (Raffin et al., 2021)

---

<div align="center">

**⭐️ 도움이 되셨다면 Star 를 눌러주세요!**

Made with ❤️ by [IQ AI Lab](https://github.com/iq-ai-lab)

<br/>

*"UCB1 을 호출하는 것과 — Auer 2002 로 $\sqrt{2\log t/N_k}$ 가 Hoeffding's inequality 의 직접 응용 임을 한 줄씩 증명 · Lai & Robbins 1985 로 lower bound $\sum_k \Delta_k/D_{\text{KL}}\,\log T$ 가 모든 알고리즘의 evaluation criterion 이 되는 이유를 따라가기 · Russo & Van Roy 2014 로 information ratio $\Gamma_T$ 가 TS 의 randomization 을 어떻게 자동 calibrated exploration 으로 만드는지 환원 · Abbasi-Yadkori 2011 로 elliptical potential lemma 가 LinUCB 의 $\tilde O(d\sqrt T)$ regret 의 핵심임을 분석 · Brafman & Tennenholtz 2002 로 R-MAX 의 simulation lemma 가 sample complexity polynomial bound 의 이유임을 유도 · Jin 2020 으로 LSVI-UCB 가 modern function-approximation RL theory 의 milestone 임을 환원 — 이 모든 '왜' 를 직접 유도할 수 있는 것은 다르다"*

</div>
