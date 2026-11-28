# MOVIN AI Mathematical Specification

This document defines the exact mathematical operations to be implemented in C++20 across Milestones 2–6.

---

## 1. Tokenization & Embeddings

Given token sequence $x = (x_1, \dots, x_T)$ with $x_t \in \{0, \dots, V-1\}$ and embedding matrix $W_E \in \mathbb{R}^{V \times d_{\text{model}}}$:
$$h_t^{(0)} = W_E[x_t, :] \in \mathbb{R}^{d_{\text{model}}}$$

---

## 2. RMSNorm (Root Mean Square Layer Normalization)

For vector $u \in \mathbb{R}^{d}$ and learnable scale $\gamma \in \mathbb{R}^{d}$ with $\epsilon = 10^{-5}$:
$$\text{RMS}(u) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} u_i^2 + \epsilon}, \qquad \text{RMSNorm}(u) = \frac{u}{\text{RMS}(u)} \odot \gamma$$

---

## 3. Rotary Positional Embeddings (RoPE)

For head dimension $d_h = d_{\text{model}} / H$ (even), pair indices $i \in \{0, 1, \dots, d_h/2 - 1\}$, base $\theta = 10000.0$, and token position $m \in [0, T_{\max}-1]$:
$$\omega_i = \theta^{-2i / d_h}$$
Each 2D pair $(q_{2i}, q_{2i+1})$ at position $m$ rotates by angle $m\omega_i$:
$$\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\omega_i) & -\sin(m\omega_i) \\ \sin(m\omega_i) & \cos(m\omega_i) \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$
The same rotation is applied to keys $k$.

---

## 4. Causal Multi-Head Self-Attention

Let $\tilde{h} = \text{RMSNorm}(h^{(l)})$. Projections for head $a \in \{1, \dots, H\}$:
$$Q^{(a)} = \text{RoPE}(\tilde{h} W_Q^{(a)}), \quad K^{(a)} = \text{RoPE}(\tilde{h} W_K^{(a)}), \quad V^{(a)} = \tilde{h} W_V^{(a)}$$
Causal masked attention scores ($M_{ij} = 0$ if $j \le i$, else $-\infty$):
$$S^{(a)} = \frac{Q^{(a)} (K^{(a)})^T}{\sqrt{d_h}} + M$$
Numerically stable row-wise softmax:
$$P_{i, j}^{(a)} = \frac{\exp(S_{i, j}^{(a)} - \max_k S_{i, k}^{(a)})}{\sum_{k=1}^{T} \exp(S_{i, k}^{(a)} - \max_r S_{i, r}^{(a)})}$$
Head concatenation and output projection with residual connection:
$$h'^{(l)} = h^{(l)} + \text{Concat}(P^{(1)}V^{(1)}, \dots, P^{(H)}V^{(H)}) W_O$$

---

## 5. SwiGLU Feed-Forward Network

Let $\hat{h} = \text{RMSNorm}(h'^{(l)})$ and $\text{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}$:
$$\text{SwiGLU}(\hat{h}) = \left(\text{SiLU}(\hat{h} W_{\text{gate}}) \odot (\hat{h} W_{\text{up}})\right) W_{\text{down}}$$
$$h^{(l+1)} = h'^{(l)} + \text{SwiGLU}(\hat{h})$$

---

## 6. Tied Language Modeling Head & Cross-Entropy Loss

After $L$ layers and final RMSNorm $z_t = \text{RMSNorm}(h_t^{(L)})$, tied logits are:
$$\ell_t = z_t W_E^T \in \mathbb{R}^{V}$$
Using log-sum-exp stabilization $c_t = \max_v \ell_{t, v}$, the per-token cross-entropy loss for target $y_t = x_{t+1}$ is:
$$\mathcal{L}_t = -\left(\ell_{t, y_t} - c_t - \log \sum_{v=0}^{V-1} \exp(\ell_{t, v} - c_t)\right)$$
$$\mathcal{L} = \frac{1}{|I_{\text{valid}}|} \sum_{t \in I_{\text{valid}}} \mathcal{L}_t, \qquad \text{PPL} = \exp(\mathcal{L})$$

---

## 7. AdamW Optimizer, Gradient Clipping & Cosine Schedule

Global L2 norm clipping with threshold $\tau = 1.0$:
$$g_{\text{norm}} = \sqrt{\sum_{p} \| \nabla_p \mathcal{L} \|_2^2}, \qquad \text{if } g_{\text{norm}} > \tau: \nabla_p \mathcal{L} \leftarrow \frac{\tau}{g_{\text{norm}}} \nabla_p \mathcal{L}$$

AdamW update at step $t$ (with decoupled weight decay $\lambda$ applied only to 2D weight matrices, not 1D RMSNorm scales):
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$\theta_t = \theta_{t-1} - \eta_t \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon_{\text{adam}}} + \lambda \theta_{t-1}\right)$$

Learning rate schedule with linear warmup ($W$) and cosine decay to $\eta_{\min}$:
$$\eta_t = \begin{cases}
\eta_{\max} \cdot \frac{t}{W}, & t < W \\
\eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\pi \frac{t - W}{T_{\text{steps}} - W}\right)\right), & W \le t \le T_{\text{steps}}
\end{cases}$$

---

## 8. Numerical Gradient Verification (Milestone 3)

Every analytical backward kernel must pass centered finite-difference verification on small tensors in `float64` (and tolerance-calibrated `float32`):
$$\frac{\partial \mathcal{L}}{\partial \theta_i} \approx \frac{\mathcal{L}(\theta + \delta e_i) - \mathcal{L}(\theta - \delta e_i)}{2\delta}$$
Relative error threshold: $\frac{|g_{\text{analytic}} - g_{\text{numeric}}|}{\max(|g_{\text{analytic}}|, |g_{\text{numeric}}|, 10^{-8})} < 10^{-4}$.
