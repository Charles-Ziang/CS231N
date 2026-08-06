# Layer Normalization：笨办法

“笨办法”不是错误办法，而是直接按照 LayerNorm 的计算图实现前向传播和反向传播。它的中间步骤较多，但每一行代码都能和公式对应，适合用来理解原理。

设输入为：

$$
X\in\mathbb{R}^{N\times D}
$$

其中 $N$ 是样本数，$D$ 是每个样本的特征数。LayerNorm 对每个样本自己的 $D$ 个特征进行归一化。

---

## 1. 前向传播

### 1.1 公式

对于第 $i$ 个样本：

$$
\mu_i=\frac{1}{D}\sum_{j=1}^{D}x_{ij}
$$

$$
\sigma_i^2=\frac{1}{D}\sum_{j=1}^{D}(x_{ij}-\mu_i)^2
$$

$$
\hat{x}_{ij}=\frac{x_{ij}-\mu_i}{\sqrt{\sigma_i^2+\epsilon}}
$$

$$
out_{ij}=\gamma_j\hat{x}_{ij}+\beta_j
$$

LayerNorm 是横着处理矩阵的每一行，因此均值和方差沿 `axis=1` 计算。

### 1.2 代码

```python
eps = ln_param.get("eps", 1e-5)

sample_mean = np.mean(x, axis=1, keepdims=True)       # (N, 1)
xmu = x - sample_mean                                # (N, D)
sq = xmu ** 2                                        # (N, D)
sample_var = np.mean(sq, axis=1, keepdims=True)      # (N, 1)
sqrtvar = np.sqrt(sample_var + eps)                  # (N, 1)
ivar = 1.0 / sqrtvar                                 # (N, 1)
xhat = xmu * ivar                                    # (N, D)
out = gamma * xhat + beta                            # (N, D)

cache = (xhat, gamma, xmu, ivar, sqrtvar, sample_var, eps)
```

这里必须使用 `keepdims=True`。否则 `sample_mean` 和 `sample_var` 的形状会是 `(N,)`，不能按照预期广播到 `(N, D)`。

各变量的形状为：

| 变量 | 形状 |
|---|---:|
| `x`、`xmu`、`xhat`、`out` | `(N, D)` |
| `sample_mean`、`sample_var`、`sqrtvar`、`ivar` | `(N, 1)` |
| `gamma`、`beta` | `(D,)` |

LayerNorm 不需要 running mean 和 running variance，训练阶段与测试阶段的计算完全相同。

---

## 2. 反向传播

设上游梯度为：

$$
dout=\frac{\partial L}{\partial out}\in\mathbb{R}^{N\times D}
$$

笨办法按照前向计算图的相反顺序逐节点求导。

### 2.1 缩放和平移节点

由：

$$
out=\gamma\odot\hat X+\beta
$$

得到：

$$
d\beta=\sum_{i=1}^{N}dout_i
$$

$$
d\gamma=\sum_{i=1}^{N}dout_i\odot\hat X_i
$$

$$
d\hat X=dout\odot\gamma
$$

对应代码：

```python
dbeta = np.sum(dout, axis=0)
dgamma = np.sum(dout * xhat, axis=0)
dxhat = dout * gamma
```

虽然 LayerNorm 的统计量沿 `axis=1` 计算，但 `gamma_j` 和 `beta_j` 仍被所有样本共享，所以 `dgamma` 和 `dbeta` 必须沿样本维 `axis=0` 求和。

### 2.2 归一化计算图

完整的逐节点反向传播为：

```python
xhat, gamma, xmu, ivar, sqrtvar, var, eps = cache
N, D = dout.shape

# out = gamma * xhat + beta
dbeta = np.sum(dout, axis=0)
dgamma = np.sum(dout * xhat, axis=0)
dxhat = dout * gamma

# xhat = xmu * ivar
dxmu1 = dxhat * ivar
divar = np.sum(dxhat * xmu, axis=1, keepdims=True)

# ivar = 1 / sqrtvar
dsqrtvar = -divar / (sqrtvar ** 2)

# sqrtvar = sqrt(var + eps)
dvar = 0.5 * dsqrtvar / sqrtvar

# var = mean(xmu ** 2, axis=1)
dsq = np.ones_like(xhat) * dvar / D

# sq = xmu ** 2
dxmu2 = 2 * xmu * dsq

# xmu 同时流向 xhat 和 var，两条梯度路径汇合
dxmu = dxmu1 + dxmu2

# xmu = x - mean
dx1 = dxmu
dmean = -np.sum(dxmu, axis=1, keepdims=True)

# mean = mean(x, axis=1)
dx2 = np.ones_like(dout) * dmean / D

# x 同时流向 xmu 和 mean，两条梯度路径汇合
dx = dx1 + dx2
```

与 BatchNorm 的展开式相比，需要记住三个变化：

1. 对统计量的求和由 `axis=0` 改成 `axis=1`；
2. 使用 `keepdims=True` 保留 `(N, 1)`；
3. 每组参与归一化的元素数是 $D$，所以除以 $D$，不是 $N$。

---

## 3. 笨办法的特点

优点：

- 每个中间变量都能在计算图中找到对应节点；
- 方便检查链式法则和广播形状；
- 适合第一次推导 LayerNorm。

缺点：

- 中间变量和代码较多；
- 容易在 `axis`、`keepdims` 或 $N/D$ 上出错；
- 实际实现通常更适合使用简化后的聪明办法。

