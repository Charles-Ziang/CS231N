# Layer Normalization：聪明办法

聪明办法的核心是把 LayerNorm 看作“转置后的 BatchNorm”：先转置输入，使原来的每个样本行变成一列，然后复用 BatchNorm 沿 `axis=0` 的归一化逻辑。

设：

$$
X\in\mathbb{R}^{N\times D},\qquad
X^T\in\mathbb{R}^{D\times N}
$$

BatchNorm 对矩阵的每一列归一化。转置后，$X^T$ 的第 $i$ 列正好是原来第 $i$ 个样本的 $D$ 个特征。

因此：

$$
\boxed{
\operatorname{LayerNorm}(X)
=
\left[\operatorname{按列归一化}(X^T)\right]^T
}
$$

---

## 1. 前向传播

### 1.1 转置并复用 BatchNorm 的归一化逻辑

```python
eps = ln_param.get("eps", 1e-5)

x_t = x.T                                      # (D, N)
mean_t = np.mean(x_t, axis=0)                  # (N,)
xmu_t = x_t - mean_t                           # (D, N)
var_t = np.mean(xmu_t ** 2, axis=0)            # (N,)
sqrtvar_t = np.sqrt(var_t + eps)               # (N,)
ivar_t = 1.0 / sqrtvar_t                       # (N,)
xhat_t = xmu_t * ivar_t                        # (D, N)

xhat = xhat_t.T                                # (N, D)
out = gamma * xhat + beta                      # (N, D)
```

这段归一化代码几乎就是 BatchNorm 前向传播，只是输入从 `x` 变成了 `x.T`。

### 1.2 为什么不能直接调用完整的 `batchnorm_forward`

不能直接写：

```python
# 错误思路
out_t, cache = batchnorm_forward(x.T, gamma, beta, bn_param)
```

因为 `x.T` 的形状为 `(D, N)`，完整 BatchNorm 会认为它有 $N$ 个特征，从而要求 `gamma` 和 `beta` 的形状为 `(N,)`。

但 LayerNorm 的 `gamma` 和 `beta` 仍按原始特征共享，正确形状是 `(D,)`。因此只应复用归一化部分；得到 `xhat_t` 后先转置回来，再进行：

```python
out = gamma * xhat_t.T + beta
```

### 1.3 更直接的等价写法

理解转置技巧后，实际代码也可以直接沿 `axis=1` 写：

```python
mean = np.mean(x, axis=1, keepdims=True)
var = np.var(x, axis=1, keepdims=True)
ivar = 1.0 / np.sqrt(var + eps)
xhat = (x - mean) * ivar
out = gamma * xhat + beta
```

这仍属于聪明实现，因为它只保留了反向传播真正需要的量，并配合下一节的简化公式，而不是逐节点反传。

建议缓存：

```python
cache = (xhat, gamma, ivar)
```

---

## 2. 反向传播

### 2.1 参数梯度

缩放和平移没有因转置技巧而改变：

```python
dxhat = dout * gamma
dgamma = np.sum(dout * xhat, axis=0)
dbeta = np.sum(dout, axis=0)
```

其中：

$$
d\gamma,d\beta\in\mathbb{R}^{D}
$$

它们沿 `axis=0` 求和，因为同一个特征参数会被 $N$ 个样本共享。

### 2.2 简化公式

对第 $i$ 个样本，归一化部分的梯度可以化简为：

$$
\boxed{
dx_i=
\frac{ivar_i}{D}
\left[
D\,dxhat_i
-\sum_{j=1}^{D}dxhat_{ij}
-\hat{x}_i\sum_{j=1}^{D}(dxhat_{ij}\hat{x}_{ij})
\right]
}
$$

直接实现为：

```python
xhat, gamma, ivar = cache
N, D = dout.shape

dxhat = dout * gamma
dgamma = np.sum(dout * xhat, axis=0)
dbeta = np.sum(dout, axis=0)

dx = (
    ivar / D
    * (
        D * dxhat
        - np.sum(dxhat, axis=1, keepdims=True)
        - xhat
        * np.sum(dxhat * xhat, axis=1, keepdims=True)
    )
)
```

这就是最简洁的 LayerNorm 反向传播。

### 2.3 从转置角度复用 BatchNorm 反向公式

如果想让它在形式上更接近 `batchnorm_backward_alt`，可以先转置：

```python
dxhat_t = dxhat.T                              # (D, N)
xhat_t = xhat.T                                # (D, N)

dx_t = (
    ivar.T / D
    * (
        D * dxhat_t
        - np.sum(dxhat_t, axis=0)
        - xhat_t * np.sum(dxhat_t * xhat_t, axis=0)
    )
)

dx = dx_t.T
```

这与 BatchNorm 的简化公式结构完全相同。区别是转置后每列有 $D$ 个元素，所以公式中的组大小是 $D$，不是原始 batch 大小 $N$。

---

## 3. BatchNorm 与 LayerNorm 的聪明对应

| 对比项 | BatchNorm | LayerNorm |
|---|---|---|
| 归一化方向 | 每个特征跨样本 | 每个样本跨特征 |
| 直接实现的轴 | `axis=0` | `axis=1` |
| 每组元素数 | $N$ | $D$ |
| 统计量形状 | `(D,)` | `(N, 1)` |
| `gamma`、`beta` 形状 | `(D,)` | `(D,)` |
| running statistics | 需要 | 不需要 |
| 训练与测试行为 | 不同 | 相同 |

最值得记住的是：

$$
\boxed{
\text{LayerNorm = 转置后做 BatchNorm 的归一化，再转置回来}
}
$$

以及：

$$
\boxed{
\text{LayerNorm 反向简化公式使用 }D，
\text{而不是 }N
}
$$

---

## 4. 常见错误

1. 简化公式中错误地除以 $N$；正确的是每个样本的特征数 $D$。
2. `axis=1` 求和后忘记 `keepdims=True`，导致广播失败。
3. 把 `dgamma`、`dbeta` 沿 `axis=1` 求和；它们应沿 `axis=0` 求和。
4. 直接将原来的 `(D,)` 参数传给处理 `x.T` 的完整 BatchNorm。
5. 为 LayerNorm 维护 running mean 或 running variance；它根本不需要这些状态。

