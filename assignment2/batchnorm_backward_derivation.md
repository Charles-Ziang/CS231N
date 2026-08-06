# Batch Normalization 反向传播推导

本文从 Batch Normalization 的反向传播开始，按照计算图中的节点顺序逐步推导：

\[
dx,\qquad d\gamma,\qquad d\beta
\]

讨论的是训练阶段、作用于全连接层输入的普通 Batch Normalization。

---

## 1. 前向传播回顾

设输入为：

\[
X\in\mathbb{R}^{N\times D}
\]

其中：

- \(N\)：mini-batch 中的样本数量；
- \(D\)：每个样本的特征数量；
- BatchNorm 对每个特征列分别进行归一化。

前向传播可以拆成下面几个节点：

\[
\mu=\frac{1}{N}\sum_{i=1}^{N}x_i
\]

\[
x_\mu=X-\mu
\]

\[
sq=x_\mu^2
\]

\[
var=\frac{1}{N}\sum_{i=1}^{N}sq_i
\]

\[
sqrtvar=\sqrt{var+\epsilon}
\]

\[
ivar=\frac{1}{sqrtvar}
\]

\[
\hat X=x_\mu\odot ivar
\]

\[
gammax=\gamma\odot\hat X
\]

\[
out=gammax+\beta
\]

其中 \(\odot\) 表示逐元素乘法。

对应代码：

```python
mu = np.mean(x, axis=0)
xmu = x - mu
sq = xmu ** 2
var = np.mean(sq, axis=0)
sqrtvar = np.sqrt(var + eps)
ivar = 1.0 / sqrtvar
xhat = xmu * ivar
gammax = gamma * xhat
out = gammax + beta
```

反向传播按照前向传播的相反顺序进行：

\[
out
\rightarrow gammax
\rightarrow \hat X
\rightarrow ivar
\rightarrow sqrtvar
\rightarrow var
\rightarrow sq
\rightarrow x_\mu
\rightarrow X
\]

---

# 2. 反向传播的目标

假设损失函数为 \(L\)，上一层传入 BatchNorm 的梯度为：

\[
dout=\frac{\partial L}{\partial out}
\]

其形状为：

\[
dout\in\mathbb{R}^{N\times D}
\]

我们需要求出：

\[
dx=\frac{\partial L}{\partial X}
\]

\[
d\gamma=\frac{\partial L}{\partial\gamma}
\]

\[
d\beta=\frac{\partial L}{\partial\beta}
\]

---

# 3. 加法节点：\(out=gammax+\beta\)

前向传播：

\[
out_{ij}=gammax_{ij}+\beta_j
\]

## 3.1 对 \(gammax\) 求梯度

加法节点对输入的局部导数为 1：

\[
\frac{\partial out_{ij}}{\partial gammax_{ij}}=1
\]

因此：

\[
\boxed{
dgammax=dout
}
\]

代码：

```python
dgammax = dout
```

## 3.2 对 \(\beta\) 求梯度

同一个 \(\beta_j\) 会被第 \(j\) 个特征列中的所有样本共享：

\[
out_{ij}=gammax_{ij}+\beta_j
\]

因此：

\[
\frac{\partial L}{\partial\beta_j}
=
\sum_{i=1}^{N}
\frac{\partial L}{\partial out_{ij}}
\frac{\partial out_{ij}}{\partial\beta_j}
\]

因为：

\[
\frac{\partial out_{ij}}{\partial\beta_j}=1
\]

所以：

\[
\boxed{
d\beta_j=\sum_{i=1}^{N}dout_{ij}
}
\]

矩阵形式为：

\[
\boxed{
d\beta=\sum_{i=1}^{N}dout_i
}
\]

代码：

```python
dbeta = np.sum(dout, axis=0)
```

`axis=0` 表示沿着样本维度求和，最终得到形状为 \((D,)\) 的梯度。

---

# 4. 乘法节点：\(gammax=\gamma\odot\hat X\)

前向传播：

\[
gammax_{ij}=\gamma_j\hat{x}_{ij}
\]

对于普通乘法：

\[
z=ab
\]

有：

\[
\frac{\partial z}{\partial a}=b,
\qquad
\frac{\partial z}{\partial b}=a
\]

## 4.1 对 \(\hat X\) 求梯度

\[
\frac{\partial gammax_{ij}}{\partial\hat{x}_{ij}}
=
\gamma_j
\]

因此：

\[
\boxed{
d\hat X=dgammax\odot\gamma
}
\]

由于 \(dgammax=dout\)，所以：

\[
\boxed{
d\hat X=dout\odot\gamma
}
\]

代码：

```python
dxhat = dout * gamma
```

## 4.2 对 \(\gamma\) 求梯度

同一个 \(\gamma_j\) 会影响第 \(j\) 列的所有样本：

\[
\frac{\partial L}{\partial\gamma_j}
=
\sum_{i=1}^{N}
\frac{\partial L}{\partial gammax_{ij}}
\frac{\partial gammax_{ij}}{\partial\gamma_j}
\]

因为：

\[
\frac{\partial gammax_{ij}}{\partial\gamma_j}
=
\hat{x}_{ij}
\]

所以：

\[
\boxed{
d\gamma_j
=
\sum_{i=1}^{N}dout_{ij}\hat{x}_{ij}
}
\]

矩阵形式：

\[
\boxed{
d\gamma
=
\sum_{i=1}^{N}
dout_i\odot\hat{x}_i
}
\]

代码：

```python
dgamma = np.sum(dout * xhat, axis=0)
```

到这里，两个可学习参数的梯度已经求出：

\[
\boxed{
d\beta=\sum dout
}
\]

\[
\boxed{
d\gamma=\sum(dout\odot\hat X)
}
\]

下面继续计算 \(dx\)。

---

# 5. 标准化节点：\(\hat X=x_\mu\odot ivar\)

前向传播：

\[
\hat{x}_{ij}=x_{\mu,ij}ivar_j
\]

这个节点有两个输入：

- \(x_\mu\)
- \(ivar\)

因此反向传播会分成两条路径。

## 5.1 对 \(x_\mu\) 的直接梯度

将 \(ivar\) 看作常量：

\[
\frac{\partial\hat{x}_{ij}}{\partial x_{\mu,ij}}
=
ivar_j
\]

因此：

\[
\boxed{
dx_{\mu,1}=d\hat X\odot ivar
}
\]

代码：

```python
dxmu1 = dxhat * ivar
```

这里的下标 1 表示这是到达 \(x_\mu\) 的第一条梯度路径。

## 5.2 对 \(ivar\) 求梯度

对于第 \(j\) 个特征：

\[
\hat{x}_{ij}=x_{\mu,ij}ivar_j
\]

同一个 \(ivar_j\) 会影响这一列中的所有样本，因此：

\[
\frac{\partial L}{\partial ivar_j}
=
\sum_{i=1}^{N}
\frac{\partial L}{\partial\hat{x}_{ij}}
\frac{\partial\hat{x}_{ij}}{\partial ivar_j}
\]

而：

\[
\frac{\partial\hat{x}_{ij}}{\partial ivar_j}
=
x_{\mu,ij}
\]

所以：

\[
\boxed{
divar_j
=
\sum_{i=1}^{N}
d\hat{x}_{ij}x_{\mu,ij}
}
\]

矩阵形式：

\[
\boxed{
divar=\sum_{i=1}^{N}
d\hat{x}_i\odot x_{\mu,i}
}
\]

代码：

```python
divar = np.sum(dxhat * xmu, axis=0)
```

这里必须求和，是因为前向传播中形状为 \((D,)\) 的 `ivar` 被广播给了 \(N\) 个样本。

---

# 6. 倒数节点：\(ivar=\frac{1}{sqrtvar}\)

前向传播：

\[
ivar=sqrtvar^{-1}
\]

局部导数：

\[
\frac{\partial ivar}{\partial sqrtvar}
=
-sqrtvar^{-2}
\]

根据链式法则：

\[
dsqrtvar
=
divar\odot
\frac{\partial ivar}{\partial sqrtvar}
\]

所以：

\[
\boxed{
dsqrtvar
=
-divar\odot sqrtvar^{-2}
}
\]

也可以写成：

\[
\boxed{
dsqrtvar
=
-\frac{divar}{sqrtvar^2}
}
\]

代码：

```python
dsqrtvar = -divar / (sqrtvar ** 2)
```

---

# 7. 平方根节点：\(sqrtvar=\sqrt{var+\epsilon}\)

前向传播：

\[
sqrtvar=(var+\epsilon)^{\frac{1}{2}}
\]

局部导数：

\[
\frac{\partial sqrtvar}{\partial var}
=
\frac{1}{2}(var+\epsilon)^{-\frac{1}{2}}
\]

因此：

\[
dvar
=
dsqrtvar\odot
\frac{1}{2}(var+\epsilon)^{-\frac{1}{2}}
\]

即：

\[
\boxed{
dvar
=
dsqrtvar\odot
\frac{1}{2\sqrt{var+\epsilon}}
}
\]

代码：

```python
dvar = dsqrtvar * 0.5 / np.sqrt(var + eps)
```

将倒数节点和平方根节点合并，可以得到：

\[
\boxed{
dvar
=
-\frac{1}{2}
divar\odot(var+\epsilon)^{-\frac{3}{2}}
}
\]

这个结果在推导简化版反向传播公式时会用到。

---

# 8. 求平均节点：\(var=\frac{1}{N}\sum sq_i\)

前向传播：

\[
var_j=
\frac{1}{N}
\sum_{i=1}^{N}sq_{ij}
\]

对于任意 \(sq_{ij}\)：

\[
\frac{\partial var_j}{\partial sq_{ij}}
=
\frac{1}{N}
\]

因此，每一个样本都会获得相同的梯度：

\[
\boxed{
dsq_{ij}=\frac{1}{N}dvar_j
}
\]

矩阵形式：

\[
\boxed{
dsq=
\frac{1}{N}
\mathbf{1}_{N\times D}\odot dvar
}
\]

代码：

```python
dsq = np.ones_like(x) * dvar / N
```

可以记住求平均节点的反向传播规则：

> 前向传播把 \(N\) 个输入平均为一个输出，反向传播就把上游梯度平均分配给这 \(N\) 个输入。

---

# 9. 平方节点：\(sq=x_\mu^2\)

前向传播：

\[
sq_{ij}=x_{\mu,ij}^2
\]

局部导数：

\[
\frac{\partial sq_{ij}}{\partial x_{\mu,ij}}
=
2x_{\mu,ij}
\]

因此：

\[
\boxed{
dx_{\mu,2}
=
dsq\odot2x_\mu
}
\]

代码：

```python
dxmu2 = 2 * xmu * dsq
```

这里得到的是到达 \(x_\mu\) 的第二条梯度路径：

\[
x_\mu
\rightarrow sq
\rightarrow var
\rightarrow sqrtvar
\rightarrow ivar
\rightarrow \hat X
\rightarrow L
\]

前面还有一条直接路径：

\[
x_\mu
\rightarrow\hat X
\rightarrow L
\]

因此，两条路径的梯度必须相加：

\[
\boxed{
dx_\mu=dx_{\mu,1}+dx_{\mu,2}
}
\]

代码：

```python
dxmu = dxmu1 + dxmu2
```

这体现了计算图中的一个重要规则：

> 同一个变量通过多条路径影响最终损失时，总梯度等于每条路径梯度之和。

---

# 10. 中心化节点：\(x_\mu=X-\mu\)

前向传播：

\[
x_{\mu,ij}=x_{ij}-\mu_j
\]

该节点有两个输入：

- \(X\)
- \(\mu\)

因此反向传播也分成两条路径。

## 10.1 对 \(X\) 的直接梯度

暂时将 \(\mu\) 看作常量：

\[
\frac{\partial x_{\mu,ij}}{\partial x_{ij}}=1
\]

所以：

\[
\boxed{
dx_1=dx_\mu
}
\]

代码：

```python
dx1 = dxmu
```

## 10.2 对 \(\mu\) 求梯度

因为：

\[
\frac{\partial x_{\mu,ij}}{\partial\mu_j}=-1
\]

而同一个 \(\mu_j\) 会影响第 \(j\) 列的所有样本，因此：

\[
d\mu_j
=
\sum_{i=1}^{N}
dx_{\mu,ij}(-1)
\]

所以：

\[
\boxed{
d\mu_j
=
-\sum_{i=1}^{N}dx_{\mu,ij}
}
\]

矩阵形式：

\[
\boxed{
d\mu=-\sum_{i=1}^{N}dx_{\mu,i}
}
\]

代码：

```python
dmu = -np.sum(dxmu, axis=0)
```

这里不能写成：

```python
dmu = -dxmu
```

原因是：

- `dxmu` 的形状是 \((N,D)\)；
- `mu` 的形状是 \((D,)\)；
- 前向传播时，`mu` 被广播到了所有 \(N\) 个样本；
- 反向传播时，需要把广播产生的梯度沿着样本维度求和。

---

# 11. 均值节点：\(\mu=\frac{1}{N}\sum x_i\)

前向传播：

\[
\mu_j=
\frac{1}{N}
\sum_{i=1}^{N}x_{ij}
\]

对于任意一个 \(x_{ij}\)：

\[
\frac{\partial\mu_j}{\partial x_{ij}}
=
\frac{1}{N}
\]

因此，由均值分支传回 \(X\) 的梯度为：

\[
\boxed{
dx_2=\frac{1}{N}d\mu
}
\]

每个样本都会获得相同的梯度。

代码：

```python
dx2 = np.ones_like(x) * dmu / N
```

---

# 12. 合并到输入 \(X\) 的两条梯度路径

输入 \(X\) 通过两条路径影响最终损失。

第一条是直接路径：

\[
X\rightarrow x_\mu\rightarrow\cdots\rightarrow L
\]

产生梯度：

\[
dx_1
\]

第二条经过均值：

\[
X\rightarrow\mu\rightarrow x_\mu\rightarrow\cdots\rightarrow L
\]

产生梯度：

\[
dx_2
\]

因此，最终输入梯度为：

\[
\boxed{
dx=dx_1+dx_2
}
\]

代码：

```python
dx = dx1 + dx2
```

---

# 13. 完整的朴素反向传播代码

```python
def batchnorm_backward(dout, cache):
    """
    Batch Normalization 的朴素反向传播。

    参数
    ----
    dout : ndarray, shape (N, D)
        上游梯度。

    cache : tuple
        前向传播时保存的中间变量。

    返回
    ----
    dx : ndarray, shape (N, D)
        对输入 x 的梯度。

    dgamma : ndarray, shape (D,)
        对缩放参数 gamma 的梯度。

    dbeta : ndarray, shape (D,)
        对平移参数 beta 的梯度。
    """
    xhat, gamma, xmu, ivar, sqrtvar, var, eps = cache
    N, D = dout.shape

    # out = gammax + beta
    dbeta = np.sum(dout, axis=0)
    dgammax = dout

    # gammax = gamma * xhat
    dgamma = np.sum(dgammax * xhat, axis=0)
    dxhat = dgammax * gamma

    # xhat = xmu * ivar
    dxmu1 = dxhat * ivar
    divar = np.sum(dxhat * xmu, axis=0)

    # ivar = 1 / sqrtvar
    dsqrtvar = -divar / (sqrtvar ** 2)

    # sqrtvar = sqrt(var + eps)
    dvar = dsqrtvar * 0.5 / np.sqrt(var + eps)

    # var = mean(sq, axis=0)
    dsq = np.ones_like(dout) * dvar / N

    # sq = xmu ** 2
    dxmu2 = 2 * xmu * dsq

    # 汇合到 xmu 的两条梯度路径
    dxmu = dxmu1 + dxmu2

    # xmu = x - mu
    dx1 = dxmu
    dmu = -np.sum(dxmu, axis=0)

    # mu = mean(x, axis=0)
    dx2 = np.ones_like(dout) * dmu / N

    # 汇合到 x 的两条梯度路径
    dx = dx1 + dx2

    return dx, dgamma, dbeta
```

---

# 14. 将 \(dx\) 化简为紧凑公式

逐节点版本容易理解，但包含很多中间变量。下面将 \(dx\) 化简成 CS231n 中常见的紧凑形式。

定义：

\[
g=d\hat X=dout\odot\gamma
\]

以及：

\[
s=\sqrt{var+\epsilon}
\]

同时：

\[
\hat X=\frac{X-\mu}{s}
\]

最终可以得到：

\[
\boxed{
dx=
\frac{1}{Ns}
\left[
Ng
-\sum_{i=1}^{N}g_i
-\hat X
\sum_{i=1}^{N}(g_i\odot\hat{x}_i)
\right]
}
\]

因为：

\[
ivar=\frac{1}{s}
\]

所以也可以写成：

\[
\boxed{
dx=
\frac{ivar}{N}
\left[
Ndxhat
-\sum dxhat
-\hat X\odot\sum(dxhat\odot\hat X)
\right]
}
\]

NumPy 实现：

```python
dxhat = dout * gamma

dx = (
    ivar / N
    * (
        N * dxhat
        - np.sum(dxhat, axis=0)
        - xhat * np.sum(dxhat * xhat, axis=0)
    )
)
```

完整简化版：

```python
def batchnorm_backward_alt(dout, cache):
    """
    Batch Normalization 的简化反向传播。
    """
    xhat, gamma, xmu, ivar, sqrtvar, var, eps = cache
    N, D = dout.shape

    dbeta = np.sum(dout, axis=0)
    dgamma = np.sum(dout * xhat, axis=0)

    dxhat = dout * gamma

    dx = (
        ivar / N
        * (
            N * dxhat
            - np.sum(dxhat, axis=0)
            - xhat * np.sum(dxhat * xhat, axis=0)
        )
    )

    return dx, dgamma, dbeta
```

---

# 15. 紧凑公式中的三部分

紧凑公式为：

\[
dx=
\frac{ivar}{N}
\left[
Ndxhat
-\sum dxhat
-\hat X\odot\sum(dxhat\odot\hat X)
\right]
\]

可以将中括号中的内容分成三项。

## 15.1 直接传播项

\[
Ndxhat
\]

它来自：

\[
\hat X=x_\mu\odot ivar
\]

中 \(x_\mu\rightarrow\hat X\) 的直接路径。

## 15.2 均值修正项

\[
-\sum dxhat
\]

改变一个输入样本 \(x_i\)，不仅会直接改变自己的中心化结果，还会改变整个 batch 的均值。

均值变化后，batch 中所有样本的中心化结果都会受到影响。

## 15.3 方差修正项

\[
-\hat X\odot\sum(dxhat\odot\hat X)
\]

改变一个输入样本还会改变整个 batch 的方差，因此会进一步影响所有样本的标准化结果。

这说明：

> Batch Normalization 中，一个样本的输入梯度不仅依赖自己的上游梯度，还依赖同一个 batch 中其他样本的上游梯度。

因此，下面这个写法是不完整的：

```python
dx = dout * gamma / np.sqrt(var + eps)
```

它只考虑了直接路径，忽略了输入通过均值和方差影响输出的间接路径。

---

# 16. 需要掌握的四条反向传播规则

## 16.1 广播的反向传播是求和

前向：

```python
xmu = x - mu
```

其中：

- `x.shape == (N, D)`
- `mu.shape == (D,)`

`mu` 在前向传播中被广播给了 \(N\) 个样本，因此反向传播时：

```python
dmu = -np.sum(dxmu, axis=0)
```

## 16.2 求平均的反向传播是平均分配

前向：

```python
mu = np.mean(x, axis=0)
```

反向：

```python
dx_from_mu = np.ones_like(x) * dmu / N
```

## 16.3 分支的反向传播需要相加

\(x_\mu\) 通过两条路径影响损失：

\[
x_\mu\rightarrow\hat X
\]

以及：

\[
x_\mu\rightarrow sq\rightarrow var\rightarrow\cdots
\]

因此：

```python
dxmu = dxmu1 + dxmu2
```

同理，\(X\) 也通过直接路径和均值路径影响损失：

```python
dx = dx1 + dx2
```

## 16.4 参数共享导致梯度求和

同一个 \(\gamma_j\) 和 \(\beta_j\) 会作用于 batch 中第 \(j\) 个特征的所有样本，因此：

```python
dgamma = np.sum(dout * xhat, axis=0)
dbeta = np.sum(dout, axis=0)
```

---

# 17. 梯度的形状检查

假设：

```python
x.shape      == (N, D)
dout.shape   == (N, D)
gamma.shape  == (D,)
beta.shape   == (D,)
```

那么反向传播结果应满足：

```python
dx.shape      == (N, D)
dgamma.shape  == (D,)
dbeta.shape   == (D,)
```

中间变量的形状如下：

| 变量 | 形状 |
|---|---:|
| `dxhat` | `(N, D)` |
| `dxmu1` | `(N, D)` |
| `divar` | `(D,)` |
| `dsqrtvar` | `(D,)` |
| `dvar` | `(D,)` |
| `dsq` | `(N, D)` |
| `dxmu2` | `(N, D)` |
| `dxmu` | `(N, D)` |
| `dmu` | `(D,)` |
| `dx1` | `(N, D)` |
| `dx2` | `(N, D)` |

在实现 BatchNorm 时，检查每一个中间变量的形状，是定位广播和求和错误的有效方法。

---

# 18. 最终结论

BatchNorm 的参数梯度为：

\[
\boxed{
d\beta=\sum_{i=1}^{N}dout_i
}
\]

\[
\boxed{
d\gamma=
\sum_{i=1}^{N}
dout_i\odot\hat{x}_i
}
\]

输入梯度的紧凑形式为：

\[
\boxed{
dx=
\frac{ivar}{N}
\left[
Ndxhat
-\sum dxhat
-\hat X\odot\sum(dxhat\odot\hat X)
\right]
}
\]

其中：

\[
dxhat=dout\odot\gamma
\]

最核心的理解是：

\[
\boxed{
\text{BatchNorm 中一个样本的输出依赖整个 batch，}
}
\]

\[
\boxed{
\text{所以一个样本的输入梯度也会与整个 batch 的样本耦合。}
\]
