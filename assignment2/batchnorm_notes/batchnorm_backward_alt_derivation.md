# BatchNorm `backward_alt` 简化公式的完整推导

本文只推导 `batchnorm_backward_alt` 中最关键的公式：

$$
\boxed{
dx=
\frac{ivar}{N}
\left[
Ndxhat
-\sum dxhat
-\hat X\odot\sum(dxhat\odot\hat X)
\right]
}
$$

所有求和都沿 batch 维度进行，即 NumPy 中的 `axis=0`。

---

## 1. 为什么可以只研究一个特征

设完整输入为：

$$
X\in\mathbb{R}^{N\times D}
$$

BatchNorm 对每个特征列独立归一化，不同特征之间不会共同计算均值或方差。因此固定某个特征 $j$，只研究这一列的 $N$ 个元素即可：

$$
x=
\begin{bmatrix}
x_1\\x_2\\\vdots\\x_N
\end{bmatrix}
\in\mathbb{R}^{N}
$$

为简化符号，本节暂时省略特征下标 $j$。最后再把公式同时应用到全部 $D$ 列。

---

## 2. 单个特征的前向传播

定义均值：

$$
\mu=\frac{1}{N}\sum_{i=1}^{N}x_i
$$

中心化输入：

$$
c_i=x_i-\mu
$$

方差：

$$
v=\frac{1}{N}\sum_{i=1}^{N}c_i^2
$$

逆标准差：

$$
r=\frac{1}{\sqrt{v+\epsilon}}
$$

归一化结果：

$$
\hat{x}_i=c_i r
$$

这里的符号与代码对应如下：

| 数学符号 | 代码变量 |
|---|---|
| $c$ | `xmu` |
| $v$ | `var` |
| $r$ | `ivar` |
| $\hat{x}$ | `xhat` |

首先注意中心化向量的重要性质：

$$
\sum_{i=1}^{N}c_i
=\sum_{i=1}^{N}(x_i-\mu)
=\sum_{i=1}^{N}x_i-N\mu
=0
$$

即：

$$
\boxed{\sum_i c_i=0}
$$

这个性质是后面化简均值路径的关键。

---

## 3. 先处理 $\gamma$ 和 $\beta$

BatchNorm 最后的仿射变换为：

$$
y_i=\gamma\hat{x}_i+\beta
$$

设上游梯度为：

$$
dout_i=\frac{\partial L}{\partial y_i}
$$

那么：

$$
\boxed{
d\beta=\sum_{i=1}^{N}dout_i
}
$$

$$
\boxed{
d\gamma=\sum_{i=1}^{N}dout_i\hat{x}_i
}
$$

传到归一化结果的梯度为：

$$
g_i
=\frac{\partial L}{\partial\hat{x}_i}
=dout_i\gamma
$$

下面使用简写：

$$
\boxed{g=dxhat=dout\odot\gamma}
$$

我们的目标是用 $g$ 求出 $dx$。

---

## 4. $x_k$ 通过哪三条路径影响 $\hat{x}_i$

由于：

$$
\hat{x}_i=(x_i-\mu)r
$$

任意输入 $x_k$ 都可能通过三条路径影响输出：

1. 直接影响自己的中心化结果 $x_i-\mu$；
2. 改变均值 $\mu$，进而影响所有样本；
3. 改变方差 $v$ 和逆标准差 $r$，进而影响所有样本。

因此最终的 $dx_k$ 必须包含：

$$
\boxed{
\text{直接项}+\text{均值修正项}+\text{方差修正项}
}
$$

下面分别推导这三项。

---

## 5. 直接项与均值修正项

中心化变量为：

$$
c_i=x_i-\mu
$$

而：

$$
\frac{\partial\mu}{\partial x_k}=\frac{1}{N}
$$

所以：

$$
\frac{\partial c_i}{\partial x_k}
=
\frac{\partial x_i}{\partial x_k}
-\frac{\partial\mu}{\partial x_k}
$$

使用 Kronecker delta $\delta_{ik}$ 表示“$i=k$ 时为 1，否则为 0”，得到：

$$
\boxed{
\frac{\partial c_i}{\partial x_k}
=\delta_{ik}-\frac{1}{N}
}
$$

如果暂时把 $r$ 当作常量，由 $\hat{x}_i=c_i r$ 得：

$$
\left.\frac{\partial\hat{x}_i}{\partial x_k}\right|_{r\text{ 固定}}
=r\left(\delta_{ik}-\frac{1}{N}\right)
$$

乘以上游梯度并对所有输出 $i$ 求和：

$$
\begin{aligned}
dx_k^{(c)}
&=\sum_{i=1}^{N}g_i
r\left(\delta_{ik}-\frac{1}{N}\right)\\
&=r\sum_{i=1}^{N}g_i\delta_{ik}
-\frac{r}{N}\sum_{i=1}^{N}g_i\\
&=rg_k-\frac{r}{N}\sum_{i=1}^{N}g_i
\end{aligned}
$$

因此直接项和均值修正项合起来是：

$$
\boxed{
dx_k^{(c)}
=rg_k-\frac{r}{N}\sum_i g_i
}
$$

其中：

- $rg_k$ 是直接传播项；
- $-\frac{r}{N}\sum_i g_i$ 是均值修正项。

---

## 6. 推导方差对输入的导数

方差为：

$$
v=\frac{1}{N}\sum_{i=1}^{N}c_i^2
$$

对 $x_k$ 求导：

$$
\frac{\partial v}{\partial x_k}
=\frac{1}{N}
\sum_{i=1}^{N}
2c_i\frac{\partial c_i}{\partial x_k}
$$

代入：

$$
\frac{\partial c_i}{\partial x_k}
=\delta_{ik}-\frac{1}{N}
$$

得到：

$$
\begin{aligned}
\frac{\partial v}{\partial x_k}
&=\frac{2}{N}
\sum_{i=1}^{N}
c_i\left(\delta_{ik}-\frac{1}{N}\right)\\
&=\frac{2}{N}
\left[
c_k-\frac{1}{N}\sum_{i=1}^{N}c_i
\right]
\end{aligned}
$$

由于中心化后：

$$
\sum_i c_i=0
$$

因此：

$$
\boxed{
\frac{\partial v}{\partial x_k}=\frac{2c_k}{N}
}
$$

这一步解释了为什么完整计算图中的均值分支在方差导数里最终能够被消去。

---

## 7. 推导逆标准差对输入的导数

逆标准差为：

$$
r=(v+\epsilon)^{-1/2}
$$

首先对 $v$ 求导：

$$
\frac{\partial r}{\partial v}
=-\frac{1}{2}(v+\epsilon)^{-3/2}
$$

因为：

$$
r=(v+\epsilon)^{-1/2}
$$

所以：

$$
r^3=(v+\epsilon)^{-3/2}
$$

于是：

$$
\frac{\partial r}{\partial v}=-\frac{1}{2}r^3
$$

再使用链式法则：

$$
\begin{aligned}
\frac{\partial r}{\partial x_k}
&=\frac{\partial r}{\partial v}
\frac{\partial v}{\partial x_k}\\
&=\left(-\frac{1}{2}r^3\right)
\left(\frac{2c_k}{N}\right)
\end{aligned}
$$

所以：

$$
\boxed{
\frac{\partial r}{\partial x_k}
=-\frac{c_k r^3}{N}
}
$$

---

## 8. 方差修正项

归一化结果为：

$$
\hat{x}_i=c_i r
$$

现在只考虑 $x_k$ 通过 $r$ 影响 $\hat{x}_i$ 的路径：

$$
\left.\frac{\partial\hat{x}_i}{\partial x_k}\right|_{r\text{ 路径}}
=c_i\frac{\partial r}{\partial x_k}
$$

代入上一节的结果：

$$
\left.\frac{\partial\hat{x}_i}{\partial x_k}\right|_{r\text{ 路径}}
=-\frac{c_i c_k r^3}{N}
$$

乘以上游梯度 $g_i$，并对所有输出求和：

$$
\begin{aligned}
dx_k^{(v)}
&=\sum_{i=1}^{N}
g_i
\left(-\frac{c_i c_k r^3}{N}\right)\\
&=-\frac{c_k r^3}{N}
\sum_{i=1}^{N}g_i c_i
\end{aligned}
$$

所以方差修正项为：

$$
\boxed{
dx_k^{(v)}
=-\frac{c_k r^3}{N}\sum_i g_i c_i
}
$$

---

## 9. 合并三条路径

将直接与均值路径以及方差路径相加：

$$
dx_k=dx_k^{(c)}+dx_k^{(v)}
$$

得到：

$$
dx_k
=rg_k
-\frac{r}{N}\sum_i g_i
-\frac{c_k r^3}{N}\sum_i g_i c_i
$$

先把 $\frac{r}{N}$ 提出来：

$$
dx_k
=\frac{r}{N}
\left[
Ng_k
-\sum_i g_i
-c_k r^2\sum_i g_i c_i
\right]
$$

又因为：

$$
\hat{x}_k=c_k r
$$

以及：

$$
\sum_i g_i\hat{x}_i
=\sum_i g_i(c_i r)
=r\sum_i g_i c_i
$$

所以第三项可以改写为：

$$
c_k r^2\sum_i g_i c_i
=\hat{x}_k\sum_i g_i\hat{x}_i
$$

最终得到单个特征列的简化公式：

$$
\boxed{
dx_k
=\frac{r}{N}
\left[
Ng_k
-\sum_{i=1}^{N}g_i
-\hat{x}_k\sum_{i=1}^{N}(g_i\hat{x}_i)
\right]
}
$$

---

## 10. 恢复成矩阵公式

上面的推导对每个特征列都成立。恢复 $D$ 个特征后：

$$
g=dxhat=dout\odot\gamma
$$

$$
\boxed{
dx=
\frac{ivar}{N}
\left[
Ndxhat
-\sum_{i=1}^{N}dxhat_i
-\hat X\odot
\sum_{i=1}^{N}(dxhat_i\odot\hat X_i)
\right]
}
$$

其中：

- `dxhat.shape == (N, D)`；
- `ivar.shape == (D,)`；
- 两个求和结果的形状都是 `(D,)`；
- NumPy 会把 `(D,)` 广播到 `(N, D)`。

对应代码：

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

---

## 11. 完整的 `batchnorm_backward_alt`

```python
def batchnorm_backward_alt(dout, cache):
    xhat, gamma, xmu, ivar, sqrtvar, var, eps = cache
    N, D = dout.shape

    # out = gamma * xhat + beta
    dbeta = np.sum(dout, axis=0)
    dgamma = np.sum(dout * xhat, axis=0)
    dxhat = dout * gamma

    # BatchNorm 归一化部分的简化梯度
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

虽然 `cache` 中包含 `xmu`、`sqrtvar`、`var` 和 `eps`，简化公式只需要：

```python
xhat, gamma, ivar
```

这也是 alternative backward pass 更简洁的原因。

---

## 12. 三项分别代表什么

最终公式中：

$$
Ndxhat
-\sum dxhat
-\hat X\odot\sum(dxhat\odot\hat X)
$$

包含三部分：

### 12.1 直接项

$$
Ndxhat
$$

表示输入直接通过中心化结果影响自己的归一化输出。

### 12.2 均值修正项

$$
-\sum dxhat
$$

表示一个输入还会改变整个 batch 的均值，从而间接影响同一特征列中的所有输出。

### 12.3 方差修正项

$$
-\hat X\odot\sum(dxhat\odot\hat X)
$$

表示一个输入会改变整个 batch 的方差和缩放比例，从而间接影响同一特征列中的所有输出。

因此下面的写法不完整：

```python
dx = dxhat * ivar
```

它只保留了直接项，忽略了均值与方差两条间接路径。

---

## 13. 一个重要的正确性检查

对最终公式沿 batch 维度求和：

$$
\sum_k dx_k
=\frac{r}{N}
\left[
N\sum_k g_k
-N\sum_i g_i
-\left(\sum_k\hat{x}_k\right)
\sum_i(g_i\hat{x}_i)
\right]
$$

由于：

$$
\sum_k\hat{x}_k
=r\sum_k c_k
=0
$$

所以：

$$
\boxed{\sum_k dx_k=0}
$$

代码中可以进行检查：

```python
np.sum(dx, axis=0)
```

结果应当非常接近全零向量。这个性质来自 BatchNorm 对整体平移的不敏感性：同一特征列的所有输入同时增加一个常数，不会改变归一化结果。

---

## 14. 最终记忆方式

先计算：

```python
dxhat = dout * gamma
```

然后记住：

$$
\boxed{
dx
=ivar\left[
dxhat
-\operatorname{mean}(dxhat)
-xhat\operatorname{mean}(dxhat\odot xhat)
\right]
}
$$

因为：

$$
\operatorname{mean}(a)=\frac{1}{N}\sum_i a_i
$$

它与代码中的形式完全等价：

```python
dx = ivar * (
    dxhat
    - np.mean(dxhat, axis=0)
    - xhat * np.mean(dxhat * xhat, axis=0)
)
```

这个 mean 版本最容易理解；CS231n 中的 sum 版本则把三个分母 $N$ 提到了括号外面。