# Spatial Group Normalization 反向传播推导

本文详细说明 Spatial Group Normalization，简称 GroupNorm 或 GN，为什么可以套用 BatchNorm / LayerNorm 的简化反向传播公式，以及代码中的每一项从哪里来。

## 1. 问题定义

GroupNorm 的输入为

$$
x \in \mathbb{R}^{N \times C \times H \times W}.
$$

其中：

- $N$ 是样本数；
- $C$ 是通道数；
- $H,W$ 是特征图的空间尺寸；
- $G$ 是组数，并且要求 $C$ 能被 $G$ 整除。

每组包含的通道数为

$$
K = \frac{C}{G}.
$$

对于一个固定的样本 $n$ 和组 $g$，GroupNorm 会共同归一化该组中所有通道和所有空间位置，因此一组中参与归一化的元素总数为

$$
M = KHW = \frac{C}{G}HW.
$$

需要特别区分两件事：

1. 均值和方差是每个样本、每个组各自一套；
2. `gamma` 和 `beta` 是每个通道各自一套。

也就是说，同组通道共享归一化统计量，但归一化之后，每个通道仍可学习自己的缩放和偏移。

## 2. 将 GroupNorm 改写成 LayerNorm

首先将输入变形：

```text
(N, C, H, W)
    -> (N, G, C/G, H, W)
```

接着，可以把每个 `(样本, 组)` 组合看成一个新的数据点，并把组内的通道与空间位置全部展平：

```text
(N, G, C/G, H, W)
    -> (N*G, M)
```

其中

$$
M = \frac{C}{G}HW.
$$

这样，每一行恰好对应一个需要独立归一化的组。对每一行的 $M$ 个特征做归一化，就是标准的 LayerNorm 计算。

因此，GroupNorm 的归一化部分可以理解为：

> 在形状为 $(N G, M)$ 的矩阵上，对每一行执行一次 LayerNorm。

GroupNorm 和 LayerNorm 的反向公式相同，区别仅在于每一行中放入了哪些元素。

## 3. 单个组的前向传播

为了让推导清楚，先只研究一个固定的 `(样本, 组)`。将这一组中的 $M$ 个元素写成向量

$$
z = (z_1,z_2,\ldots,z_M).
$$

### 3.1 计算均值

$$
\mu = \frac{1}{M}\sum_{j=1}^{M}z_j.
$$

### 3.2 中心化

$$
q_j = z_j - \mu.
$$

中心化向量满足一个非常重要的性质：

$$
\sum_{j=1}^{M}q_j = 0.
$$

### 3.3 计算方差

$$
v = \frac{1}{M}\sum_{j=1}^{M}q_j^2.
$$

### 3.4 计算逆标准差

$$
a = \frac{1}{\sqrt{v+\epsilon}}.
$$

### 3.5 得到归一化结果

$$
\hat{z}_j = q_j a
= \frac{z_j-\mu}{\sqrt{v+\epsilon}}.
$$

恢复到 `(N, C, H, W)` 后，再执行逐通道仿射变换：

$$
y_{n,c,h,w}
= \gamma_c\hat{x}_{n,c,h,w}+\beta_c.
$$

## 4. `gamma` 和 `beta` 的梯度

设上游梯度为

$$
dout_{n,c,h,w}
= \frac{\partial L}{\partial y_{n,c,h,w}}.
$$

因为

$$
y_{n,c,h,w}
= \gamma_c\hat{x}_{n,c,h,w}+\beta_c,
$$

并且同一个通道的所有样本和空间位置共享同一个 $\gamma_c$ 和 $\beta_c$，所以

$$
\frac{\partial L}{\partial \beta_c}
= \sum_{n,h,w}dout_{n,c,h,w},
$$

$$
\frac{\partial L}{\partial \gamma_c}
= \sum_{n,h,w}dout_{n,c,h,w}\hat{x}_{n,c,h,w}.
$$

对应代码为：

```python
dbeta = np.sum(dout, axis=(0, 2, 3), keepdims=True)
dgamma = np.sum(dout * xhat, axis=(0, 2, 3), keepdims=True)
```

这里不对通道轴 `1` 求和，因此结果形状仍是 `(1, C, 1, 1)`。

## 5. 传到归一化结果的梯度

由仿射变换

$$
y = \gamma\hat{x}+\beta
$$

可得

$$
\frac{\partial L}{\partial \hat{x}}
= \frac{\partial L}{\partial y}\gamma.
$$

代码中先计算

```python
dxhat = dout * gamma
```

然后重新分组：

```python
dxhat_group = dxhat.reshape(N, G, C // G, H, W)
```

下面仍然只研究一个组。为简化符号，令

$$
u_j = \frac{\partial L}{\partial \hat{z}_j}.
$$

我们的目标是求

$$
\frac{\partial L}{\partial z_i}.
$$

## 6. 用微分推导单组输入梯度

归一化公式是

$$
\hat{z}_j = (z_j-\mu)(v+\epsilon)^{-1/2}
= q_j a.
$$

由于均值和方差都依赖组内的所有 $z_i$，所以一个 $z_i$ 的变化不仅影响 $\hat{z}_i$，还会通过均值和方差影响组内所有其他输出。

### 6.1 均值的微分

由

$$
\mu=\frac{1}{M}\sum_{k=1}^{M}z_k
$$

得到

$$
d\mu=\frac{1}{M}\sum_{k=1}^{M}dz_k.
$$

### 6.2 中心化变量的微分

因为

$$
q_j=z_j-\mu,
$$

所以

$$
dq_j=dz_j-d\mu.
$$

### 6.3 方差的微分

方差为

$$
v=\frac{1}{M}\sum_{j=1}^{M}q_j^2.
$$

因此

$$
dv=\frac{2}{M}\sum_{j=1}^{M}q_jdq_j.
$$

代入 $dq_j=dz_j-d\mu$：

$$
dv
=\frac{2}{M}\sum_j q_j(dz_j-d\mu).
$$

展开：

$$
dv
=\frac{2}{M}\sum_jq_jdz_j
-\frac{2}{M}d\mu\sum_jq_j.
$$

由于中心化后 $\sum_jq_j=0$，第二项消失，因此

$$
dv=\frac{2}{M}\sum_{j=1}^{M}q_jdz_j.
$$

### 6.4 逆标准差的微分

由

$$
a=(v+\epsilon)^{-1/2}
$$

得到

$$
da=-\frac{1}{2}(v+\epsilon)^{-3/2}dv.
$$

因为 $a=(v+\epsilon)^{-1/2}$，所以也可以写成

$$
da=-\frac{1}{2}a^3dv.
$$

代入 $dv$：

$$
da
=-\frac{a^3}{M}\sum_{k=1}^{M}q_kdz_k.
$$

### 6.5 归一化输出的微分

由

$$
\hat{z}_j=q_ja
$$

得到

$$
d\hat{z}_j=a\,dq_j+q_j\,da.
$$

代入 $dq_j=dz_j-d\mu$：

$$
d\hat{z}_j
=a(dz_j-d\mu)+q_jda.
$$

损失的微分为

$$
dL=\sum_{j=1}^{M}u_jd\hat{z}_j.
$$

代入 $d\hat{z}_j$：

$$
dL
=\sum_ju_j\left[a(dz_j-d\mu)+q_jda\right].
$$

分成三部分：

$$
dL
=a\sum_ju_jdz_j
-a\left(\sum_ju_j\right)d\mu
+\left(\sum_ju_jq_j\right)da.
$$

接下来分别代入 $d\mu$ 和 $da$。

由

$$
d\mu=\frac{1}{M}\sum_kdz_k
$$

得到第二项：

$$
-\frac{a}{M}\left(\sum_ju_j\right)\sum_kdz_k.
$$

由

$$
da=-\frac{a^3}{M}\sum_kq_kdz_k
$$

得到第三项：

$$
-\frac{a^3}{M}
\left(\sum_ju_jq_j\right)
\sum_kq_kdz_k.
$$

现在收集某个 $dz_i$ 的系数：

$$
\frac{\partial L}{\partial z_i}
= au_i
-\frac{a}{M}\sum_ju_j
-\frac{a^3q_i}{M}\sum_ju_jq_j.
$$

## 7. 化简成代码中的公式

由于

$$
\hat{z}_i=aq_i,
$$

并且

$$
\sum_ju_j\hat{z}_j
=a\sum_ju_jq_j,
$$

第三项可以改写为

$$
\frac{a^3q_i}{M}\sum_ju_jq_j
=\frac{a}{M}\hat{z}_i\sum_ju_j\hat{z}_j.
$$

所以

$$
\frac{\partial L}{\partial z_i}
=a\left[
u_i
-\frac{1}{M}\sum_ju_j
-\frac{\hat{z}_i}{M}\sum_ju_j\hat{z}_j
\right].
$$

提取 $\frac{a}{M}$，得到最终的简化公式：

$$
\boxed{
\frac{\partial L}{\partial z_i}
=\frac{a}{M}
\left[
Mu_i
-\sum_ju_j
-\hat{z}_i\sum_ju_j\hat{z}_j
\right]
}
$$

其中

$$
a=\frac{1}{\sqrt{v+\epsilon}}.
$$

这正是 BatchNorm 简化反向传播公式。它之所以可以直接用于 GroupNorm，是因为在一个固定的组内，归一化的数学运算完全一样。

## 8. 从单组公式映射到 NumPy

`xhat_group` 和 `dxhat_group` 的形状都是

```text
(N, G, C/G, H, W)
```

对于每个固定的 `(n, g)`，需要在组内的后三个轴上求和：

```python
axes = (2, 3, 4)
```

组内元素数量为：

```python
M = (C // G) * H * W
```

逆标准差 `inv_std` 的形状为：

```text
(N, G, 1, 1, 1)
```

它可以通过 NumPy 广播作用于组内的所有元素。

最终公式对应：

```python
dx_group = (
    inv_std
    / M
    * (
        M * dxhat_group
        - np.sum(dxhat_group, axis=axes, keepdims=True)
        - xhat_group
        * np.sum(dxhat_group * xhat_group, axis=axes, keepdims=True)
    )
)
```

最后恢复输入形状：

```python
dx = dx_group.reshape(N, C, H, W)
```

## 9. 三项分别在修正什么

简化公式为

$$
dx_i
=a\left[
u_i
-\operatorname{mean}(u)
-\hat{z}_i\operatorname{mean}(u\hat{z})
\right].
$$

可以从三个部分理解：

### 9.1 直接梯度

$$
au_i
$$

如果均值和方差被当作常数，那么只会留下这一项。

### 9.2 均值依赖带来的修正

$$
-a\operatorname{mean}(u)
$$

一个输入会影响整组的均值，而均值又会影响整组所有输出，因此必须减去组内上游梯度的均值。

### 9.3 方差依赖带来的修正

$$
-a\hat{z}_i\operatorname{mean}(u\hat{z})
$$

一个输入也会影响整组的方差，因此需要去掉上游梯度在归一化方向 $\hat{z}$ 上的分量。

前两项处理平移造成的耦合，第三项处理缩放造成的耦合。

## 10. 为什么它与 BatchNorm 的公式相同

BatchNorm、LayerNorm 和 GroupNorm 都使用同一个基本操作：

$$
\hat{x}=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}.
$$

它们的不同之处不在公式，而在于均值和方差沿哪些轴计算。

| 方法 | 一组统计量覆盖的元素 |
| --- | --- |
| BatchNorm | 固定特征或通道，对样本及指定空间维度统计 |
| LayerNorm | 固定样本，对该样本的所有特征统计 |
| GroupNorm | 固定样本和组，对组内通道及空间位置统计 |

只要把参与同一组统计量的元素收集成长度为 $M$ 的向量，反向传播的代数结构就完全相同。

因此，所谓“套用 BatchNorm 的简化公式”，并不是机械照搬，而是先完成以下对应：

```text
BatchNorm 中的一批待归一化元素
              对应
GroupNorm 中一个样本的一个组内的 M 个元素
```

对应关系建立之后，均值、方差、中心化和标准化的计算图完全相同，所以导数公式必然相同。

## 11. 完整前向传播代码

```python
N, C, H, W = x.shape
x_group = x.reshape(N, G, C // G, H, W)

mean = np.mean(x_group, axis=(2, 3, 4), keepdims=True)
var = np.var(x_group, axis=(2, 3, 4), keepdims=True)
inv_std = 1.0 / np.sqrt(var + eps)

xhat_group = (x_group - mean) * inv_std
xhat = xhat_group.reshape(N, C, H, W)

out = gamma * xhat + beta
cache = (G, xhat_group, inv_std, gamma)
```

反向传播只需要缓存：

- `G`：恢复分组形状；
- `xhat_group`：简化公式中的 $\hat{z}$；
- `inv_std`：简化公式中的 $a$；
- `gamma`：从 `dout` 计算 `dxhat`。

不需要缓存 `beta`，因为输入梯度和 `gamma` 梯度都不依赖它。

## 12. 完整反向传播代码

```python
G, xhat_group, inv_std, gamma = cache
N, C, H, W = dout.shape
xhat = xhat_group.reshape(N, C, H, W)

dbeta = np.sum(dout, axis=(0, 2, 3), keepdims=True)
dgamma = np.sum(dout * xhat, axis=(0, 2, 3), keepdims=True)

dxhat_group = (dout * gamma).reshape(N, G, C // G, H, W)
axes = (2, 3, 4)
M = (C // G) * H * W

dx_group = (
    inv_std
    / M
    * (
        M * dxhat_group
        - np.sum(dxhat_group, axis=axes, keepdims=True)
        - xhat_group
        * np.sum(dxhat_group * xhat_group, axis=axes, keepdims=True)
    )
)

dx = dx_group.reshape(N, C, H, W)
```

## 13. 常见易错点

### 13.1 错把组数当作每组通道数

`G` 是组数，每组通道数是 `C // G`。

### 13.2 在批量轴上求均值

GroupNorm 中不同样本不会共享均值和方差。归一化轴应为 `(2, 3, 4)`，不能包含轴 `0`。

### 13.3 把 `gamma` 和 `beta` 设成每组一个

标准 GroupNorm 的统计量是每组一套，但仿射参数是每通道一套，形状为 `(1, C, 1, 1)`。

### 13.4 `dgamma` 和 `dbeta` 在通道轴上求和

`gamma` 和 `beta` 属于各个通道，所以求和时要保留通道轴，只沿 `(N, H, W)` 求和。

### 13.5 忘记乘 `gamma`

必须先计算

```python
dxhat = dout * gamma
```

再将 `dxhat` 送入归一化部分的反向公式。

### 13.6 `keepdims=False` 导致广播错位

组内求和后应保留维度，使统计量保持 `(N, G, 1, 1, 1)`，这样才能明确地广播回组内元素。

## 14. 特殊情况

### 14.1 `G = 1`

所有通道属于同一组，每个样本在 $C H W$ 个激活值上归一化。这与卷积输入上的 LayerNorm 对应。

### 14.2 `G = C`

每组只有一个通道，每个样本、每个通道在 $H W$ 个空间位置上归一化。这与 Instance Normalization 对应。

无论 $G$ 取何值，单组内部执行的标准化计算都没有改变，所以反向公式也不需要改变。变化的只有分组形状和组内元素数量 $M$。

## 15. 总结

GroupNorm 能复用简化反向公式的根本原因是：

1. 将输入 reshape 成 `(N, G, C/G, H, W)`；
2. 固定 `(n, g)` 后，组内有 $M=(C/G)HW$ 个元素；
3. 这 $M$ 个元素执行的就是标准的“减均值、除标准差”；
4. 该计算图与 BatchNorm 或 LayerNorm 中一组元素的计算图完全相同；
5. 因此输入梯度可以直接写成

$$
\boxed{
dx_i
=\frac{1}{M\sqrt{v+\epsilon}}
\left[
M u_i
-\sum_j u_j
-\hat{z}_i\sum_j u_j\hat{z}_j
\right]
}
$$

其中所有求和都只发生在当前样本的当前组内部。
