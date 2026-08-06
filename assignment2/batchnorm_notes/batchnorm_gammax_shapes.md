# Batch Normalization 乘法节点的形状说明

本文专门解释 Batch Normalization 中的乘法节点：

$$
gammax=\gamma\odot\hat X
$$

重点是说明 $\hat X$、$\gamma$、$\gamma_j$ 和 $gammax$ 分别是什么形状。

## 1. 各个变量的形状

假设：

- 一个 minibatch 中有 $N$ 个样本；
- 每个样本有 $D$ 个特征。

归一化后的数据 $\hat X$ 的形状为：

$$
\hat X\in\mathbb{R}^{N\times D}
$$

它是一个二维张量，也可以称为矩阵：

$$
\hat X=
\begin{bmatrix}
\hat{x}_{11} & \hat{x}_{12} & \cdots & \hat{x}_{1D}\\
\hat{x}_{21} & \hat{x}_{22} & \cdots & \hat{x}_{2D}\\
\vdots & \vdots & \ddots & \vdots\\
\hat{x}_{N1} & \hat{x}_{N2} & \cdots & \hat{x}_{ND}
\end{bmatrix}
$$

其中：

- 行下标 $i$ 表示第 $i$ 个样本；
- 列下标 $j$ 表示第 $j$ 个特征；
- $\hat{x}_{ij}$ 是一个标量。

缩放参数 $\gamma$ 的形状为：

$$
\gamma\in\mathbb{R}^{D}
$$

它是一个一维张量，也可以称为向量：

$$
\gamma=
\begin{bmatrix}
\gamma_1 & \gamma_2 & \cdots & \gamma_D
\end{bmatrix}
$$

其中，$\gamma_j$ 是 $\gamma$ 中的第 $j$ 个元素，因此 $\gamma_j$ 是一个标量。

乘法结果 $gammax$ 的形状与 $\hat X$ 相同：

$$
gammax\in\mathbb{R}^{N\times D}
$$

用 NumPy 的形状表示就是：

```python
xhat.shape   == (N, D)
gamma.shape  == (D,)
gammax.shape == (N, D)
```

## 2. 这里不是矩阵乘法

公式中的 $\odot$ 表示逐元素乘法，不是矩阵乘法：

$$
gammax=\gamma\odot\hat X
$$

但是 $\gamma$ 的形状是 $(D,)$，$\hat X$ 的形状是 $(N,D)$，二者形状并不完全相同。

运算能够进行，是因为 NumPy 会对 $\gamma$ 进行广播。在概念上，可以把 $\gamma$ 看成被复制了 $N$ 行：

$$
\gamma_{\mathrm{broadcast}}=
\begin{bmatrix}
\gamma_1 & \gamma_2 & \cdots & \gamma_D\\
\gamma_1 & \gamma_2 & \cdots & \gamma_D\\
\vdots & \vdots & \ddots & \vdots\\
\gamma_1 & \gamma_2 & \cdots & \gamma_D
\end{bmatrix}
\in\mathbb{R}^{N\times D}
$$

于是逐元素乘法可以写成：

$$
gammax=
\begin{bmatrix}
\gamma_1\hat{x}_{11} & \gamma_2\hat{x}_{12} & \cdots & \gamma_D\hat{x}_{1D}\\
\gamma_1\hat{x}_{21} & \gamma_2\hat{x}_{22} & \cdots & \gamma_D\hat{x}_{2D}\\
\vdots & \vdots & \ddots & \vdots\\
\gamma_1\hat{x}_{N1} & \gamma_2\hat{x}_{N2} & \cdots & \gamma_D\hat{x}_{ND}
\end{bmatrix}
$$

注意：NumPy 通常不会真的在内存中复制 $N$ 份 $\gamma$，这里的复制矩阵只是用来帮助理解广播。

## 3. 元素级公式

对第 $i$ 个样本的第 $j$ 个特征，有：

$$
\boxed{
gammax_{ij}=\gamma_j\hat{x}_{ij}
}
$$

这个公式中：

- $gammax_{ij}$ 是一个标量；
- $\gamma_j$ 是一个标量；
- $\hat{x}_{ij}$ 是一个标量。

因此，元素级公式确实只是两个标量相乘。

但是完整公式中的 $\gamma$ 不是单个标量，而是形状为 $(D,)$ 的一维张量。$\gamma$ 中共有 $D$ 个可学习的缩放参数，每个特征对应一个：

$$
\text{第 }j\text{ 个特征}\quad\longleftrightarrow\quad\gamma_j
$$

## 4. 一个具体例子

假设 $N=3$、$D=2$：

$$
\hat X=
\begin{bmatrix}
1 & 2\\
3 & 4\\
5 & 6
\end{bmatrix},
\qquad
\gamma=
\begin{bmatrix}
10 & 100
\end{bmatrix}
$$

对应的 NumPy 形状为：

```python
xhat.shape  == (3, 2)
gamma.shape == (2,)
```

广播后，可以把 $\gamma$ 理解成：

$$
\gamma_{\mathrm{broadcast}}=
\begin{bmatrix}
10 & 100\\
10 & 100\\
10 & 100
\end{bmatrix}
$$

所以：

$$
gammax=\gamma\odot\hat X
=
\begin{bmatrix}
10\times1 & 100\times2\\
10\times3 & 100\times4\\
10\times5 & 100\times6
\end{bmatrix}
=
\begin{bmatrix}
10 & 200\\
30 & 400\\
50 & 600
\end{bmatrix}
$$

可以看到：

- 第一列的所有元素都乘以同一个 $\gamma_1=10$；
- 第二列的所有元素都乘以同一个 $\gamma_2=100$。

这就是“同一个 $\gamma_j$ 被第 $j$ 个特征列中的所有样本共享”的含义。

## 5. 对 $\hat X$ 求梯度时的形状

元素级前向公式为：

$$
gammax_{ij}=\gamma_j\hat{x}_{ij}
$$

因此：

$$
\frac{\partial gammax_{ij}}{\partial\hat{x}_{ij}}=\gamma_j
$$

根据链式法则：

$$
d\hat{x}_{ij}=dgammax_{ij}\gamma_j
$$

整体写成：

$$
\boxed{
d\hat X=dgammax\odot\gamma
}
$$

这里 $\gamma$ 同样会从 $(D,)$ 广播到 $(N,D)$：

```python
dxhat = dgammax * gamma
```

形状变化为：

```python
dgammax.shape == (N, D)
gamma.shape   == (D,)
dxhat.shape   == (N, D)
```

## 6. 对 $\gamma$ 求梯度时的形状

同一个 $\gamma_j$ 会影响第 $j$ 列中的所有 $N$ 个元素：

$$
\begin{aligned}
gammax_{1j} &= \gamma_j\hat{x}_{1j}\\
gammax_{2j} &= \gamma_j\hat{x}_{2j}\\
&\ \vdots\\
gammax_{Nj} &= \gamma_j\hat{x}_{Nj}
\end{aligned}
$$

因此，$\gamma_j$ 的梯度需要把这一列中所有样本的梯度贡献相加：

$$
\boxed{
d\gamma_j
=
\sum_{i=1}^{N}dgammax_{ij}\hat{x}_{ij}
}
$$

因为前一个加法节点中有 $dgammax=dout$，所以也可以写成：

$$
\boxed{
d\gamma_j
=
\sum_{i=1}^{N}dout_{ij}\hat{x}_{ij}
}
$$

对应代码为：

```python
dgamma = np.sum(dout * xhat, axis=0)
```

其中：

```python
dout.shape        == (N, D)
xhat.shape        == (N, D)
(dout * xhat).shape == (N, D)
dgamma.shape      == (D,)
```

`axis=0` 表示沿样本维度求和。矩阵的 $N$ 行被压缩掉，但 $D$ 个特征列被保留下来，所以结果形状是 $(D,)$。

## 7. 最终总结

| 符号 | 含义 | 形状 | 类型 |
|---|---|---:|---|
| $\hat X$ | 归一化后的 batch 数据 | $(N,D)$ | 二维张量（矩阵） |
| $\hat{x}_{ij}$ | 第 $i$ 个样本的第 $j$ 个特征 | $()$ | 标量 |
| $\gamma$ | 所有特征的缩放参数 | $(D,)$ | 一维张量（向量） |
| $\gamma_j$ | 第 $j$ 个特征的缩放参数 | $()$ | 标量 |
| $gammax$ | 缩放后的 batch 数据 | $(N,D)$ | 二维张量（矩阵） |
| $gammax_{ij}$ | 缩放后的一个元素 | $()$ | 标量 |
| $d\gamma$ | $\gamma$ 的梯度 | $(D,)$ | 一维张量（向量） |

最关键的区别是：

$$
\boxed{
\gamma\text{ 是形状为 }(D,)\text{ 的一维张量，而 }\gamma_j\text{ 是其中的一个标量。}
}
$$

完整张量运算：

$$
\underbrace{gammax}_{(N,D)}
=
\underbrace{\gamma}_{(D,)}
\odot
\underbrace{\hat X}_{(N,D)}
$$

依靠广播，$\gamma$ 的每个元素 $\gamma_j$ 会乘到 $\hat X$ 第 $j$ 列的所有样本上。
