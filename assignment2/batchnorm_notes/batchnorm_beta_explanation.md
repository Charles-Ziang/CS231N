# Batch Normalization 中的 $\beta$ 和 $\beta_j$

在普通 Batch Normalization 中，$\beta$ 通常不是一个标量，而是一个包含 $D$ 个元素的向量：

$$
\beta=(\beta_1,\beta_2,\ldots,\beta_D),
\qquad
\beta\in\mathbb{R}^D
$$

其中，$\beta_j$ 表示向量 $\beta$ 的第 $j$ 个元素，负责平移第 $j$ 个特征。

## 1. 一个具体例子

假设一个 batch 有 $N=3$ 个样本，每个样本有 $D=2$ 个特征：

$$
\hat X=
\begin{bmatrix}
1 & 2\\
3 & 4\\
5 & 6
\end{bmatrix}
$$

设 Batch Normalization 的偏移参数为：

$$
\beta=
\begin{bmatrix}
10 & 20
\end{bmatrix}
$$

这里：

$$
\beta_1=10,
\qquad
\beta_2=20
$$

执行下面的代码：

```python
out = gamma * xhat + beta
```

NumPy 会通过广播，将同一个 $\beta$ 向量加到每个样本上：

$$
out=
\begin{bmatrix}
gammax_{11}+10 & gammax_{12}+20\\
gammax_{21}+10 & gammax_{22}+20\\
gammax_{31}+10 & gammax_{32}+20
\end{bmatrix}
$$

也就是说：

- 第一列的所有样本都加上 $\beta_1=10$；
- 第二列的所有样本都加上 $\beta_2=20$。

## 2. $out_{ij}=gammax_{ij}+\beta_j$ 的含义

公式：

$$
out_{ij}=gammax_{ij}+\beta_j
$$

其中：

- $i$ 表示第几个样本；
- $j$ 表示第几个特征；
- $\beta$ 表示完整的偏移向量；
- $\beta_j$ 表示 $\beta$ 中负责第 $j$ 个特征的那个值。

“同一个 $\beta_j$ 被第 $j$ 列中的所有样本共享”的意思是：

$$
\begin{aligned}
out_{1j} &= gammax_{1j}+\beta_j\\
out_{2j} &= gammax_{2j}+\beta_j\\
&\ \vdots\\
out_{Nj} &= gammax_{Nj}+\beta_j
\end{aligned}
$$

虽然这些输出来自不同的样本，但它们都使用同一个参数 $\beta_j$。

## 3. 为什么 $d\beta_j$ 需要求和

因为 $\beta_j$ 同时影响第 $j$ 列的 $N$ 个输出，所以反向传播时，必须将这 $N$ 条路径产生的梯度贡献相加：

$$
\frac{\partial L}{\partial\beta_j}
=
\sum_{i=1}^{N}
\frac{\partial L}{\partial out_{ij}}
\frac{\partial out_{ij}}{\partial\beta_j}
$$

由于：

$$
\frac{\partial out_{ij}}{\partial\beta_j}=1
$$

因此：

$$
\boxed{
\frac{\partial L}{\partial\beta_j}
=
\sum_{i=1}^{N}
\frac{\partial L}{\partial out_{ij}}
}
$$

如果使用 $dout_{ij}$ 表示 $\frac{\partial L}{\partial out_{ij}}$，则：

$$
\boxed{
d\beta_j=\sum_{i=1}^{N}dout_{ij}
}
$$

对应的 NumPy 代码为：

```python
dbeta = np.sum(dout, axis=0)
```

`axis=0` 表示沿样本所在的行方向求和，分别计算每一个特征对应的 $d\beta_j$。

例如：

```python
dout = np.array([
    [1, 2],
    [3, 4],
    [5, 6],
])

dbeta = np.sum(dout, axis=0)
# [1 + 3 + 5, 2 + 4 + 6]
# [9, 12]
```

也就是：

$$
d\beta=
\begin{bmatrix}
9 & 12
\end{bmatrix}
$$

## 4. 总结

$$
\boxed{
\beta\text{ 是一个向量，}\beta_j\text{ 是这个向量中的第 }j\text{ 个值。}
}
$$

每个 $\beta_j$ 被 batch 中所有样本的第 $j$ 个特征共享。只有当输入仅有一个特征，即 $D=1$ 时，$\beta$ 才可以看作只有一个值。
