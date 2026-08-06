# FullyConnectedNet 前向传播实现

## 网络结构

对于具有 $L$ 个带权重层的全连接网络，前向传播结构是：

```text
{affine → [batchnorm/layernorm] → ReLU → [dropout]} × (L - 1)
→ affine
→ scores
```

方括号表示该操作是可选的。最后的输出层只执行 affine，不执行 Normalization、ReLU 或 Dropout。

## 完整代码

将下面代码放在 `FullyConnectedNet.loss` 的前向传播 TODO 中：

```python
out = X
layer_caches = []

# 前 L-1 层是隐藏层
for i in range(1, self.num_layers):
    W = self.params[f"W{i}"]
    b = self.params[f"b{i}"]

    # 1. affine
    out, affine_cache = affine_forward(out, W, b)

    # 2. 可选的 normalization
    norm_cache = None

    if self.normalization == "batchnorm":
        gamma = self.params[f"gamma{i}"]
        beta = self.params[f"beta{i}"]

        out, norm_cache = batchnorm_forward(
            out,
            gamma,
            beta,
            self.bn_params[i - 1],
        )

    elif self.normalization == "layernorm":
        gamma = self.params[f"gamma{i}"]
        beta = self.params[f"beta{i}"]

        out, norm_cache = layernorm_forward(
            out,
            gamma,
            beta,
            self.bn_params[i - 1],
        )

    # 3. ReLU
    out, relu_cache = relu_forward(out)

    # 4. 可选的 Dropout
    dropout_cache = None

    if self.use_dropout:
        out, dropout_cache = dropout_forward(
            out,
            self.dropout_param,
        )

    # 保存该隐藏层反向传播需要的中间结果
    layer_caches.append(
        (
            affine_cache,
            norm_cache,
            relu_cache,
            dropout_cache,
        )
    )

# 最后一层只执行 affine，得到原始分类分数
W_last = self.params[f"W{self.num_layers}"]
b_last = self.params[f"b{self.num_layers}"]

scores, final_cache = affine_forward(
    out,
    W_last,
    b_last,
)
```

## 为什么使用 out 而不是一直使用 X？

循环开始前：

```python
out = X
```

每一层都把上一层的输出作为当前层的输入：

```python
out, affine_cache = affine_forward(out, W, b)
```

数据流是：

```text
X → hidden1 → hidden2 → ... → scores
```

如果每一层都把原始 `X` 传给 `affine_forward`，后面的隐藏层就无法接收到前一层的结果，而且通常会出现矩阵维度不匹配。

## 为什么使用 bn_params[i - 1]？

模型层编号从 `1` 开始，而 Python 列表下标从 `0` 开始：

```text
第 1 个归一化层 → gamma1、beta1、bn_params[0]
第 2 个归一化层 → gamma2、beta2、bn_params[1]
```

所以第 `i` 个隐藏层应使用：

```python
self.bn_params[i - 1]
```

## cache 的作用

每个 forward 函数都返回当前输出和反向传播需要的 cache：

```python
out, cache = forward_function(...)
```

每个隐藏层统一保存：

```python
(
    affine_cache,
    norm_cache,
    relu_cache,
    dropout_cache,
)
```

没有使用 Normalization 或 Dropout 时，对应 cache 为 `None`。反向传播时只在相应功能启用的情况下使用它。

## 为什么最后一层单独处理？

最后一层产生每个类别的原始分数：

```python
scores, final_cache = affine_forward(out, W_last, b_last)
```

这里不执行 ReLU，否则所有负分类分数都会被截断为零；也不在这里调用 `softmax_loss`，因为：

- 测试模式只需要返回 `scores`；
- 训练模式会在后面的反向传播区域使用 `scores` 和 `y` 计算 Softmax 损失。

## 与反向传播的对应关系

前向传播顺序：

```text
affine → normalization → ReLU → dropout
```

反向传播必须使用相反顺序：

```text
dropout_backward
→ relu_backward
→ batchnorm/layernorm_backward
→ affine_backward
```
