# FullyConnectedNet 完整反向传播实现

反向传播必须和前向传播保存的 cache 一一对应。建议把每个隐藏层的 cache 统一保存为：

```python
(affine_cache, norm_cache, relu_cache, dropout_cache)
```

## 配套的前向传播 cache 保存方式

```python
out = X
layer_caches = []

# 前 L-1 层：隐藏层
for i in range(1, self.num_layers):
    W = self.params[f"W{i}"]
    b = self.params[f"b{i}"]

    # affine
    out, affine_cache = affine_forward(out, W, b)

    # normalization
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

    # ReLU
    out, relu_cache = relu_forward(out)

    # dropout
    dropout_cache = None

    if self.use_dropout:
        out, dropout_cache = dropout_forward(
            out,
            self.dropout_param,
        )

    # 保存该隐藏层的全部 cache
    layer_caches.append(
        (
            affine_cache,
            norm_cache,
            relu_cache,
            dropout_cache,
        )
    )

# 最后一层只进行 affine
W_last = self.params[f"W{self.num_layers}"]
b_last = self.params[f"b{self.num_layers}"]

scores, final_cache = affine_forward(
    out,
    W_last,
    b_last,
)
```

这种写法不需要再单独维护 `dropout_caches`。

## 完整反向传播代码

```python
# 1. Softmax 数据损失
loss, dscores = softmax_loss(scores, y)

# 2. 所有权重的 L2 正则化损失
for i in range(1, self.num_layers + 1):
    W = self.params[f"W{i}"]
    loss += 0.5 * self.reg * np.sum(W * W)

# 3. 最后一个 affine 层的反向传播
dout, dW, db = affine_backward(
    dscores,
    final_cache,
)

last = self.num_layers

grads[f"W{last}"] = (
    dW + self.reg * self.params[f"W{last}"]
)
grads[f"b{last}"] = db

# 4. 对隐藏层从后向前进行反向传播
for i in range(self.num_layers - 1, 0, -1):
    (
        affine_cache,
        norm_cache,
        relu_cache,
        dropout_cache,
    ) = layer_caches[i - 1]

    # dropout backward
    if self.use_dropout:
        dout = dropout_backward(
            dout,
            dropout_cache,
        )

    # ReLU backward
    dout = relu_backward(
        dout,
        relu_cache,
    )

    # normalization backward
    if self.normalization == "batchnorm":
        dout, dgamma, dbeta = batchnorm_backward(
            dout,
            norm_cache,
        )

        grads[f"gamma{i}"] = dgamma
        grads[f"beta{i}"] = dbeta

    elif self.normalization == "layernorm":
        dout, dgamma, dbeta = layernorm_backward(
            dout,
            norm_cache,
        )

        grads[f"gamma{i}"] = dgamma
        grads[f"beta{i}"] = dbeta

    # affine backward
    dout, dW, db = affine_backward(
        dout,
        affine_cache,
    )

    grads[f"W{i}"] = (
        dW + self.reg * self.params[f"W{i}"]
    )
    grads[f"b{i}"] = db
```

## 反向传播顺序

```text
softmax backward
→ 最后一层 affine backward
→ dropout backward
→ ReLU backward
→ normalization backward
→ affine backward
→ 继续处理前一个隐藏层
```

使用下面的索引：

```python
layer_caches[i - 1]
```

是因为模型层编号从 `1` 开始，而 Python 列表下标从 `0` 开始：

```text
第 1 隐藏层 → layer_caches[0]
第 2 隐藏层 → layer_caches[1]
```

## 注意事项

### gamma 和 beta 不进行正则化

`gamma` 和 `beta` 只保存数据损失产生的梯度：

```python
grads[f"gamma{i}"] = dgamma
grads[f"beta{i}"] = dbeta
```

只有权重 `W` 需要加入正则化梯度：

```python
grads[f"W{i}"] = dW + self.reg * self.params[f"W{i}"]
```

### 需要先实现底层 backward 函数

网络的反向传播依赖 `layers.py` 中的以下函数：

```python
batchnorm_backward
layernorm_backward
dropout_backward
```

如果这些函数中的 TODO 还没有完成，即使 `FullyConnectedNet.loss` 的反向传播代码正确，启用相应功能时也无法完整运行。
