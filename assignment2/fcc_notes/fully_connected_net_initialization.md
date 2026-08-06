# FullyConnectedNet 初始化实现

## 完整代码

将下面代码放在 `FullyConnectedNet.__init__` 的参数初始化 TODO 中：

```python
# 汇总输入层、隐藏层和输出层的维度
layer_dims = [input_dim] + hidden_dims + [num_classes]

# 初始化所有 affine 层的权重和偏置
for i in range(1, self.num_layers + 1):
    input_size = layer_dims[i - 1]
    output_size = layer_dims[i]

    self.params[f"W{i}"] = np.random.normal(
        loc=0.0,
        scale=weight_scale,
        size=(input_size, output_size),
    )
    self.params[f"b{i}"] = np.zeros(output_size)

# BatchNorm 和 LayerNorm 的可学习参数只存在于隐藏层
if self.normalization in ("batchnorm", "layernorm"):
    for i in range(1, self.num_layers):
        hidden_size = layer_dims[i]
        self.params[f"gamma{i}"] = np.ones(hidden_size)
        self.params[f"beta{i}"] = np.zeros(hidden_size)
```

## layer_dims 的作用

假设：

```python
input_dim = 3072
hidden_dims = [100, 50]
num_classes = 10
```

那么：

```python
layer_dims = [input_dim] + hidden_dims + [num_classes]
```

得到：

```python
layer_dims = [3072, 100, 50, 10]
```

它表示网络结构：

```text
3072 → 100 → 50 → 10
```

相邻两个维度决定一个权重矩阵的形状：

```text
W1.shape = (3072, 100)
W2.shape = (100, 50)
W3.shape = (50, 10)
```

偏置的长度等于当前层的输出维度：

```text
b1.shape = (100,)
b2.shape = (50,)
b3.shape = (10,)
```

## Normalization 参数

如果使用 BatchNorm 或 LayerNorm，还需要为每个隐藏层创建：

```text
gamma：缩放参数，初始化为 1
beta：平移参数，初始化为 0
```

例如：

```text
gamma1.shape = (100,)
beta1.shape  = (100,)

gamma2.shape = (50,)
beta2.shape  = (50,)
```

最后的输出层不执行归一化，所以没有 `gamma3` 和 `beta3`。

## 数据类型转换

初始化 TODO 后面的代码会统一转换所有模型参数的数据类型：

```python
for k, v in self.params.items():
    self.params[k] = v.astype(dtype)
```

因此初始化时不需要分别给 `np.zeros`、`np.ones` 或 `np.random.normal` 指定 `dtype`。
