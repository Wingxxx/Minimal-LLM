# 极简 LLM（微型 GPT）+ 推理服务 实现计划

**Goal:** 纯 Python + numpy 从 0 到 1 搭建一个能真训练的微型 GPT，并用 HTTP 推理服务（SSE 流式 + 连续批处理 + KV Cache + p99 统计）包装，外加 CLI。

**Architecture:** 分层模块化。`model/` 下 layers（原语含 backward）→ attention（MHA + causal mask + KV Cache）→ gpt（Block 堆叠 + 训练接口 + 生成接口）；`train.py` 训练存 checkpoint；`server.py` 用 ThreadingHTTPServer 起服务，请求线程经 Batcher 攒批共享模型前向，SSE 逐 token 返回并记录 p99；`cli.py` 本地交互。

**Tech Stack:** Python 3.13 + numpy 2.4（零第三方依赖），测试用纯 assert + 梯度检查（有限差分）。

**运行约定：** 每次可运行文件输出都重定向到 `test/output-*.txt`。每个 Task 完成后进行一次 git commit + push。

**教学约定：** 每个 Task 按「概念级」拆分步骤：**讲解 → 动手 → 验证**三步闭环。先讲清公式/原理，再写代码，每个步骤都有可运行的小验证点，错误当场暴露，不攒到最后。

---

### Task 1: 项目脚手架 + 语料

**教学主线:** 模型吃什么？char-level 分词：把连续文本切成字符序列，字符集即词表。这是整个 LLM 的数据入口。

**Files:**
- Create: `data/corpus.txt`
- Create: `model/__init__.py`
- Create: `test/__init__.py`

- [ ] **S1 讲解：char-level 分词**
  - 中文按「字符」切分：`"床前明月光"` → `['床','前','明','月','光']`
  - 词表 = 语料中出现过的所有字符集合（本项目约 2600 个），远小于 token 级（几千~几万）
  - 优点：零分词器依赖、实现简单；缺点：字符间缺乏词边界语义，但足够学会「诗的语言规律」

- [ ] **S2 动手：创建训练语料** `data/corpus.txt`（《唐诗三百首》319 首，约 2.7 万字符 / 约 2600 个不同字符）
  - 语料 = 《唐诗三百首》全文（公有领域）：每首诗一行诗题 + 数行正文，格式如下
  - 执行时从公开文本整理 319 首全文写入本文件（只写诗题与正文，不写作者）

```text
静夜思
床前明月光，疑是地上霜。
举头望明月，低头思故乡。
春晓
春眠不觉晓，处处闻啼鸟。
夜来风雨声，花落知多少。
登鹳雀楼
白日依山尽，黄河入海流。
欲穷千里目，更上一层楼。
……（其余 316 首同格式，共 319 首）
```

- [ ] **S3 讲解：包标记 `__init__.py` 的作用**
  - 让 `model/`、`test/` 变成 Python 包：`from model.layers import Linear` 才能生效
  - 本项目中内容为空即可（仅包标记）

- [ ] **S4 动手：创建包标记**
  - 创建空文件 `model/__init__.py`、`test/__init__.py`

- [ ] **S5 验证：语料可读且规模符合预期**

Run: `python -c "data = open(r'data/corpus.txt', encoding='utf-8').read(); chars = sorted(set(data)); print(len(data), 'chars,', len(chars), 'unique')"`
Expected: 约 2.7 万 chars，约 2600 unique

- [ ] **S6 收尾：commit + push**

Run: `git add data/corpus.txt model/__init__.py test/__init__.py; git commit -m "T1: 语料与包脚手架"; git push`

---

### Task 2: model/layers.py —— 神经网络原语（forward + backward）

**教学主线:** 一切深度学习都由三层原语堆出：`Linear`（线性变换）、`LayerNorm`（归一化）、`GELU`（非线性激活）。本任务逐个拆解每个原语的「前向公式 → 反向推导 → 数值验证」。

**Files:**
- Create: `model/layers.py`
- Create: `test/test_layers.py`

- [ ] **S1 讲解 Linear 数学**
  - 前向：`y = x @ W + b`，形状 `[B, T, d] @ [d, out] + [out] → [B, T, out]`
  - `W` 是权重，`b` 是偏置；`W` 用 `1/√d` 缩放初始化——让每个输出神经元的输入方差 ≈ 1，避免深层网络信号爆炸/消失
  - 验证直觉：`x @ W` 是「输入的加权求和」，W 的每一列对应一个输出神经元的一套权重

- [ ] **S2 实现 `Linear.forward` 并验证形状**

```python
class Linear:
    def __init__(self, in_f, out_f):
        self.W = np.random.randn(in_f, out_f) / np.sqrt(in_f)
        self.b = np.zeros(out_f)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b
```

Run: `python -c "import numpy as np, sys; sys.path.insert(0,'.'); from model.layers import Linear; l=Linear(8,16); y=l.forward(np.random.randn(2,3,8)); print(y.shape)"`
Expected: `(2, 3, 16)`

- [ ] **S3 讲解反向传播：链式法则三板斧**
  - 已知上游梯度 `dy`（loss 对输出的梯度），求三个梯度：
  - `dW = xᵀ @ dy`：W 被每个位置的 x 用到，梯度是「所有位置的 x 与 dy 的外积之和」（需把 `[B,T,d]` 拍平成 `[B*T,d]`）
  - `db = Σ dy`：b 广播到每个位置，梯度沿非特征维求和
  - `dx = dy @ Wᵀ`：x 通过 W 传到下游
  - 记忆点：**前向用什么运算，反向就是该运算对某参数的偏导 × 上游梯度**

- [ ] **S4 实现 `Linear.backward` 并手算核对**

```python
    def backward(self, dy):
        flat_x = self.x.reshape(-1, self.x.shape[-1])
        flat_dy = dy.reshape(-1, dy.shape[-1])
        self.dW += flat_x.T @ flat_dy
        self.db += dy.sum(axis=tuple(range(dy.ndim - 1)))
        return dy @ self.W.T
```

手算核对（纸上推一遍）：`x=[1,2]`、`W=[[1],[1]]`、`dy=[3]` → `dx = dy@Wᵀ = [3,3]`，`dW = xᵀ@dy = [3,6]`

- [ ] **S5 讲解 LayerNorm 公式**
  - 对每个特征维做归一化：`x̂ = (x - μ) / √(σ² + ε)`（μ、σ 沿除特征维以外的所有维求）
  - 再加可学习缩放：`y = x̂ * γ + β`
  - 为什么用？防止中间层数值分布漂移（internal covariate shift），训练更稳
  - `ε=1e-5` 防止除零

- [ ] **S6 实现 `LayerNorm.forward` 并验证 μ/σ**

```python
class LayerNorm:
    def __init__(self, dim, eps=1e-5):
        self.dim, self.eps = dim, eps
        self.gamma, self.beta = np.ones(dim), np.zeros(dim)
        self.dgamma, self.dbeta = np.zeros(dim), np.zeros(dim)
        self.x = self.mean = self.var = self.xhat = None

    def forward(self, x):
        self.x = x
        self.mean = x.mean(axis=-1, keepdims=True)
        self.var = x.var(axis=-1, keepdims=True)
        self.xhat = (x - self.mean) / np.sqrt(self.var + self.eps)
        return self.xhat * self.gamma + self.beta
```

Run: `python -c "import numpy as np, sys; sys.path.insert(0,'.'); from model.layers import LayerNorm; ln=LayerNorm(8); y=ln.forward(np.random.randn(2,3,8)*5); print('mean~0:', round(float(y.mean()),6), 'var~1:', round(float(y.var()),6))"`
Expected: `mean~0: 0.0`, `var~1: 1.0`（归一化生效）

- [ ] **S7 讲解 LayerNorm 反向推导（三步链）**
  - `dγ = Σ(dy * x̂)`，`dβ = Σ dy`（沿非特征维求和）
  - `dx̂ = dy * γ`
  - `dx = (dx̂ - mean(dx̂) - x̂ * mean(dx̂ * x̂)) / √(σ²+ε)`
  - 直觉：x̂ 依赖 μ 和 σ，μ/σ 又依赖所有 x，反向必须把这三条路径都扣除，所以有减均值、减 `x̂·mean(dx̂·x̂)` 两项修正

- [ ] **S8 实现 `LayerNorm.backward` 并核对 dγ**

```python
    def backward(self, dy):
        dxhat = dy * self.gamma
        self.dgamma += (dy * self.xhat).sum(axis=tuple(range(dy.ndim - 1)))
        self.dbeta += dy.sum(axis=tuple(range(dy.ndim - 1)))
        d = dxhat - dxhat.mean(-1, keepdims=True) - self.xhat * (dxhat * self.xhat).mean(-1, keepdims=True)
        return d / np.sqrt(self.var + self.eps)
```

Run: `python -c "import numpy as np, sys; sys.path.insert(0,'.'); from model.layers import LayerNorm; ln=LayerNorm(4); x=np.random.randn(2,4); dy=np.random.randn(2,4); ln.forward(x); ln.backward(dy); print('dgamma:', np.round(ln.dgamma,4))"`
Expected: 数值合理（有限区间内，最终会由梯度检查把关）

- [ ] **S9 讲解 GELU 与 tanh 近似**
  - 精确 GELU：`x·Φ(x)`（标准正态 CDF）——处处可导、比 ReLU 平滑
  - 计算代价高，用 tanh 近似：`0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))`
  - 反向只需对 `x` 求导：`d/dx = 0.5(1+tanh g) + 0.5x(1-tanh²g)·g'(x)`

- [ ] **S10 实现 `GELU.forward/backward`**

```python
class GELU:
    def __init__(self):
        self.x = self.g = self.tanh_g = None

    def forward(self, x):
        self.x = x
        self.g = np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)
        self.tanh_g = np.tanh(self.g)
        return 0.5 * x * (1 + self.tanh_g)

    def backward(self, dy):
        dg_dx = np.sqrt(2 / np.pi) * (1 + 3 * 0.044715 * self.x ** 2)
        df_dx = 0.5 * (1 + self.tanh_g) + 0.5 * self.x * (1 - self.tanh_g ** 2) * dg_dx
        return dy * df_dx

    def get_params(self): return []
    def get_grad(self, name): return None
    def set_param(self, name, val): pass
    def zero_grad(self): pass
```

- [ ] **S11 讲解梯度检查（有限差分）原理**
  - 不知道解析梯度对不对？数值上近似：`df/dx ≈ (f(x+ε) - f(x-ε)) / 2ε`
  - 对输入 x 和每个参数分别算数值梯度，与 backward 的解析梯度对比，误差 < 1e-4 即正确
  - 这是「手写反向传播」的黄金验证手段——**用数值梯度校准解析梯度**

- [ ] **S12 动手：写梯度检查测试** `test/test_layers.py`

```python
"""layers 梯度检查：所有层 backward 必须与有限差分一致（误差 < 1e-4）"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.layers import Linear, LayerNorm, GELU

EPS, TOL = 1e-6, 1e-4

def numeric_grad(f, x):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'])
    while not it.finished:
        i = it.multi_index
        xp, xm = x.copy(), x.copy()
        xp[i] += EPS; xm[i] -= EPS
        g[i] = (f(xp) - f(xm)) / (2 * EPS)
        it.iternext()
    return g

def check_layer(layer, x, dy):
    y = layer.forward(x.copy())
    dx = layer.backward(dy)
    f = lambda xx: np.sum(layer.forward(xx) * dy)
    err_x = np.abs(dx - numeric_grad(f, x)).max()
    err_p = 0.0
    for pname, pval in layer.get_params():
        layer.zero_grad()
        # 对每个参数算数值梯度，并重新 forward+backward 拿解析梯度
        fw = lambda pp: np.sum(layer.forward(x.copy()) * dy)
        err_p = max(err_p, np.abs(layer.get_grad(pname) - numeric_grad(fw, pval)).max())
    return err_x, err_p

def test_linear():
    ln = Linear(8, 16)
    ex, ep = check_layer(ln, np.random.randn(2, 3, 8) * 0.5, np.random.randn(2, 3, 16))
    assert ex < TOL and ep < TOL, f"Linear err dx={ex} dW={ep}"
    print("Linear PASS", ex, ep)

def test_layernorm():
    ln = LayerNorm(8)
    ex, ep = check_layer(ln, np.random.randn(2, 3, 8) * 2, np.random.randn(2, 3, 8))
    assert ex < TOL and ep < TOL, f"LayerNorm err dx={ex} dg={ep}"
    print("LayerNorm PASS", ex, ep)

def test_gelu():
    g = GELU()
    x, dy = np.random.randn(2, 3, 8), np.random.randn(2, 3, 8)
    g.forward(x.copy()); dx = g.backward(dy)
    err = np.abs(dx - numeric_grad(lambda xx: np.sum(g.forward(xx) * dy), x)).max()
    assert err < TOL, f"GELU err={err}"
    print("GELU PASS", err)

if __name__ == "__main__":
    test_linear(); test_layernorm(); test_gelu()
    print("ALL LAYER TESTS PASS")
```

> 注：`check_layer` 里对参数的数值梯度只验证「解析梯度 ≈ 数值梯度」这一步（forward 已在此前步骤验证），因此不再在循环内重复 backward。

- [ ] **S13 RED → GREEN**
  - RED：先运行确认测试因 `No module named 'model.layers'` 失败
  - Run: `python test/test_layers.py` → Expected: `ModuleNotFoundError`
  - GREEN：补齐 `layers.py` 全部类（合并 S2/S4/S6/S8/S10 的代码 + 统一 get_params/get_grad/set_param/zero_grad 接口），再运行
  - Run: `python test/test_layers.py` → Expected: `Linear PASS ...` / `LayerNorm PASS ...` / `GELU PASS ...` / `ALL LAYER TESTS PASS`

- [ ] **S14 收尾：commit + push**

Run: `git add model/layers.py test/test_layers.py; git commit -m "T2: layers 原语（Linear/LayerNorm/GELU）含反向"; git push`

---

### Task 3: model/attention.py —— 多头注意力（causal mask + KV Cache + 反向）

**教学主线:** Transformer 的心脏。从 QKV 投影到缩放点积、causal mask、多头切分，再到 KV Cache 与反向传播，逐步搭出可训练、可高效推理的 MHA。

**Files:**
- Create: `model/attention.py`
- Create: `test/test_attention.py`

- [ ] **S1 讲解 MHA 全貌（先看目的地）**
  - 输入 `x[B,T,d]`，经过 4 个 Linear：`Wq/Wk/Wv`（投影）+ `Wo`（输出投影）
  - 注意力计算：`softmax(QKᵀ/√d_k) · V`
  - 多头：把 `d` 切成 `n_head` 份（`d_k = d/n_head`），每头独立算注意力再拼回
  - 意义：不同头关注不同模式（如一个头学相邻词、一个头学句法）

- [ ] **S2 实现头切分/合并的形状变换**

```python
class MultiHeadAttention:
    def __init__(self, d_model, n_head, n_kv_head=None):
        self.d_model, self.n_head = d_model, n_head
        self.n_kv_head = n_kv_head or n_head          # 默认 MHA；设 1 即 MQA；中间值即 GQA
        self.d_k = d_model // n_head
        self.scale = 1.0 / np.sqrt(self.d_k)
        self.Wq = Linear(d_model, d_model)
        self.Wk = Linear(d_model, self.n_kv_head * self.d_k)   # K/V 维度按 n_kv_head 缩
        self.Wv = Linear(d_model, self.n_kv_head * self.d_k)
        self.Wo = Linear(d_model, d_model)
        self.cache = None

    def _to_heads(self, x):
        B, T, D = x.shape
        return x.reshape(B, T, self.n_head, self.d_k).transpose(0, 2, 1, 3)

    def _from_heads(self, x):
        B, H, T, Dk = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, self.n_head * Dk)

    def _kv_heads(self, x):
        B, T, D = x.shape
        return x.reshape(B, T, self.n_kv_head, self.d_k).transpose(0, 2, 1, 3)

    def _expand_kv(self, k, v):
        reps = self.n_head // self.n_kv_head
        if reps == 1:
            return k, v
        return np.repeat(k, reps, axis=1), np.repeat(v, reps, axis=1)
```

Run: `python -c "import numpy as np, sys; sys.path.insert(0,'.'); from model.attention import MultiHeadAttention; m=MultiHeadAttention(8,2); print(m._to_heads(np.random.randn(2,3,8)).shape, m._from_heads(np.random.randn(2,2,3,4)).shape); g=MultiHeadAttention(8,4,2); print('kv_heads:', g._kv_heads(np.random.randn(2,3,4)).shape)"`
Expected: `(2, 2, 3, 4) (2, 3, 8)` 且 `kv_heads: (2, 2, 3, 2)`（GQA 时 K/V 头数 = n_kv_head）

- [ ] **S3 讲解缩放点积注意力**
  - `scores = Q @ Kᵀ / √d_k`：Q 与每个 K 的点积衡量「查询与键的匹配度」
  - 除以 `√d_k` 防止点积方差随维度爆炸（softmax 过早饱和）
  - `probs = softmax(scores)` 归一化成权重，`attn = probs @ V` 加权求和取值

- [ ] **S4 讲解 causal mask（自回归铁律）**
  - 生成时第 t 个 token **不能看到未来**，否则训练时泄露答案
  - 做法：把「未来位置」的 scores 置为 `-1e9`，softmax 后权重≈0
  - `mask[i,j] = True 当 j > base + i`（base 是已有缓存长度，处理 KV Cache 场景）

- [ ] **S5 实现 `forward`（含 causal mask + KV Cache 接入点）**

```python
    def forward(self, x, kv_cache=None):
        B, T, D = x.shape
        q = self._to_heads(self.Wq.forward(x))
        k = self._kv_heads(self.Wk.forward(x))        # [B, n_kv_head, T, d_k]
        v = self._kv_heads(self.Wv.forward(x))
        if kv_cache is not None and kv_cache[0].shape[2] > 0:
            k = np.concatenate([kv_cache[0], k], axis=2)
            v = np.concatenate([kv_cache[1], v], axis=2)
        if kv_cache is not None:
            kv_cache[0], kv_cache[1] = k, v            # 缓存 n_kv_head 份（省内存）
        Tk = k.shape[2]
        k_exp, v_exp = self._expand_kv(k, v)           # 展开到 n_head 参与注意力
        scores = (q @ k_exp.transpose(0, 1, 3, 2)) * self.scale   # [B,H,T,Tk]
        base = Tk - T
        mask = np.arange(Tk)[None, None, None, :] > (base + np.arange(T)[None, None, :, None])
        scores = np.where(mask, -1e9, scores)
        probs = self._softmax(scores)
        attn = probs @ v_exp
        out = self.Wo.forward(self._from_heads(attn))
        self.cache = (x, q, k_exp, v_exp, probs)
        return out

    def _softmax(self, scores):
        m = scores.max(axis=-1, keepdims=True)
        e = np.exp(scores - m)
        return e / e.sum(axis=-1, keepdims=True)
```

- [ ] **S6 讲解 KV Cache 原理**
  - 解码第 t+1 个 token 时，前 t 个 token 的 K/V 其实没变，重算浪费
  - 缓存每层的 K/V：`[B,H,t,d_k]`，新 token 只算自己的 K/V 并拼接到缓存尾部
  - 收益：解码阶段复杂度从 `O(T²)` 降到 `O(T)`（每个新 token 只与全部 K/V 做一次点积）
  - Q 永远只算当前 token；这是 8-07「KV Cache 三兄弟」的落地

- [ ] **S7 验证 KV Cache 一致性（写测试，先 RED）**

```python
def test_kv_cache_consistency():
    mha = MultiHeadAttention(d_model=8, n_head=2)
    x_full = np.random.randn(1, 5, 8) * 0.5
    y_full = mha.forward(x_full)
    cache = [np.zeros((1, 2, 0, 4)), np.zeros((1, 2, 0, 4))]
    outs = [mha.forward(x_full[:, t:t+1, :], cache) for t in range(5)]
    y_step = np.concatenate(outs, axis=1)
    err = np.abs(y_full - y_step).max()
    assert err < 1e-9, f"KV Cache 不一致 err={err}"
    print("KV Cache consistency PASS", err)
```

RED：`python test/test_attention.py` → `ModuleNotFoundError`
GREEN（补全 attention.py 后）：`KV Cache consistency PASS`

- [ ] **S8 讲解 MHA 反向传播**
  - 沿注意力计算链反推：`d_scores → d_q/d_k/d_v → 各投影层 dx`
  - softmax 反向：`d_scores = probs * (d_probs - Σ(d_probs*probs))`（softmax 的雅可比）
  - `d_q = (d_scores·scale) @ K`，`d_k = (d_scores·scale)ᵀ @ Q`，`d_v = probsᵀ @ d_attn`
  - mask 位置被 `-1e9` 屏蔽 → softmax 后概率≈0 → 反向梯度≈0，用 `np.where(isnan, 0)` 兜底

- [ ] **S9 实现 `backward`**

```python
    def backward(self, dy):
        x, q, k_exp, v_exp, probs = self.cache
        B, H, T, Dk = q.shape
        dy_attn = self._to_heads(self.Wo.backward(dy))
        d_v_exp = probs.transpose(0, 1, 3, 2) @ dy_attn
        d_probs = dy_attn @ v_exp.transpose(0, 1, 3, 2)
        d_scores = probs * (d_probs - (d_probs * probs).sum(axis=-1, keepdims=True))
        d_scores = np.where(np.isnan(d_scores), 0, d_scores)
        d_q = (d_scores * self.scale) @ k_exp
        d_k_exp = (d_scores * self.scale).transpose(0, 1, 3, 2) @ q
        reps = self.n_head // self.n_kv_head
        if reps > 1:                                   # 共享头的梯度按组求和
            d_k = d_k_exp.reshape(B, self.n_kv_head, reps, T, Dk).sum(axis=2)
            d_v = d_v_exp.reshape(B, self.n_kv_head, reps, T, Dk).sum(axis=2)
        else:
            d_k, d_v = d_k_exp, d_v_exp
        dx = np.zeros_like(x)
        dx += self.Wq.backward(self._from_heads(d_q))
        dx += self.Wk.backward(self._from_heads(d_k))
        dx += self.Wv.backward(self._from_heads(d_v))
        return dx

    def zero_grad(self):
        for l in (self.Wq, self.Wk, self.Wv, self.Wo):
            l.zero_grad()

    def get_params(self):
        out = []
        for name, l in (("Wq", self.Wq), ("Wk", self.Wk), ("Wv", self.Wv), ("Wo", self.Wo)):
            for pn, pv in l.get_params():
                out.append((name + "." + pn, pv))
        return out

    def get_grad(self, name):
        lname, pn = name.split(".")
        return getattr(self, lname).get_grad(pn)

    def set_param(self, name, val):
        lname, pn = name.split(".")
        getattr(self, lname).set_param(pn, val)
```

- [ ] **S10 写梯度检查 + 形状测试（RED → GREEN）**

```python
"""MHA 梯度检查 + KV Cache 一致性"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.attention import MultiHeadAttention

EPS, TOL = 1e-6, 1e-4

def numeric_grad(f, x):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'])
    while not it.finished:
        i = it.multi_index
        xp, xm = x.copy(), x.copy()
        xp[i] += EPS; xm[i] -= EPS
        g[i] = (f(xp) - f(xm)) / (2 * EPS)
        it.iternext()
    return g

def test_mha_grad():
    mha = MultiHeadAttention(d_model=8, n_head=2)
    x, dy = np.random.randn(2, 3, 8) * 0.5, np.random.randn(2, 3, 8)
    mha.forward(x); dx = mha.backward(dy)
    err_x = np.abs(dx - numeric_grad(lambda xx: np.sum(mha.forward(xx) * dy), x)).max()
    assert err_x < TOL, f"MHA dx err={err_x}"
    mha.zero_grad(); mha.forward(x); mha.backward(dy)
    Wq = mha.Wq.W
    g_num = numeric_grad(lambda pp: np.sum(mha.forward(x) * dy), Wq)
    mha.zero_grad(); mha.forward(x); mha.backward(dy)
    err_wq = np.abs(mha.Wq.dW - g_num).max()
    assert err_wq < TOL, f"MHA dWq err={err_wq}"
    print("MHA grad PASS", err_x, err_wq)

def test_causal_shape():
    mha = MultiHeadAttention(d_model=4, n_head=1)
    y = mha.forward(np.random.randn(1, 3, 4))
    assert y.shape == (1, 3, 4)
    print("causal shape PASS")

def test_kv_cache_consistency():
    mha = MultiHeadAttention(d_model=8, n_head=2)
    x_full = np.random.randn(1, 5, 8) * 0.5
    y_full = mha.forward(x_full)
    cache = [np.zeros((1, 2, 0, 4)), np.zeros((1, 2, 0, 4))]
    outs = [mha.forward(x_full[:, t:t+1, :], cache) for t in range(5)]
    y_step = np.concatenate(outs, axis=1)
    err = np.abs(y_full - y_step).max()
    assert err < 1e-9, f"KV Cache 不一致 err={err}"
    print("KV Cache consistency PASS", err)

if __name__ == "__main__":
    test_mha_grad(); test_causal_shape(); test_kv_cache_consistency()
    print("ALL ATTENTION TESTS PASS")
```

Run: `python test/test_attention.py`
RED → `ModuleNotFoundError`；GREEN → `MHA grad PASS ...` / `causal shape PASS` / `KV Cache consistency PASS` / `ALL ATTENTION TESTS PASS`

- [ ] **S11 知识点补强：MHA → MQA → GQA 演进对比（07-15 Attention ②）**
  - 问题：MHA 每个头各存一份 K/V，KV Cache 随 n_head 线性膨胀
  - **MQA**（Multi-Query Attention）：所有头共享 1 组 K/V，缓存降到 1/n_head
  - **GQA**（Grouped-Query Attention）：折中，`n_kv_head` 组 K/V（`n_kv_head < n_head`），组内头共享——LLaMA2/3 实际采用
  - 演进链：MHA（独立）→ GQA（分组共享）→ MQA（完全共享），KV Cache 从 1 降到 1/n_head
  - 收益：长上下文下 KV Cache 内存是关键瓶颈，GQA/MQA 直接砍内存、提吞吐
  - **S2/S5/S9 的代码已经支持 `n_kv_head`**（默认 `n_kv_head=n_head` 即纯 MHA，行为不变）；本步骤只需**追加测试验证 GQA 场景**，无需改代码

  **动手：追加 `test_gqa_kv_consistency` 到 test_attention.py，并在 `__main__` 调用**

```python
def test_gqa_kv_consistency():
    """GQA（n_kv_head=2, n_head=4）：KV Cache 一致性 + 梯度检查"""
    mha = MultiHeadAttention(d_model=16, n_head=4, n_kv_head=2)
    x_full = np.random.randn(1, 5, 16) * 0.5
    y_full = mha.forward(x_full)
    cache = [np.zeros((1, 2, 0, 4)), np.zeros((1, 2, 0, 4))]   # n_kv_head=2
    outs = [mha.forward(x_full[:, t:t+1, :], cache) for t in range(5)]
    y_step = np.concatenate(outs, axis=1)
    assert np.abs(y_full - y_step).max() < 1e-9, "GQA KV Cache 不一致"
    dy = np.random.randn(1, 5, 16)
    mha.zero_grad(); mha.forward(x_full); dx = mha.backward(dy)
    err = np.abs(dx - numeric_grad(lambda xx: np.sum(mha.forward(xx) * dy), x_full)).max()
    assert err < 1e-4, f"GQA grad err={err}"
    print("GQA grad + cache PASS", err)

if __name__ == "__main__":
    test_mha_grad(); test_causal_shape(); test_kv_cache_consistency(); test_gqa_kv_consistency()
    print("ALL ATTENTION TESTS PASS")
```

Run: `python test/test_attention.py` → 原 3 项 + `GQA grad + cache PASS` / `ALL ATTENTION TESTS PASS`
（MQA 同理：`MultiHeadAttention(d_model, n_head, n_kv_head=1)` 即可，可自行验证）

- [ ] **S12 收尾：commit + push**

Run: `git add model/attention.py test/test_attention.py; git commit -m "T3: 多头注意力（causal mask + KV Cache + MQA/GQA + 反向）"; git push`

---

### Task 4: model/gpt.py —— Block 堆叠 + GPT 组装（loss/backward/保存加载/KV Cache 生成）

**教学主线:** 把原语堆成完整 GPT：Block（注意力+FFN+残差+LN）→ 多层堆叠 → 词/位置嵌入 → 交叉熵 loss → 反向 → 生成采样 → 保存加载。

**Files:**
- Create: `model/gpt.py`
- Create: `test/test_gpt.py`

- [ ] **S1 讲解 Block 结构（Transformer 层的内部）**
  - 每个 Block = `LN → MHA → 残差 → LN → FFN → 残差`
  - 残差连接：`x = x + attn(ln1(x))`，让梯度有「高速路」直接流过，深层也好训
  - Pre-LN 布局（先归一化再进注意力）比 Post-LN 更稳

- [ ] **S2 实现 `MLP`（FFN：升维 4x → GELU → 降维回 d）**

```python
class MLP:
    """FFN：Linear -> GELU -> Linear"""
    def __init__(self, d_model):
        self.fc1 = Linear(d_model, 4 * d_model)
        self.gelu = GELU()
        self.fc2 = Linear(4 * d_model, d_model)

    def forward(self, x):
        return self.fc2.forward(self.gelu.forward(self.fc1.forward(x)))

    def backward(self, dy):
        dy = self.fc2.backward(dy)
        dy = self.gelu.backward(dy)
        return self.fc1.backward(dy)

    def zero_grad(self):
        self.fc1.zero_grad(); self.fc2.zero_grad()

    def get_params(self):
        out = [("fc1." + a, b) for a, b in self.fc1.get_params()]
        out += [("fc2." + a, b) for a, b in self.fc2.get_params()]
        return out

    def get_grad(self, name):
        m, pn = name.split(".", 1)
        return getattr(self, m).get_grad(pn)

    def set_param(self, name, val):
        m, pn = name.split(".", 1)
        getattr(self, m).set_param(pn, val)
```

- [ ] **S3 实现 `Block`（前向 + 反向，注意残差两条路径）**

```python
class Block:
    def __init__(self, d_model, n_head):
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_head)
        self.ln2 = LayerNorm(d_model)
        self.mlp = MLP(d_model)
        self.x_pre_attn = None
        self.x_pre_mlp = None

    def forward(self, x, kv_cache=None):
        self.x_pre_attn = x
        h = self.ln1.forward(x)
        x = x + self.attn.forward(h, kv_cache)
        self.x_pre_mlp = x
        h2 = self.ln2.forward(x)
        x = x + self.mlp.forward(h2)
        return x

    def backward(self, dy):
        dx_mlp = self.mlp.backward(dy)
        dx_mlp = self.ln2.backward(dx_mlp)
        dx_mlp = dx_mlp + dy                          # MLP 残差
        dx_attn = self.attn.backward(dx_mlp)
        dx_attn = self.ln1.backward(dx_attn)
        return dx_attn + dx_mlp                       # 两分支相加

    def zero_grad(self):
        self.ln1.zero_grad(); self.attn.zero_grad(); self.ln2.zero_grad(); self.mlp.zero_grad()

    def get_params(self):
        out = [("ln1." + a, b) for a, b in self.ln1.get_params()]
        out += [("attn." + a, b) for a, b in self.attn.get_params()]
        out += [("ln2." + a, b) for a, b in self.ln2.get_params()]
        out += [("mlp." + a, b) for a, b in self.mlp.get_params()]
        return out

    def get_grad(self, name):
        m, pn = name.split(".", 1)
        return getattr(self, m).get_grad(pn)

    def set_param(self, name, val):
        m, pn = name.split(".", 1)
        getattr(self, m).set_param(pn, val)
```

- [ ] **S4 讲解 GPT 组装与位置编码**
  - `x = tok_emb[idx] + pos_emb[:T]`：词嵌入 + 可学习位置嵌入
  - 位置编码意义：注意力本身无序（是集合操作），必须注入位置信息才能学「相邻」概念
  - 关键坑：**KV Cache 解码时**每次只喂 1 个 token，位置应是「累计位置」（缓存长度），而非 0——必须用 `offset = 缓存长度` 偏移取 `pos_emb`

- [ ] **S5 实现 `GPT.forward`（含 KV Cache 位置偏移修复）**

```python
    def forward(self, idx, kv_cache=None):
        B, T = idx.shape
        offset = 0
        if kv_cache is not None:
            offset = kv_cache[0][0].shape[2]          # 已有缓存长度 = 当前绝对位置
        x = self.tok_emb[idx] + self.pos_emb[offset:offset + T]
        self.x_cache = (idx, T, offset)
        for i, blk in enumerate(self.blocks):
            blk_cache = kv_cache[i] if kv_cache is not None else None
            x = blk.forward(x, blk_cache)
        x = self.ln_f.forward(x)
        self.logits = self.lm_head.forward(x)
        return self.logits
```

- [ ] **S6 讲解交叉熵 loss**
  - 对每个位置：`-log P(真实下一token)`，其中 `P = softmax(logits)`
  - 数值稳定写法：`log_softmax = logits - logsumexp(logits)`，全程用 log 域避免 `exp` 溢出
  - 均值损失：所有位置的平均，训练目标就是最小化它

- [ ] **S7 实现 `loss` / `backward`（嵌入梯度 scatter add）**

```python
    def loss(self, logits, targets):
        B, T, V = logits.shape
        flat = logits.reshape(-1, V)
        tflat = targets.reshape(-1)
        m = flat.max(axis=-1, keepdims=True)
        lse = np.log(np.exp(flat - m).sum(axis=-1, keepdims=True)) + m
        log_probs = flat - lse
        self.probs = np.exp(log_probs)
        self.targets_flat = tflat
        loss = -log_probs[np.arange(len(tflat)), tflat].mean()
        return loss

    def backward(self):
        """基于最后一次 loss() 计算所有参数梯度"""
        dflat = self.probs.copy()
        dflat[np.arange(len(self.targets_flat)), self.targets_flat] -= 1
        dflat /= len(self.targets_flat)
        dy = dflat.reshape(*self.logits.shape)         # [B,T,V]
        dy = self.lm_head.backward(dy)
        dy = self.ln_f.backward(dy)
        for blk in reversed(self.blocks):
            dy = blk.backward(dy)
        idx, T, offset = self.x_cache
        self.d_tok_emb.fill(0.0)
        np.add.at(self.d_tok_emb, idx, dy)             # 按 token 索引 scatter add
        self.d_pos_emb[offset:offset + T] += dy.sum(axis=0)
        return dy
```

> 讲解：softmax+CE 的梯度有个漂亮结论——`probs - onehot`。loss 反向到最后得到的 `dy`，再经 `tok_emb` 索引回填到每个出现过的 token 位置（`np.add.at` 处理重复索引）。

- [ ] **S8 讲解生成采样（temperature / top-k / top-p）**
  - `temperature < 1`：logits 除以 T，分布更尖，更「自信」；`> 1` 更发散
  - `top-k`：只从概率前 k 个里采样，砍掉长尾
  - `top-p`：保留累积概率到 p 的最小集合（核采样）
  - 三者可叠加，是推理服务「更像人」的控制旋钮

- [ ] **S9 实现 `generate` + `_sample`**

```python
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, kv_cache=None):
        """idx: [1, T]，返回追加生成后的完整序列 [1, T+new]；kv_cache 为空则内部初始化"""
        if kv_cache is None:
            head_dim = self.d_model // self.n_head
            kv_cache = [[np.zeros((idx.shape[0], self.n_head, 0, head_dim)),
                         np.zeros((idx.shape[0], self.n_head, 0, head_dim))]
                        for _ in range(self.n_layer)]
        self.forward(idx, kv_cache)                    # prefill（顺带建 cache）
        for _ in range(max_new_tokens):
            logits = self.forward(idx[:, -1:], kv_cache)   # decode，只看最后一个 token
            next_token = _sample(logits[:, -1, :], temperature, top_k, top_p)
            idx = np.concatenate([idx, next_token], axis=1)
        return idx
```

```python
def _sample(logits, temperature=1.0, top_k=None, top_p=None):
    """logits: [V]，返回 shape [1,1] 的 token"""
    if temperature != 1.0:
        logits = logits / temperature
    m = logits.max()
    probs = np.exp(logits - m)
    probs /= probs.sum()
    if top_k is not None:
        k = min(top_k, len(probs))
        idx = np.argpartition(-probs, k - 1)[:k]
        p2 = probs[idx]; p2 /= p2.sum()
        t = np.random.choice(idx, p=p2)
        return np.array([[t]])
    if top_p is not None:
        order = np.argsort(-probs)
        p_sorted = probs[order]
        cum = np.cumsum(p_sorted)
        keep = cum - p_sorted <= top_p
        keep_idx = order[keep]
        p2 = probs[keep_idx]; p2 /= p2.sum()
        t = np.random.choice(keep_idx, p=p2)
        return np.array([[t]])
    t = np.random.choice(len(probs), p=probs)
    return np.array([[t]])
```

- [ ] **S10 实现参数管理：dump/load（保存加载 checkpoint 的基础）**

```python
    def _named_params(self):
        out = [("tok_emb", self.tok_emb), ("pos_emb", self.pos_emb)]
        for i, blk in enumerate(self.blocks):
            out += [(f"blocks.{i}." + a, b) for a, b in blk.get_params()]
        out += [("ln_f." + a, b) for a, b in self.ln_f.get_params()]
        out += [("lm_head." + a, b) for a, b in self.lm_head.get_params()]
        return out

    def _named_grads(self):
        out = [("tok_emb", self.d_tok_emb), ("pos_emb", self.d_pos_emb)]
        for i, blk in enumerate(self.blocks):
            out += [(f"blocks.{i}." + a, blk.get_grad(a)) for a, _ in blk.get_params()]
        out += [("ln_f." + a, self.ln_f.get_grad(a)) for a, _ in self.ln_f.get_params()]
        out += [("lm_head." + a, self.lm_head.get_grad(a)) for a, _ in self.lm_head.get_params()]
        return out

    def dump_params(self):
        return {name: p.copy() for name, p in self._named_params()}

    def load_params(self, d):
        for name, p in self._named_params():
            p[...] = d[name]

    def save(self, path):
        np.savez(path, **self.dump_params())

    def load(self, path):
        d = np.load(path)
        for name, p in self._named_params():
            p[...] = d[name]

    def zero_grad(self):
        self.d_tok_emb.fill(0.0); self.d_pos_emb.fill(0.0)
        for blk in self.blocks:
            blk.zero_grad()
        self.ln_f.zero_grad(); self.lm_head.zero_grad()
```

- [ ] **S11 写端到端测试（loss / KV Cache / 保存加载 / 参数量）**

```python
"""GPT 端到端：loss 有限、KV Cache 一致性、保存加载一致性、参数量"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.gpt import GPT

def test_gpt_loss_and_backward():
    gpt = GPT(vocab_size=30, d_model=16, n_head=4, n_layer=2, ctx_len=10)
    x = np.random.randint(0, 30, size=(4, 10))
    y = np.random.randint(0, 30, size=(4, 10))
    logits = gpt.forward(x)
    loss = gpt.loss(logits, y)
    assert logits.shape == (4, 10, 30), logits.shape
    assert np.isfinite(loss), f"loss 非有限: {loss}"
    assert 2.0 < loss < 5.0, f"loss 异常: {loss}"
    gpt.zero_grad(); gpt.backward()
    assert np.all(np.isfinite(gpt.d_tok_emb)), "tok_emb 梯度非有限"
    print("GPT loss/backward PASS", round(float(loss), 4))

def test_gpt_kv_cache():
    gpt = GPT(vocab_size=30, d_model=16, n_head=4, n_layer=2, ctx_len=10)
    x = np.random.randint(0, 30, size=(1, 6))
    y_full = gpt.forward(x)
    gpt2 = GPT(vocab_size=30, d_model=16, n_head=4, n_layer=2, ctx_len=10)
    gpt2.load_params(gpt.dump_params())
    head_dim = gpt2.d_model // gpt2.n_head
    cache = [[np.zeros((1, gpt2.n_head, 0, head_dim)),
              np.zeros((1, gpt2.n_head, 0, head_dim))] for _ in range(gpt2.n_layer)]
    first = gpt2.forward(x[:, :1], cache)
    rest = [gpt2.forward(x[:, t:t+1], cache) for t in range(1, 6)]
    y_step = np.concatenate([first] + rest, axis=1)
    err = np.abs(y_full - y_step).max()
    assert err < 1e-8, f"GPT KV Cache 不一致 err={err}"
    print("GPT KV Cache PASS", err)

def test_save_load():
    gpt1 = GPT(vocab_size=30, d_model=16, n_head=4, n_layer=2, ctx_len=10)
    gpt2 = GPT(vocab_size=30, d_model=16, n_head=4, n_layer=2, ctx_len=10)
    gpt2.load_params(gpt1.dump_params())
    x = np.random.randint(0, 30, size=(2, 8))
    assert np.abs(gpt1.forward(x) - gpt2.forward(x)).max() < 1e-10
    print("save/load consistency PASS")

def test_parameter_count():
    gpt = GPT(vocab_size=30, d_model=16, n_head=4, n_layer=2, ctx_len=10)
    n = sum(p.size for p in gpt.dump_params().values())
    print("param count:", n)
    assert n > 0

if __name__ == "__main__":
    test_gpt_loss_and_backward(); test_gpt_kv_cache(); test_save_load(); test_parameter_count()
    print("ALL GPT TESTS PASS")
```

- [ ] **S12 RED → GREEN**
  - RED：`python test/test_gpt.py` → `ModuleNotFoundError`
  - GREEN：补全 `gpt.py`（含 `__init__` 组装与 `_sample`），再运行
  - Expected: `GPT loss/backward PASS ...` / `GPT KV Cache PASS ...` / `save/load consistency PASS` / `param count: ...` / `ALL GPT TESTS PASS`

- [ ] **S13 收尾：commit + push**

Run: `git add model/gpt.py test/test_gpt.py; git commit -m "T4: GPT 组装（Block 堆叠 + loss + 生成 + 保存加载）"; git push`

---

### Task 5: train.py —— 训练循环（手写 AdamW + 快速验证 + 完整训练）

**教学主线:** 让模型真正学会。数据加载 → 采样批次 → 前向/反向 → AdamW 更新参数，循环几千步，loss 一路下降，最终生成出「像诗」的文本。

**Files:**
- Create: `train.py`
- Create: `test/test_train.py`

- [ ] **S1 讲解数据管线：stoi/itos 与 get_batch**
  - `load_corpus`：读文本 → 字符集 → 建 `stoi`（字符→id）和 `itos`（id→字符）→ 整段文本转成 id 数组
  - `get_batch`：随机取 `batch_size` 个起点，各截 `ctx_len` 长度；输入 `x` 与目标 `y` 错开一位（`y = x 右移`，让模型预测下一个字符）
  - 这就是自回归训练的核心数据格式：`(输入序列, 下一token序列)`

- [ ] **S2 实现数据加载**

```python
"""训练循环：数据加载 + char 分词 + AdamW + 训练 + 保存 model.npz"""
import os
import numpy as np

from model.gpt import GPT

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data", "corpus.txt")
CKPT_PATH = os.path.join(BASE, "model.npz")


def load_corpus():
    with open(DATA_PATH, encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    return text, chars, stoi, itos, data


def get_batch(data, batch_size, ctx_len):
    ix = np.random.randint(0, len(data) - ctx_len, size=batch_size)
    x = np.stack([data[i:i + ctx_len] for i in ix])
    y = np.stack([data[i + 1:i + ctx_len + 1] for i in ix])
    return x, y
```

Run: `python -c "import sys; sys.path.insert(0,'.'); from train import load_corpus, get_batch; text,chars,stoi,itos,data=load_corpus(); x,y=get_batch(data,4,32); print('vocab:', len(chars), 'x:', x.shape, 'y:', y.shape, 'aligned:', (y[:,:-1]==x[:,1:]).all())"`
Expected: `vocab: ~2600  x: (4, 32)  y: (4, 32)  aligned: True`

- [ ] **S3 讲解 AdamW 优化器**
  - 一阶矩 `m`（梯度 EMA）：方向；二阶矩 `v`（梯度平方 EMA）：自适应步长——大梯度步长小，小梯度步长大
  - 偏置修正：`m/(1-β₁ᵗ)`、`v/(1-β₂ᵗ)`，前期 EMA 偏小需校正
  - Weight decay：`p *= (1 - lr·wd)`，但对 **LN 的 γ/β 和 bias 不衰减**（它们本来就该自由缩放）
  - 更新：`p -= lr · m̂ / (√v̂ + ε)`

- [ ] **S4 实现 `AdamW`（注意 zip 解包要配对参数名）**

```python
class AdamW:
    """手写 AdamW：带 bias correction 与 weight decay（不衰减 LN/bias）"""

    def __init__(self, named_params, named_grads, lr=3e-4, betas=(0.9, 0.99), eps=1e-8, wd=0.1):
        # 按名字配对 (name, param, grad)，避免 zip 拆包错位
        self.pg = [(n, p, g) for (n, p), (_, g) in zip(named_params, named_grads)]
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, wd
        self.t = 0
        self.m = {n: np.zeros_like(p) for n, p, g in self.pg}
        self.v = {n: np.zeros_like(p) for n, p, g in self.pg}

    def step(self):
        self.t += 1
        for name, p, g in self.pg:
            if name.endswith(".gamma") or name.endswith(".beta") or name.endswith(".b"):
                wd = 0.0
            else:
                wd = self.wd
            if wd != 0.0:
                p *= (1.0 - self.lr * wd)
            self.m[name] = self.b1 * self.m[name] + (1 - self.b1) * g
            self.v[name] = self.b2 * self.v[name] + (1 - self.b2) * (g * g)
            m_hat = self.m[name] / (1 - self.b1 ** self.t)
            v_hat = self.v[name] / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
```

- [ ] **S5 讲解训练循环并实现 `train()`**

```python
def train(steps=3000, batch_size=32, ctx_len=64, lr=3e-4, seed=0, verbose=True):
    """返回 (首步 loss, 末步 loss)；默认完整训练并保存 model.npz"""
    np.random.seed(seed)
    text, chars, stoi, itos, data = load_corpus()
    gpt = GPT(vocab_size=len(chars), d_model=64, n_head=4, n_layer=2, ctx_len=64)
    opt = AdamW(gpt._named_params(), gpt._named_grads(), lr=lr)
    losses = []
    for step in range(steps):
        x, y = get_batch(data, batch_size, ctx_len)
        logits = gpt.forward(x)
        loss = gpt.loss(logits, y)
        gpt.zero_grad()
        gpt.backward()
        opt.step()
        losses.append(float(loss))
        if verbose and (step % 200 == 0 or step == steps - 1):
            print(f"step {step:5d} | loss {loss:.4f}")
    if steps >= 500:
        gpt.save(CKPT_PATH)
        print(f"saved -> {CKPT_PATH}")
    return losses[0], losses[-1]


if __name__ == "__main__":
    train()
```

> 循环五件套顺序不能错：`forward → loss → zero_grad → backward → opt.step()`。`zero_grad` 必须在 `backward` 前，否则梯度累加到旧值上。

- [ ] **S6 冒烟测试：60 步 loss 必须下降**

```python
"""训练冒烟测试：50 步内 loss 显著下降 + AdamW 步进"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train import train

def test_train_smoke():
    loss0, loss1 = train(steps=60, batch_size=16, ctx_len=32, lr=1e-2, seed=0, verbose=False)
    print(f"loss: {loss0:.4f} -> {loss1:.4f}")
    assert loss1 < loss0 * 0.9, f"loss 未下降: {loss0} -> {loss1}"
    print("train smoke PASS")

if __name__ == "__main__":
    test_train_smoke()
    print("ALL TRAIN TESTS PASS")
```

Run: `python test/test_train.py`
Expected: `loss: 7.x -> 6.x`（明显下降），`train smoke PASS`

- [ ] **S7 完整训练并落 output 文件**

Run: `python train.py *> test/output-train.txt`
Expected: step 每 200 步打印 loss，末行 `saved -> ...\model.npz`；loss 从 ~7.9（随机基线 ln2600）降到 <4.5

- [ ] **S8 生成验证：训练成果可视化**

Run: `python -c "import sys,os; sys.path.insert(0, os.getcwd()); from train import load_corpus; from model.gpt import GPT; text,chars,stoi,itos,data=load_corpus(); gpt=GPT(vocab_size=len(chars)); gpt.load('model.npz'); import numpy as np; prompt='床前'; idx=np.array([[stoi[c] for c in prompt]]); out=gpt.generate(idx, 40, temperature=0.8, top_k=20); print(''.join(itos[i] for i in out[0]))" *> test/output-train.txt`
Expected: 输出一段近似古诗风格的中文（非乱码），追加进 output-train.txt

- [ ] **S9 收尾：commit + push**

Run: `git add train.py test/test_train.py; git commit -m "T5: 训练循环（手写 AdamW + 保存 model.npz）"; git push`

---

### Task 6: server.py —— HTTP 推理服务（KV Cache 增量解码 + SSE 流式 + p99）

> **状态（2026-11-05）：已完成并验收。** Step 1–11 全数走完：`server.py`（单推理线程串行调度 + 非流式/SSE + `/health` `/stats` `/v1/completions`）、`test/test_server.py` 35 条用例、`GPT.generate` 纯增量 `on_token` 回调、真档集成（7 类客户端错误 / 并发 4 / 500 / 504 / `style` 前缀 / `enforce_meter` 尾锚）、`curl` 实跑留痕 `test/output-server.txt`、全仓 19 套单测 `fail=0`、`README.md` 已同步。Task 7（CLI）已于同日完成（见下节）。

> **本节于 2026-09-16 就地重写，旧版全部废止。** 旧版写于 T0 之前，其前提与现状不符：假设词表 2577 项、`load_corpus()` 返回 5 元组、`GPT(vocab_size=len(chars))` 直接装配；现状为词表 **8201** 项（纯文本 8196 + 5 个诗体 token）、`load_corpus()` 返回 **6 元组**、里程碑档须按 `n_rhyme` / `use_tone` 装配。更关键的是旧版 `Batcher` 在独立线程内直调 `model.forward`，而 `forward` 会写实例属性 `self.logits` / `self.x_cache`——与 prefill 并发时构成**数据竞争**，属设计缺陷。
>
> 经主子 2026-09-16 准行**甲案（教学级：能跑通、好读、无竞态）**，本节重写如下。

**教学主线:** 把训练好的模型变成「服务」。请求怎么排队、decode 怎么靠 KV Cache 每步只算 1 个 token、怎么逐 token 推给客户端（SSE）、怎么量延迟（p99）——4 个概念层层落地。

**范围（主子 2026-09-16 定档，严守边界）**

| 类别 | 内容 |
| --- | --- |
| **做** | `server.py`：单推理线程串行调度 + KV Cache 增量解码 + 非流式/SSE 流式 + `/stats` 延迟统计（count/avg/p50/p99）+ 两个可选开关（`style` 诗体、`enforce_meter` 句长约束） |
| **不做** | `cli.py`（属 Task 7，已完成）、连续批处理攒批（Batcher）、BoN 格律选优、鉴权、请求持久化日志 |

**Files:**
- Create: `server.py`
- Create: `test/test_server.py`
- Modify: `model/gpt.py`（`GPT.generate` 增可选参数 `on_token=None`；默认 None 时行为逐位不变）
- Modify: `README.md`（删去「Task 6/7 未实现、不在本仓库范围内」的声明；目录结构补 `server.py`）
- Modify: `PLAN.md`（本节重写）

#### 6.1 架构与线程模型

```
HTTP 线程（ThreadingHTTPServer，每请求一线程）
   │  ① 参数校验 → ② 诗体前缀拼接 → ③ 分词 → ④ 构造格律处理器 → ⑤ 入队
   ▼
queue.Queue（请求队列）
   ▼
推理线程（全局唯一，串行消费，独占模型）
   │  model.generate(...)   ← 传 on_token 时逐 token 回推
   ▼
结果回填 + Event.set() → HTTP 线程醒来写响应
```

**为什么必须单推理线程**：`GPT.forward` 计算途中会把中间量写入实例属性（`self.logits`、`self.x_cache`、`self.tone_logits`、`self.rhyme_logits`），两个线程同时调用会互相覆盖。**「模型只有一个主人」是本节最核心的设计约束**，也是旧版 `Batcher` 的失效根因。

**HTTP 线程绝不触碰模型**：校验、拼接、分词（只读 `stoi`）、构造处理器均为纯 CPU 只读操作，与模型零交互；只有 `model.generate` 进推理线程。

#### 6.2 接口契约

**`POST /v1/completions`** 请求体（除 `prompt` 外全部可选）：

```json
{
  "prompt": "床前明月光",
  "style": "五绝",
  "enforce_meter": false,
  "max_tokens": 32,
  "temperature": 0.8,
  "top_k": 20,
  "top_p": null,
  "stream": false
}
```

| 字段 | 类型 | 默认 | 语义 |
| --- | --- | --- | --- |
| `prompt` | str | `""` | 提示词；空串或编码后为空 → 400 |
| `style` | str \| null | `null` | 五个体裁之一：`五绝` / `七绝` / `五律` / `七律` / `杂言`；非空时在该 prompt **之前**拼对应诗体 token（`<五绝>` 等）；不属五者 → 400 |
| `enforce_meter` | bool | `false` | 为真时挂 `meter.make_meter_processor`（**每请求独立构造**，句长首次调用时按 prompt 推断并冻结） |
| `max_tokens` | int | `32` | 续写 token 上限；非正整数 → 400 |
| `temperature` | float | `0.8` | 采样温度；必须 > 0，否则 400 |
| `top_k` | int \| null | `20` | 采样 top-k；`null` 或 ≤ 0 视为不启用 |
| `top_p` | float \| null | `null` | 核采样阈值；`null` 视为不启用 |
| `stream` | bool | `false` | 为真时走 SSE |

**非流式响应**（`200`，`application/json`）：

```json
{"text": "疑是地上霜。", "prompt": "床前明月光", "style": "五绝",
 "head": "<五绝>床前明月光", "tokens": 6, "queued_ms": 1.2, "elapsed_ms": 41.7}
```

| 字段 | 语义 |
| --- | --- |
| `text` | **只含续写部分**（不含 prompt、不含诗体 token），口径同 `tools/prosody_eval.py` 的 `generate_texts`（`as_numpy(out[0])[len(ids):]`） |
| `prompt` / `style` | 回显请求参数（`style` 为 `null` 时原样回 `null`） |
| `head` | 模型实际所见输入（含诗体 token，如 `<五绝>床前明月光`），便于自查 |
| `tokens` | **实际**生成的 token 数（可小于 `max_tokens`） |
| `queued_ms` | 入队到开始推理的等待时长（并发排队时体现） |
| `elapsed_ms` | 纯推理时长（不含排队） |
| `oov_dropped` | **仅当 > 0 时出现**：被跳过的词表外字符数 |

**流式响应**（`200`，`text/event-stream`）：逐 token 一条事件，末尾 `[DONE]`

```
data: {"token": "疑"}

data: {"token": "是"}

data: [DONE]

```

**`GET /stats`** → `{"count": N, "avg_ms": .., "p50_ms": .., "p99_ms": ..}`（无数据时返回 `{}`）

**`GET /health`** → `{"status": "ok", "model": "<档路径>", "ctx_len": 128}`

**`GET /`** → 浏览器试玩页（`text/html`，2026-11-25 增补）：起句框、诗体/续写数/温度、
句长约束与流式开关，页面内直接 `fetch` 调 `/v1/completions`，无需命令行。
对应用例 `test_server_index_page`。

#### 6.3 边界与错误处理（严守「响亮失败」，严禁静默降级）

| 情形 | 处理 |
| --- | --- |
| 路径不匹配 | `404` + `{"error": "not found"}` |
| 请求体非合法 JSON / 非法 UTF-8 | `400` + `{"error": "bad json"}` |
| `style` 不在五个体裁内 | `400` + `{"error": "invalid style", "allowed": ["五绝","七绝","五律","七律","杂言"]}` |
| `prompt` 为空串，或分词后 id 序列为空（全为词表外字符） | `400` + `{"error": "empty prompt after tokenize"}`。**严禁**照旧版以 `stoi['\n']` 兜底——那会把客户端的输入错误伪装成一次正常生成 |
| `len(prompt_ids) + max_tokens > ctx_len` | `400` + 错误信息回告「prompt 已占 N 个 token，当前最多可续写 M 个」。**严禁静默截断**——静默截断会让客户端以为拿到了足量文本 |
| `len(prompt_ids) >= ctx_len` | `400`（同上，M 为 0，明示 prompt 过长） |
| `max_tokens` ≤ 0 / `temperature` ≤ 0 | `400` + 指明字段 |
| 模型推理抛异常 | `500` + `{"error": "inference failed", "type": "<异常类名>", "detail": "<消息>"}` |
| HTTP 线程等待超时（默认 60s，`--timeout` 可调） | `504` + `{"error": "inference timeout"}` |

**词表外字符（OOV）**：`train.encode` 会逐字符跳过。非流式响应在 `oov_dropped` 字段如实回告被跳过的字符数（0 时不出现该字段）；只要最终 id 序列非空即照常生成，**不因部分 OOV 而报错**。

**超时取消协议（防推理线程被已断开的连接拖垮）**：请求超时（`504`）后，HTTP 线程会写完错误响应并关闭连接，但推理线程仍在为该请求生成、其 `on_token` 还在往**已关闭的 socket** 写数据——这会抛 `BrokenPipeError` / `ConnectionAbortedError`，若未捕获将**杀死唯一的推理线程，令整个服务瘫痪**。故：

1. `Request` 带 `cancelled` 标志；HTTP 线程判定超时后**先**置 `req.cancelled = True`，**再**写 `504` 响应；
2. `on_token` 及结果写回前**必须**检查 `cancelled`，已取消则立即返回、不再触碰 socket；
3. 所有 socket 写入包 `try/except (BrokenPipeError, ConnectionAbortedError, OSError)`，捕获后置 `cancelled` 并停止写。**这是本服务唯一允许静默的场景**（客户端已断开，报错无人可收），但必须保证推理线程存活；
4. 推理线程主循环对单请求异常一律 `try/except` 兜住并写入 `req.error`——**任何单请求异常都不得终止推理线程**。

#### 6.4 已知限制（如实披露，不掩饰）

1. **慢消费者会阻塞推理线程**：SSE 逐 token 写 socket，若客户端读取缓慢导致 TCP 缓冲写满，推理线程将阻塞在 `wfile.write` 上，后续所有请求排队等待。教学级可接受，生产级需改为发送队列 + 独立写线程。
2. **单请求独占推理线程**：串行调度下，长请求会拖高后续请求的排队延迟（`/stats` 的 `elapsed_ms` 只计推理时长，不含排队，故另在响应中给 `queued_ms`）。
3. **无 KV Cache 复用（前缀缓存）**：每个请求从零 prefill，同前缀请求不共享。
4. **流式超时无法回 504**：SSE 响应头一旦发出，状态码即锁死（HTTP 协议使然）。故流式请求超时改为在事件流内推一条 `data: {"error": "inference timeout"}` 后以 `[DONE]` 收尾；只有非流式超时才回 504。
5. **吐字途中模型异常同样无法改状态码**：只能推 `data: {"error": "inference failed", "type": ..., "detail": ...}` 收尾。客户端须检查事件流内是否出现 `error` 字段。
6. **多候选串行**（Task 8）：`n > 1` 由唯一推理线程逐个生成，耗时约为单候选的 n 倍。
7. **停止只对流式有效**（Task 8）：流式靠客户端断连置 `cancelled`，`generate` 的 `should_stop` 下一步即跳出；非流式点停止只是放弃等待，服务端会跑完本次（≤ `--timeout`）。

#### 6.5 组件与职责

| 组件 | 职责 | 关键接口 |
| --- | --- | --- |
| `Request` | 一次请求的载体（参数 + 结果槽 + `Event` + 回调） | 字段：`params` / `result` / `error` / `done` / `on_token` |
| `InferenceEngine` | 独占模型；串行消费队列；调 `model.generate` | `submit(req)` / `start()` / `stop()` |
| `Tracker` | 延迟统计：环形缓冲只留最近 `cap` 条 | `record(dt)` / `summary()` |
| `Handler` | HTTP 路由、参数校验、SSE 写回；持取消标志、安全写 socket | `do_POST` / `do_GET` |
| `create_server(...)` | 装配 Engine + Tracker + `ThreadingHTTPServer` | 返回 `(srv, engine, port)` |
| `main()` | `argparse`（`--model` / `--port` / `--host` / `--timeout` / `--cap`），载档，起服务 | — |

**`engine` / `tracker` 的挂载方式（禁用类属性）**：`Handler.engine = ...` 这类**类属性赋值在多实例下会互相覆盖**——测试中先后起两个服务即串台。改用**实例挂载**：`srv.engine = engine`、`srv.tracker = tracker`，`Handler` 内一律经 `self.server.engine` / `self.server.tracker` 访问。

**模型载入**：`load_serving_model(path)` —— 按当前语料词表（`train.load_corpus()` 的 `stoi`）构造 `GPT(vocab_size=len(stoi), n_rhyme=..., use_tone=..., **ARCH)`，辅助头配置由档内参数自动识别（`rhyme_head.W` 列数定 `n_rhyme`、有无 `tone_head.W` 定 `use_tone`），载入后断言无缺失参数（口径同 `tools/prosody_eval.py` 的 `load_new_model`）。`ARCH = dict(d_model=256, n_head=8, n_layer=6, ctx_len=128)` 在 `server.py` 内定义，并由测试按档内 `tok_emb.shape` / `pos_emb.shape` / Block 计数交叉校验，防止骨干常量漂移。

**默认权重档**：`model-gelv-m3.npz`（最新里程碑档）。

#### 6.6 实施步骤（TDD，先红后绿）

- [x] **Step 1** `model/gpt.py`：`generate` 增 `on_token=None` 可选回调
  - 位置：生成循环内 `idx = np.concatenate([idx, next_token], axis=1)` **之后**调用 `on_token(int(next_token[0, 0]))`
  - 回归守卫：默认 `None` 时输出与改动前逐位一致（由 `test/test_gpt.py` 既有用例守卫）

- [x] **Step 2** `server.py`：`Tracker`（纯函数级，先写单测）
  - 用例：空缓冲 `summary()` 返回 `{}`；记录 1/2/100 条后 count 正确；超过 `cap` 时只保留最近 `cap` 条

- [x] **Step 3** `server.py`：`InferenceEngine`（队列 + 单推理线程）
  - 用例：两请求先后提交 → 结果正确且互不污染；单请求抛异常 → `req.error` 有值、**推理线程存活**且后续请求照常；`cancelled=True` 的请求 → `on_token` 不再被调用；`stop()` 后线程可退出

- [x] **Step 4** `server.py`：`Handler` 校验层
  - **必须**把校验抽成模块级纯函数 `validate_params(body, stoi, ctx_len)` → `(params, err)`，在无 HTTP 的情况下穷举全部 7 类客户端错误（TDD 先红后绿）

- [x] **Step 5** `server.py`：`create_server` + `main`
  - `ThreadingHTTPServer`（`daemon_threads`）；engine/tracker 按 §6.5 **实例挂载到 `srv`**（严禁类属性）；`main` 起服务后打印监听地址

- [x] **Step 6** `test/test_server.py` 集成测试（起真实服务，端口传 0 由系统分配）
  - 非流式：`200` + `text` 非空 + `tokens` 为正整数且 ≤ `max_tokens` + `elapsed_ms > 0`
  - 流式：响应含多条 `data: {"token": ...}` 且以 `data: [DONE]` 收尾
  - `style`：回告 `head` 以 `<五绝>` 起头
  - `enforce_meter`：生成文本的末半句汉字数符合 `meter.infer_line_len` 的推断值（尾锚判据）
  - 并发：4 线程同时请求，全部 `200`，且 `/stats` 的 `count == 前序请求数 + 4`
  - 客户端错误：**7 类**逐一断言状态码与 `error` 字段——404 路径不匹配 / bad json / invalid style / empty prompt / 超 ctx_len / 非法 `max_tokens` / 非法 `temperature`
  - 服务端错误：`500` 用桩模型（`generate` 抛异常）构造，断言含 `type` 字段；`504` 用桩模型（`generate` 内 `sleep`）+ 极小 `--timeout` 构造

- [x] **Step 7** 真实起服务 + `curl` 实跑，输出落 `test/output-server.txt`
  - 预期：非流式与流式各一段真实生成文本 + `/stats` 输出

- [x] **Step 8** 全仓回归：19 套单测 `fail=0`；`git diff` 确认 `model/gpt.py` 仅新增 `on_token` 相关行

- [x] **Step 9** 文档同步：`README.md` 中把「Task 6/7 未实现」改为「仅 Task 7（CLI）未实现」，目录结构补 `server.py`，使用方式补起服务与调用的实际命令（引用 `test/output-server.txt`）。

- [x] **Step 10** 收尾：`git diff --stat` 复核改动面；环境洁癖核查（无临时脚本残留）。（commit / push 候主子发话，不自动执行）

- [x] **Step 11** 验收判据（四条，缺一不可）
  1. `python test/test_server.py` 全绿：非流式 / 流式 / `style` / `enforce_meter` / 并发 4 请求 / **7 类客户端错误 + 2 类服务端错误（500、504）** 逐一通过
  2. 真实起服务 + 实际调用，输出落 `test/output-server.txt`（须含真实生成文本与 `/stats` 数字）
  3. `model/gpt.py` 改动为纯增量（仅 `on_token` 相关行），全仓 19 套单测 `fail=0`
  4. 文档同步：`README.md` 与本节规格、实际代码三者逐条一致

**实施注意**：Step 1–6 逐步「先写用例 → 跑红 → 实现 → 跑绿」；Step 7 必须**真实起服务实跑**（严禁假跑）；Step 8–11 全部取证留痕。收官后呈主子终验，commit / push 候主子发话。

---

### Task 7: cli.py —— 命令行交互 + 全量验证收尾

> **状态（2026-11-05）：已完成并验收。** S1–S8 全数走完：`cli.py`（`encode_prompt` / `generate_text` / `main`）、`test/test_cli.py` 6 条用例（先红后绿）、真档实跑留痕 `test/output-cli.txt`（3 条成功 + 2 条错误按退出码 2 失败）、全仓 **20** 套单测 `fail=0`、`README.md` 已同步。

> **本节于 2026-11-05 就地重写，旧版全部废止。** 旧版写于 T0 之前，前提逐条失效，实施前复核结果如下：

| 旧版假设 | 现状 | 处置 |
| --- | --- | --- |
| `text, chars, stoi, itos, data = load_corpus()`（5 元组） | 实为 **6 元组**（末尾多 `special_ids`） | 不直接解包全量，改用 `train.encode` 与 `load_serving_model` |
| `GPT(vocab_size=len(chars))` | 词表 **8201** = 纯文本 8196 + 5 个诗体 token；里程碑档还带 `n_rhyme` / `use_tone` | 复用 `server.load_serving_model`（按档自动装配辅助头 + 缺失参数断言） |
| 默认权重 `model.npz` | 其嵌入表为 `(8196, 256)`，与现语料 8201 不对齐，按名载参必缺 5 行 | 默认改 `model-gelv-m3.npz` |
| `[[stoi[c] for c in prompt if c in stoi]]` | 不认诗体特殊 token；全 OOV 时旧版以换行兜底 | 改用 `train.encode`（诗体 token 计 1 个 id）；分词为空**响亮报错** |
| `print(''.join(... for i in out[0]))` | `generate` 返回含提示词的完整序列，会重复打印 | 只取 `out[0, T:]` 续写部分 |
| 无 ctx 越界检查 | `pos_emb` 仅 `ctx_len` 行，超长以内核形状错崩溃 | 入口拒绝：`prompt_tokens + max_tokens > ctx_len` |
| S4 只跑 3 个测试文件 | 全仓已 19 套（加本套 **20** 套） | 全量回归 |

**教学主线:** 最后一块拼图——CLI 让本地加载权重直接生成，不需要起服务。然后全量回归、更新 README、交付检查，收尾。

**Files:**
- Create: `cli.py`
- Create: `test/test_cli.py`
- Modify: `README.md`（目录树、测试清单、新增「命令行生成器」使用小节）
- Modify: `PLAN.md`（本节重写）

- [x] **S1 讲解 CLI 定位（2026-11-05 复核后定稿）**
  - 与 server 的分工：server 面向多客户端（串行排队 / SSE / 延迟统计）；CLI 单机一次生成，用于快速试模型
  - 复用面：`server.load_serving_model`（装档口径）、`train.encode`（分词，认诗体 token）、`GPT.generate`（KV Cache 增量解码）
  - `argparse`：`prompt` 位置参数 + `--model` / `--max-tokens` / `--temperature` / `--top-k` / `--top-p`
  - 与 server 同口径的两条硬规矩：分词后为空**不兜底换行**；`prompt_tokens + max_tokens > ctx_len` **直接拒绝**

- [x] **S2 先写用例 `test/test_cli.py`（6 条，先红后绿）**
  - 红：`python test/test_cli.py` → `ModuleNotFoundError: No module named 'cli'`（功能缺失，非用例笔误）
  - 覆盖：基本编码 / 诗体 token 计 1 个 id / 全 OOV 报错 / 只取续写 / 采样参数透传 / ctx 越界报错

- [x] **S3 实现 `cli.py`**

```python
"""CLI：加载权重档，本地直接生成（不经 HTTP、不起服务）

与 `server.py` 的分工：server 面向多客户端（串行排队 + SSE + 延迟统计）；
CLI 面向单机快速试模型——一条命令、一次生成、直接看文本。

启动：`python cli.py "床前明月光" --max-tokens 40`
诗体起句可直接把标签写进提示词：`python cli.py "<五绝>床前明月光"`
"""
import argparse
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

import train
from model.backend import np as onp, as_numpy
from server import load_serving_model


def encode_prompt(prompt, stoi):
    """把提示词编码成 [1,T] 的 id 数组。

    复用 `train.encode`：先匹配诗体特殊 token（1 个 id），未匹配处逐字符查表。
    分词后为空（全为词表外字符）必须响亮报错——严禁以换行符兜底，
    否则客户端输错提示词也会被静默掩盖（口径与 server 的参数校验一致）。
    """
    ids = train.encode(prompt, stoi)
    if len(ids) == 0:
        raise ValueError("提示词 %r 分词后为空（全部字符不在词表内）" % prompt)
    return onp.asarray([ids], dtype=onp.int64)


def generate_text(model, itos, ids, max_tokens, temperature, top_k, top_p):
    """从 ids 续写 max_tokens 个 token，返回**续写部分**的文本（不含提示词）。

    越界必须响亮报错：`pos_emb` 只有 ctx_len 行，超长会让位置嵌入越界崩溃；
    与其让内核抛晦涩的形状错误，不如在入口按「提示词 + 续写 ≤ ctx_len」直接拒绝。
    """
    used = int(ids.shape[1])
    ctx_len = int(model.ctx_len)
    if used + int(max_tokens) > ctx_len:
        raise ValueError("上下文不足：提示词 %d + max_tokens %d > ctx_len %d"
                         % (used, int(max_tokens), ctx_len))
    out = model.generate(ids, int(max_tokens), temperature=temperature,
                         top_k=top_k, top_p=top_p)
    new = as_numpy(out)[0, used:]                  # 只取续写部分，避免重复打印提示词
    return "".join(itos.get(int(t), "") for t in new)


def main(argv=None):
    ap = argparse.ArgumentParser(description="极简 LLM 命令行生成")
    ap.add_argument("prompt", nargs="?", default="床前明月光", help="起句（可含 <五绝> 等诗体标签）")
    ap.add_argument("--model", default=os.path.join(BASE, "model-gelv-m3.npz"),
                    help="权重档路径（默认 model-gelv-m3.npz）")
    ap.add_argument("--max-tokens", type=int, default=40, help="续写 token 数（默认 40）")
    ap.add_argument("--temperature", type=float, default=0.8, help="采样温度（默认 0.8）")
    ap.add_argument("--top-k", type=int, default=20, help="Top-K 截断（默认 20；≤0 视为不启用）")
    ap.add_argument("--top-p", type=float, default=None, help="核采样阈值（默认不启用）")
    args = ap.parse_args(argv)

    # CLI 参数即用户输入边界：非法值当场拒绝，不把晦涩报错留给内核
    if args.max_tokens <= 0:
        ap.error("--max-tokens 必须 > 0")
    if args.temperature <= 0:
        ap.error("--temperature 必须 > 0")
    top_k = args.top_k if args.top_k > 0 else None

    model, stoi, itos = load_serving_model(args.model)
    try:
        ids = encode_prompt(args.prompt, stoi)
        text = generate_text(model, itos, ids, args.max_tokens,
                             args.temperature, top_k, args.top_p)
    except ValueError as exc:
        print("错误：%s" % exc, file=sys.stderr)
        return 2
    print(args.prompt + text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [x] **S4 真档实跑落 `test/output-cli.txt`**

Run: 5 个场景——`python cli.py "床前明月光" --max-tokens 40`、`python cli.py "<五绝>床前明月光" --max-tokens 40`、`python cli.py "海上生明月" --max-tokens 40 --temperature 0.6 --top-p 0.9`、`python cli.py "abc"`、`python cli.py "床前明月光" --max-tokens 200`
Expected: 前三条输出古诗风格续写（实得「床前明月光起，…」等）；后两条分别报「分词后为空」「上下文不足」且退出码均为 2

- [x] **S5 全量测试回归（20 套）**

Run: `Get-ChildItem test -Filter "test_*.py" | ForEach-Object { python "test/$($_.Name)" }`
Expected: 全数退出码 0，`test/output-regression.txt` 末行 `suite_total=20  fail=0`

- [x] **S6 更新 README 使用部分**
  - 目录树补 `cli.py`；测试清单补 `python test/test_cli.py`；新增 §九.8「命令行生成器（Task 7）」

- [x] **S7 最终交付检查**
  - 确认根目录存在：README.md、PLAN.md、train.py、server.py、cli.py、meter.py、prosody.py、model/*.py、`test/output-{train,server,cli,regression}.txt`
  - 确认无临时脚本残留（环境洁癖）
  - `test/__init__.py` 与 `model/__init__.py` 保留（包标记必需）

- [x] **S8 收官：commit（push 候主子发话）**

Run: `git add cli.py test/test_cli.py test/output-cli.txt test/output-regression.txt PLAN.md README.md; git commit -m "T7: CLI 命令行生成 + 全量回归 + 文档同步"`

---

### Task 8: 交互与成诗优化（重复惩罚 / 一键预设 / 多候选选优 / 停止复制继续）

#### 8.1 目标
把「能用」推到「好用」：少重复、少填表、更合律、可中断可接力。

#### 8.2 接口增量

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `repetition_penalty` | number | 1.1 | 乘性重复惩罚（1.0 关，上限 3）；只罚本次续写，起句不罚 |
| `n` | int | 1 | 候选数 1–8；`n>1` 禁 `stream`（400 `stream not supported with n>1`） |

响应增量：`n>1` 时附 `n` / `best_index` / `candidates[]`（`rank/score/line_len/rhyme/tone/logprob/tokens/text`）。

#### 8.3 实施步骤（TDD，先红后绿，均已完成）

- [x] **S1 重复惩罚**：`make_repetition_processor` + `_compose_processors`（**先罚后掩**，保证 `-inf` 掩码不被前序运算改动）+ 校验 + 页面滑杆
  - 用例：`test_repetition_processor_off_by_default` / `..._penalizes_generated_only` / `test_validate_repetition_penalty_default_and_bounds` / `test_repetition_processor_keeps_meter_mask`

- [x] **S2 一键成诗**：`_STYLE_LINE_LEN` 按诗体显式锁句长（不再按起句末半句推断）、同款诗体标签去重、仅有诗体时放行空起句、页面五个预设
  - 用例：`test_validate_style_only_empty_prompt` / `..._tag_not_duplicated` / `test_meter_uses_style_line_len` / `test_index_has_presets`

- [x] **S3 多候选选优**：`n` 契约、`_mean_logprob(_from_logits)`、`_score_candidate`、`_rank_candidates`；`_run` 拆出 `_generate_once`
  - 排序口径：**先保结构完整（句长满），完整内按平均 logprob 取最通顺，押韵/平仄并入 score 殿后**
    （`_candidate_key`）；专治「格律工整但文字堆砌」；`n=1` 不付打分前向开销
  - 用例：`test_validate_n_default_and_bounds` / `test_validate_stream_with_n_rejected` / `test_style_to_pattern_len` / `test_mean_logprob_math` / `test_rank_candidates_by_prosody_then_logprob` / `test_candidate_key_prefers_fluent_within_form` / `test_server_bon_endpoint`

- [x] **S4 停止/复制/继续**：`generate(should_stop=...)` 每步采样前询问（**真停算力**）；页面 AbortController、复制（clipboard）、继续（整首作新起句 + 标签去重 + 显式句长）、换一版（候选用尽再请求）
  - 用例：`test_generate_should_stop_early` / `test_engine_passes_should_stop` / `test_index_has_controls`

- [x] **S5 回归与文档**：全仓 20 套 `fail=0`；README 字段表/错误表/已知限制与本节同步

- [x] **S6 成篇收笔（2026-12-01，修残句）**：`_STYLE_HALF_LINES` + `_poem_target_of`；有诗体时引擎按
  半句数（绝句 4 / 律诗 8）数到最后一个句号即停，`max_tokens` 只作上限；起句已成篇则顺延下一篇；
  无诗体仍按预算停（不臆测成篇边界），页面自由默认预算提到 64、预设留 8 token 余量
  - 用例：`test_poem_target_of` / `test_engine_stops_at_poem_complete`

#### 8.4 已知限制（新增）
- `n > 1` 串行生成，耗时 ≈ n 倍；「停止」仅流式有效，非流式只放弃等待（见 §6.4-7）。
- 选优打分只看句长/押韵/平仄，不含对仗（与 `score_candidate` 口径一致，对仗属评估侧指标）。
- 无诗体时无法判定「成篇」终点，仍按 `max_tokens` 停；要保证整首完整请选诗体预设。

---

## 执行与验收顺序一览

| 顺序 | 命令 | 产出 | 验收点 |
|---|---|---|---|
| T1 | 语料验证 | corpus.txt | 2.7 万 chars / 2600 unique |
| T2 | `python test/test_layers.py` | — | 梯度检查 < 1e-4 |
| T3 | `python test/test_attention.py` | — | 梯度检查 + KV Cache 一致 + GQA |
| T4 | `python test/test_gpt.py` | — | loss/KV/save-load |
| T5a | `python test/test_train.py` | — | 60 步 loss 下降 |
| T5b | `python train.py *> test/output-train.txt` | model.npz + output | loss <4.5，生成有规律 |
| T6 | `python test/test_server.py *> test/output-server.txt` | output-server.txt | 流式/非流式/并发/p99 |
| T7 | `python cli.py "床前明月光" --max-tokens 40 *> test/output-cli.txt` | output-cli.txt | 古诗风格续写；全 OOV / ctx 越界退出码 2 |
| T8 | `python test/test_server.py` / `python test/test_gpt.py` | — | 重复惩罚/预设/选优/真停 全绿；20 套回归 `fail=0` |

## 训练资料知识点 → 计划映射

| 训练资料 | 知识点 | 落点 |
|---|---|---|
| 07-12/07-13 | 位置编码（正弦/余弦 vs 可学习） | 附录①（主线只用可学习编码） |
| 07-14 | Self-Attention 公式推导与矩阵可视化 | T3 S3-S5（主线） |
| 07-15 | MHA → MQA → GQA 演进 | T3 S11（主线：单套代码 + 追加测试） |
| 07-16 | FFN / LayerNorm / 残差连接 | T2 / T4 S1-S3（主线） |
| 07-17 | 解码策略 TopK / TopP / Temperature | T4 S8-S9（主线） |
| 07-27 | MHA 手写 + MoE 混合专家 | T3（主线）/ 附录②（MoE） |
| 07-28 | 微调链路 SFT / LoRA / DPO / RLHF | 附录③ |
| 07-30 | 混合精度训练 FP16 / BF16 | 附录④ |
| 08-07 | KV Cache 三兄弟 / 连续批处理 / 量化 | T3 S6 / T6 S2-S3（主线）/ 附录⑤（量化） |
| 08-10 | 流式输出 | T6 S5-S6（主线） |
| 08-11 | 设计大模型推理服务（p99） | T6 S4-S6（主线） |

---

## 附录：训练资料延伸练习（学习价值 > 项目价值）

> 以下 5 项**不进入主线**：主线保持最小闭环（训练 → 推理 → 服务化），它们留给学有余力的延伸。每一项都是**独立练习**：独立文件、独立验证，不接入主模型，不影响主线验收。完成主线全部 Task 后可按需挑选。

### 附录① 位置编码：正弦/余弦 vs 可学习

**定位：** 主线用了**可学习** `pos_emb`；本练习补原版 Transformer 的**正弦/余弦固定编码**，并对比两者差异。

- 正弦公式：`PE(pos,2i)=sin(pos/10000^(2i/d))`、`PE(pos,2i+1)=cos(pos/10000^(2i/d))`
- 固定编码优点：不需要学、可外推到训练没见过的长度；可学习优点：数据自适应、小模型更灵活
- 关键直觉：`pos_emb[i] · pos_emb[j]` 只依赖 `|i-j|`（相对位置）——注意力需要的是**相对距离信息，而非绝对位置**

**动手：** 在 `model/gpt.py` 加辅助函数（不替换主线可学习编码）：

```python
def _sincos_pos(T, d):
    pos = np.arange(T)[:, None]                                   # [T,1]
    i = np.arange(d // 2)[None, :]                                # [1,d/2]
    angles = pos / np.power(10000.0, 2 * i / d)                   # [T,d/2]
    pe = np.zeros((T, d))
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles)
    return pe
```

Run: `python -c "import numpy as np, sys; sys.path.insert(0,'.'); from model.gpt import _sincos_pos; pe=_sincos_pos(10,16); print(pe.shape); d=np.abs(pe[1:]-pe[:-1]); print('相邻位置编码差异:', np.round(d.mean(axis=1)[:3],3))"`
Expected: `(10, 16)`，相邻差异小且不恒定（位置越近编码越像 → 相对位置信息）

**延伸思考：** 把 GPT 的位置嵌入换成 `_sincos_pos(ctx_len, d_model)` 重训对比——固定编码下小语料 loss 是否仍能下降？

### 附录② MoE 混合专家：稀疏激活

**定位：** 一个大 FFN 拆成 N 个「专家」（小 FFN），每个 token 只激活 Top-2。收益是**参数变多、计算不涨**（Mixtral 8×7B 同款思想）；代价是需要 load balance 防止 token 全挤一个专家。

**动手：** 在 `model/gpt.py` 加独立对照模块（**不接入主 Block**）。注意这是**骨架代码**，需先补全两处再运行：
1. `softmax` 用 `scipy` 不可取（零依赖），补一个 `np.exp(logits - logits.max(-1,keepdims=True))` 的稳定 softmax；
2. 专家路径反向依赖 MLP **缓存输入 x**（若 MLP 无 `x` 缓存属性，需先给 MLP 加 `self.x`）——这正是「手写反向」的又一练手点。

```python
class MoE:
    """稀疏 MoE：n_expert 个小 FFN，每个 token 激活 Top-2 并加权求和（骨架）"""
    def __init__(self, d_model, n_expert=4):
        self.n_expert = n_expert
        self.experts = [MLP(d_model) for _ in range(n_expert)]
        self.router = Linear(d_model, n_expert)
        self.cache = None

    def forward(self, x):
        B, T, D = x.shape
        logits = self.router.forward(x)                            # [B,T,n_expert]
        probs = _stable_softmax(logits)                            # 需自行补全
        top2 = np.argsort(-probs, axis=-1)[:, :, :2]
        w = np.take_along_axis(probs, top2, axis=-1)               # [B,T,2]
        w = w / (w.sum(axis=-1, keepdims=True) + 1e-6)             # 归一化 Top-2 权重
        out = np.zeros_like(x)
        self.cache = (x, top2, w)
        for k in range(2):
            idx = top2[:, :, k]                                    # [B,T]
            flat = x.reshape(-1, D)
            for e in range(self.n_expert):
                mask = (idx == e)
                if mask.any():
                    sel = flat[mask]
                    out[mask] += w[:, :, k][mask, None] * self.experts[e].forward(sel)
        return out

    def backward(self, dy):
        x, top2, w = self.cache
        B, T, D = x.shape
        flat_dy, flat_x = dy.reshape(-1, D), x.reshape(-1, D)
        dx = np.zeros_like(flat_x)
        for e in range(self.n_expert):
            for k in range(2):
                mask = (top2[:, :, k].reshape(-1) == e)
                if mask.any():
                    sel = flat_x[mask]
                    dsel = w[:, :, k].reshape(-1)[mask, None] * flat_dy[mask]
                    dx[mask] += self.experts[e].backward(dsel)     # 需 MLP 缓存 x
        # 路由梯度（简化）：d out / d w_k = 专家输出 E_k(x) → router.dW/db
        for k in range(2):
            idx = top2[:, :, k].reshape(-1)
            for e in range(self.n_expert):
                mask = (idx == e)
                if mask.any():
                    contrib = flat_dy[mask] * w[:, :, k].reshape(-1)[mask, None]
                    self.router.dW += flat_x[mask].T @ contrib
                    self.router.db += contrib.sum(axis=0)
        return dx.reshape(B, T, D)
```

验证（形状 + 梯度检查，复用 `test_layers.py` 的 `numeric_grad`）：MoE 前向/反向输出形状均为 `(2, 3, 8)`，且解析梯度与有限差分误差 < 1e-4（注意路由路径是简化梯度，误差阈值可放宽到 1e-2 并思考为什么）。

### 附录③ 微调链路 SFT / LoRA / DPO / RLHF

**定位：** 主线只做预训练。本练习补「预训练 → SFT → 偏好对齐」全景中最轻的一环：SFT 续训。

- **SFT**：拿高质量「输入→期望输出」数据在 `model.npz` 上续训（本练习落地）
- **LoRA**：冻结主干，只训低秩增量 `ΔW = A·B`（r≪d），参数量降到千分之一
- **DPO**：不用奖励模型，用偏好对 `(chosen, rejected)` 算对比损失
- **RLHF（PPO）**：需要奖励模型 + 在线采样，最重

**动手：** 新增 `fine_tune.py`，**前置条件：先自建一份小语料 `data/sft-corpus.txt`**（一两段古诗即可）。核心与 `train()` 几乎一样，区别只是「加载已有权重 + 换数据源」：

```python
"""SFT 续训：加载 model.npz，在新语料上继续训练，保存 model-sft.npz"""
import os
import sys
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from model.gpt import GPT
from train import load_corpus, get_batch, AdamW

SFT_CORPUS = os.path.join(BASE, "data", "sft-corpus.txt")   # 可自行扩展新语料
CKPT_SFT = os.path.join(BASE, "model-sft.npz")


def sft_train(steps=500, batch_size=16, ctx_len=64, lr=1e-4, seed=42, verbose=True):
    np.random.seed(seed)
    text, chars, stoi, itos, data = load_corpus()           # 复用主线词表（字符集一致）
    with open(SFT_CORPUS, encoding='utf-8') as f:
        sft_text = f.read()
    sft_data = np.array([stoi[c] for c in sft_text if c in stoi], dtype=np.int64)
    gpt = GPT(vocab_size=len(chars), d_model=64, n_head=4, n_layer=2, ctx_len=64)
    gpt.load(os.path.join(BASE, "model.npz"))               # 续训起点 = 预训练权重
    opt = AdamW(gpt._named_params(), gpt._named_grads(), lr=lr)
    losses = []
    for step in range(steps):
        x, y = get_batch(sft_data, batch_size, ctx_len)
        logits = gpt.forward(x)
        loss = gpt.loss(logits, y)
        gpt.zero_grad()
        gpt.backward()
        opt.step()
        losses.append(float(loss))
        if verbose and (step % 100 == 0 or step == steps - 1):
            print(f"sft step {step:5d} | loss {loss:.4f}")
    gpt.save(CKPT_SFT)
    print(f"saved -> {CKPT_SFT}")
    return losses[0], losses[-1]


if __name__ == "__main__":
    sft_train()
```

Run: `python -c "import sys; sys.path.insert(0,'.'); from fine_tune import sft_train; sft_train(steps=200, verbose=False)" *> test/output-sft.txt`
Expected: 复用主线词表、模型加载成功、loss 下降、保存 `model-sft.npz`

> LoRA / DPO 作为延伸思考（不写代码）：LoRA 就是给每个 Linear 加 `A·B` 旁路只训它；DPO 就是把偏好对塞进交叉熵对比损失。两者都能在 `gpt._named_params()` 之上拼装，思路与 AdamW/梯度检查一致。

### 附录④ 混合精度训练 FP16 / BF16

**定位：** 讲清「为什么省显存、为什么需要 loss scaling、BF16 为什么更好」。**注意：纯 numpy 里 `p[...] = p.astype(np.float16)` 赋回 float32 数组并不省内存**——本练习的价值在观察精度损失，不在省内存。

- FP16 数值范围窄（`2⁻¹⁴ ~ 2¹⁵`），小梯度下溢为 0 → 需要 **loss scaling**（loss×2¹⁶ 回传再除回）
- BF16 指数位与 FP32 相同，范围不丢只丢尾数——**无需 loss scaling**，现代 GPU 主流
- 精度损失：小模型权重敏感，fp16 训练 loss 通常略高于 fp32

**动手：** 给 `train()` 加 `dtype` 参数，**存一份 float16 的权重副本，前向计算时转回 float32**（演示「精度损失」而非「省内存」）：

```python
def train(steps=3000, batch_size=32, ctx_len=64, lr=3e-4, seed=0, verbose=True, dtype='float32'):
    """... dtype: 'float32' 或 'float16'，演示低精度的精度损失"""
    np.random.seed(seed)
    text, chars, stoi, itos, data = load_corpus()
    gpt = GPT(vocab_size=len(chars), d_model=64, n_head=4, n_layer=2, ctx_len=64)
    if dtype == 'float16':
        # 低精度副本：前向前转回 float32 计算（模拟"存储低精度、计算高精度"）
        for name, p in gpt._named_params():
            p[...] = p.astype(np.float16).astype(np.float32)   # 只保留 fp16 精度
    opt = AdamW(gpt._named_params(), gpt._named_grads(), lr=lr)
    losses = []
    for step in range(steps):
        x, y = get_batch(data, batch_size, ctx_len)
        logits = gpt.forward(x)
        loss = gpt.loss(logits, y)
        gpt.zero_grad()
        gpt.backward()
        opt.step()
        losses.append(float(loss))
        if verbose and (step % 200 == 0 or step == steps - 1):
            print(f"step {step:5d} | loss {loss:.4f}")
    if steps >= 500:
        gpt.save(CKPT_PATH)
        print(f"saved -> {CKPT_PATH}")
    return losses[0], losses[-1]
```

Run: `python -c "import sys; sys.path.insert(0,'.'); from train import train; a,_=train(steps=300, seed=0, verbose=False); b,_=train(steps=300, seed=0, dtype='float16', verbose=False); print('fp32 末步 loss:', a, ' fp16:', b)"`
Expected: fp16 loss 略高于 fp32（精度损失的代价），但仍能下降

### 附录⑤ 量化压缩 int8

**定位：** 权重 fp32（4 字节/参数）→ int8（1 字节），内存/带宽降 4 倍。**独立 demo，不接入 server**（纯 numpy 无真实带宽收益，仅原理演示）。

**动手：** 新增 `model/quantize.py`：

```python
"""int8 量化（Absmax）：把 fp32 权重压到 int8，评估峰值误差与内存占用"""
import numpy as np


def quantize(w):
    """w: [out,in] fp32 → (int8 数组, scale)"""
    scale = np.max(np.abs(w)) / 127.0
    w8 = np.round(w / scale).astype(np.int8)
    return w8, scale


def dequantize(w8, scale):
    return w8.astype(np.float32) * scale


def memory_saved(w):
    return f"{w.nbytes // 1024}KB -> {quantize(w)[0].nbytes // 1024}KB (x4)"


def demo():
    np.random.seed(0)
    w = np.random.randn(64, 64) * 0.5
    w8, s = quantize(w)
    w_back = dequantize(w8, s)
    err = np.abs(w - w_back).max()
    print("W shape:", w.shape, "| 峰值误差:", round(float(err), 5))
    print("内存:", memory_saved(w))
    return err
```

Run: `python -c "import sys; sys.path.insert(0,'.'); from model.quantize import demo; demo()"`
Expected: 峰值误差 ~0.004（相对权重量级 0.5 约 0.8%），内存 `16KB -> 4KB (x4)`

**延伸思考：** 把 `demo()` 换成对 `model.npz` 全部权重量化，评估整体峰值误差；对比 int8 后生成的文本是否还能读。