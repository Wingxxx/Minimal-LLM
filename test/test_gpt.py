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

def test_generate_on_token_callback():
    """on_token 回调：逐 token 通知，且绝不改变生成结果（默认 None 为零回归）。"""
    gpt = GPT(vocab_size=30, d_model=16, n_head=4, n_layer=2, ctx_len=10)
    idx = np.array([[1, 2, 3]])                  # prompt 长 3；ctx_len=10，续写 5 不越界
    np.random.seed(1234)
    base = gpt.generate(idx, 5, temperature=1.0, top_k=None)   # 不传回调（旧路径）
    seen = []
    np.random.seed(1234)                         # 复位同一采样流：两次应逐位相同
    out = gpt.generate(idx, 5, temperature=1.0, top_k=None, on_token=seen.append)
    assert np.array_equal(base, out), "传 on_token 不得改变生成结果（零回归被破坏）"
    assert seen == [int(t) for t in out[0, idx.shape[1]:]], \
        f"回调收到的 token 应逐项等于新增部分：{seen} vs {out[0, idx.shape[1]:].tolist()}"
    print("generate on_token PASS", seen)

def test_generate_should_stop_early():
    """should_stop：每步采样前询问，为真立刻停（真停算力，不是只停回显）"""
    gpt = GPT(vocab_size=30, d_model=16, n_head=4, n_layer=2, ctx_len=10)
    idx = np.array([[1, 2, 3]])                  # prompt 长 3；ctx_len=10，续写 6 不越界
    np.random.seed(7)
    base = gpt.generate(idx, 6, temperature=1.0, top_k=None)   # 旧路径基准
    seen, calls = [], {"n": 0}
    def stop():
        calls["n"] += 1
        return calls["n"] > 2                    # 第三次询问时喊停
    np.random.seed(7)
    out = gpt.generate(idx, 6, temperature=1.0, top_k=None, on_token=seen.append,
                       should_stop=stop)
    assert out.shape == (1, 5), out.shape         # 只多两个 token
    assert len(seen) == 2, seen
    assert np.array_equal(out, base[:, :5]), "提前停下的前缀必须与不设钩子时逐位一致"
    np.random.seed(7)
    base2 = gpt.generate(idx, 6, temperature=1.0, top_k=None, should_stop=None)
    assert np.array_equal(base, base2), "should_stop=None 不得改变生成结果"
    print("generate should_stop PASS", seen)

if __name__ == "__main__":
    test_gpt_loss_and_backward(); test_gpt_kv_cache(); test_save_load(); test_parameter_count()
    test_generate_on_token_callback(); test_generate_should_stop_early()
    print("ALL GPT TESTS PASS")
