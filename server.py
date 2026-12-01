"""HTTP 推理服务：单推理线程串行调度 + SSE 流式 + 延迟统计

架构约束（PLAN §6.1）：
  - `GPT.forward` 计算途中会把中间量写入实例属性（KV Cache、self.logits 等），
    多线程并发调用会互相覆盖，构成数据竞争。故**模型只有一个主人**：全局唯一的
    推理线程驱动，HTTP 线程仅入队/等待，无需对模型加锁。
  - HTTP 线程与推理线程不直接对话，只经 `Request` 托盘交接：params 进、
    result/error 出、`threading.Event` 作完成信号灯。
  - 超时或客户端断开时只插 `cancelled` 旗，**绝不**让异常杀死唯一的推理线程（§6.3）。

启动：`python server.py --model model-gelv-m3.npz --port 8000`
"""
import argparse
import json
import math
import os
import queue
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import meter
import prosody
import train
from model.backend import np as bnp, onp, as_numpy
from model.gpt import GPT

# 骨干常量（与权重档逐项匹配；测试按档内形状交叉校验，防常量漂移）
ARCH = dict(d_model=256, n_head=8, n_layer=6, ctx_len=128)
# 合法诗体：由特殊 token 派生（"<五绝>" -> "五绝"），避免两处定义漂移
STYLES = tuple(tok[1:-1] for tok in train.SPECIAL_TOKENS)
# 诗体 → 目标句长：句长约束按诗体锁死，不按起句末半句推断（杂言/不指定则沿用推断）
_STYLE_LINE_LEN = {"五绝": 5, "五律": 5, "七绝": 7, "七律": 7}
# 各诗体成篇所需「半句」数（一句 = 一逗或一句号结尾）：绝句 4 半句，律诗 8 半句
_STYLE_HALF_LINES = {"五绝": 4, "七绝": 4, "五律": 8, "七律": 8}
# 请求字段类型表；bool 单独处理（bool 是 int 的子类，混用会放过 True 当 max_tokens）
_FIELD_TYPES = {
    "prompt": (str,),
    "style": (str,),
    "max_tokens": (int,),
    "temperature": (int, float),
    "top_k": (int,),
    "top_p": (int, float),
    "repetition_penalty": (int, float),
    "n": (int,),
    "stream": (bool,),
    "enforce_meter": (bool,),
}
_FLAG_FIELDS = ("stream", "enforce_meter")


class Tracker:
    """请求延迟统计：环形缓冲只留最近 cap 条，避免长跑服务内存无界增长。"""

    def __init__(self, cap=200):
        self._xs = deque(maxlen=int(cap))     # 多 HTTP 线程并发写，需加锁
        self._lock = threading.Lock()

    def record(self, dt_ms):
        with self._lock:
            self._xs.append(float(dt_ms))

    def summary(self):
        with self._lock:
            xs = sorted(self._xs)
        if not xs:                            # 无数据时返回空对象，绝不编造数字
            return {}
        n = len(xs)
        return {"count": n,
                "avg_ms": round(sum(xs) / n, 3),
                "p50_ms": round(self._pct(xs, 50), 3),
                "p99_ms": round(self._pct(xs, 99), 3)}

    @staticmethod
    def _pct(xs, p):
        """最近秩法求百分位：下标 = ceil(p/100 * n) - 1（xs 已升序）。"""
        k = max(1, math.ceil(p / 100.0 * len(xs))) - 1
        return xs[min(k, len(xs) - 1)]


class Request:
    """一次推理请求的载体：参数进、结果/异常出、Event 作完成信号。"""

    def __init__(self, params, on_token=None):
        self.params = params
        self.on_token = on_token
        self.result = None
        self.error = None
        self.done = threading.Event()
        self.cancelled = False            # 客户端断开/超时后置真：回调不再触碰 socket
        self.enqueued_at = 0.0            # 入队时刻（perf_counter），用于算排队时长


class InferenceEngine:
    """模型唯一主人：串行消费请求队列，独占调用 model.generate。"""

    def __init__(self, model, itos, ctx_len=ARCH["ctx_len"]):
        self.model = model
        self.itos = itos
        self.ctx_len = ctx_len
        self._q = queue.Queue()
        self._thread = None

    def submit(self, req):
        req.enqueued_at = time.perf_counter()
        self._q.put(req)

    def start(self):
        self._thread = threading.Thread(target=self._loop, name="inference", daemon=True)
        self._thread.start()

    def stop(self, timeout=10.0):
        """投毒丸（None）+ join：排队中的请求会被先跑完，随后线程退出。"""
        if self._thread is None:
            return
        self._q.put(None)
        self._thread.join(timeout)
        self._thread = None

    def _loop(self):
        while True:
            req = self._q.get()
            if req is None:
                return
            try:
                req.result = self._run(req)
            except Exception as exc:      # 单请求异常一律兜住：绝不终止推理线程
                req.error = exc
            finally:
                req.done.set()

    def _generate_once(self, ids, p, req):
        """跑一次生成，返回 (续写文本, 续写 token 数, 完整 idx)。

        有诗体时按「半句数」成篇即停（绝句 4、律诗 8），预算只作上限，避免断在半句；
        无诗体时不臆测成篇边界，沿用纯预算停止。
        """
        head = p.get("head") or p.get("prompt") or ""
        done = head.count("，") + head.count("。")          # 起句已完成的半句数
        target = _poem_target_of(p.get("style"), done)      # 下一个成篇边界；无诗体为 None
        punct_ids = {i for i, c in self.itos.items() if c in "，。"} if target is not None else set()

        def cb(tok):
            nonlocal done
            if tok in punct_ids:
                done += 1
            # 取消后不再回调：连接已断，写 socket 只会抛异常
            if req.on_token is not None and not req.cancelled:
                req.on_token(self.itos.get(tok, ""))

        def stop():
            if req.cancelled:
                return True
            return target is not None and done >= target

        out = self.model.generate(ids, p["max_tokens"], temperature=p["temperature"],
                                  top_k=p["top_k"], top_p=p["top_p"],
                                  logits_processor=p["logits_processor"],
                                  on_token=cb,
                                  should_stop=stop)
        new = as_numpy(out)[0, ids.shape[1]:]          # 只取续写部分（不含 prompt）
        text = "".join(self.itos.get(int(t), "") for t in new)
        return text, int(len(new)), out

    def _run(self, req):
        p = req.params
        started = time.perf_counter()
        queued_ms = (started - req.enqueued_at) * 1000.0
        ids = onp.asarray([p["prompt_ids"]], dtype=onp.int64)
        n = p["n"]
        if n == 1:
            text, tokens, _out = self._generate_once(ids, p, req)
            result = {"text": text,
                      "prompt": p["prompt"],
                      "style": p["style"],
                      "head": p["head"],
                      "tokens": tokens,
                      "queued_ms": round(queued_ms, 2),
                      "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2)}
        else:
            items = []
            for i in range(n):
                if req.cancelled:                      # 客户端已断：不再白跑后续候选
                    break
                text, tokens, out = self._generate_once(ids, p, req)
                items.append({"text": text,
                              "tokens": tokens,
                              "logprob": round(_mean_logprob(self.model, out, ids.shape[1]), 4),
                              "full": _strip_special(p["prompt"] + text),
                              "_gen_index": i})
            if not items:
                raise RuntimeError("request cancelled before any candidate")
            ranked = _rank_candidates(items, p["pattern_len"])
            best_index = ranked[0].pop("_gen_index")
            for c in ranked:
                c.pop("_gen_index", None)
            best = ranked[0]
            result = {"text": best["text"],
                      "prompt": p["prompt"],
                      "style": p["style"],
                      "head": p["head"],
                      "tokens": best["tokens"],
                      "queued_ms": round(queued_ms, 2),
                      "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
                      "n": n,
                      "best_index": best_index,
                      "candidates": ranked}
        if p["oov_dropped"] > 0:                        # 仅当确有字符被跳过时才出现
            result["oov_dropped"] = int(p["oov_dropped"])
        return result


def validate_params(raw_body, stoi, ctx_len):
    """校验请求体并整理成推理参数；返回 (params, err)，err 非空即为客户端/配置错误。

    收**原始字节**而非已解析对象：让「非合法 JSON / 非法 UTF-8」也落在纯函数内，
    从而可脱网穷举全部 7 类客户端错误。全部失败一律**响亮报错**，严禁静默降级。
    """
    try:
        body = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, {"status": 400, "error": "bad json"}
    if not isinstance(body, dict):
        return None, {"status": 400, "error": "bad json"}

    for field, types in _FIELD_TYPES.items():
        if field not in body or body[field] is None:
            continue
        v = body[field]
        if field in _FLAG_FIELDS:
            ok = isinstance(v, bool)
        else:
            ok = not isinstance(v, bool) and isinstance(v, types)
        if not ok:
            return None, {"status": 400, "error": "invalid field type", "field": field}

    style = body.get("style")
    if style is not None and style not in STYLES:
        return None, {"status": 400, "error": "invalid style", "allowed": list(STYLES)}

    prompt = body.get("prompt") or ""
    if not prompt and not style:
        # 两者皆空才拒绝：只给诗体时 head = "<诗体>" 本身是合法开头（一键成诗）
        return None, {"status": 400, "error": "empty prompt after tokenize"}
    tag = ("<%s>" % style) if style else ""
    # 起句自带同款标签则不再拼接：否则模型会看到 <五绝><五绝>（继续写场景必踩）
    head = prompt if (tag and prompt.startswith(tag)) else (tag + prompt)
    ids = train.encode(head, stoi)
    if len(ids) == 0:      # 全为词表外字符：严禁以换行符兜底，否则掩盖客户端输入错误
        return None, {"status": 400, "error": "empty prompt after tokenize"}

    max_tokens = body.get("max_tokens", 32)
    if max_tokens is None:
        max_tokens = 32
    if int(max_tokens) <= 0:
        return None, {"status": 400, "error": "invalid max_tokens"}
    temperature = body.get("temperature", 0.8)
    if temperature is None:
        temperature = 0.8
    if float(temperature) <= 0:
        return None, {"status": 400, "error": "invalid temperature"}
    top_k = body.get("top_k", 20)
    top_p = body.get("top_p")
    repetition_penalty = body.get("repetition_penalty", 1.1)
    if repetition_penalty is None:
        repetition_penalty = 1.1
    if not (0.0 < float(repetition_penalty) <= 3.0):
        return None, {"status": 400, "error": "invalid repetition_penalty"}

    available = ctx_len - len(ids)
    if available < max_tokens:
        return None, {"status": 400, "error": "prompt too long", "prompt_tokens": len(ids),
                      "ctx_len": ctx_len, "max_tokens_available": max(available, 0)}

    n = body.get("n", 1)
    if n is None:
        n = 1
    if int(n) < 1 or int(n) > 8:
        return None, {"status": 400, "error": "invalid n"}
    stream = bool(body.get("stream", False))
    if stream and int(n) > 1:
        # 最优候选要等全部跑完才知道，流式只能是假流式：响亮拒绝，不做静默降级
        return None, {"status": 400, "error": "stream not supported with n>1"}

    enforce_meter = bool(body.get("enforce_meter", False))
    meter_proc = None
    if enforce_meter:
        meter_proc = _meter_processor(stoi, _STYLE_LINE_LEN.get(style))
        if meter_proc is None:
            # 词表缺句读 → 句长约束无法执行。响亮失败，严禁当作「无约束」照常生成。
            return None, {"status": 500, "error": "meter constraint unavailable",
                          "detail": "服务端词表缺少中文句读「，」「。」，无法执行句长约束"}
    # 串联顺序有讲究：先重复惩罚、后句长约束——掩码必须最后落，-inf 位不被前序运算改动
    processor = _compose_processors(make_repetition_processor(float(repetition_penalty)),
                                    meter_proc)

    # OOV 计数：每个诗体 token 在文本占 4 字符、在 id 流只计 1 个，故补回 3 字符/个
    n_tag = sum(head.count(tok) for tok in train.SPECIAL_TOKENS if tok in stoi)
    oov_dropped = len(head) - len(ids) - 3 * n_tag

    return {
        "prompt": prompt,
        "head": head,
        "prompt_ids": [int(t) for t in ids],
        "style": style,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "repetition_penalty": float(repetition_penalty),
        "top_k": None if (top_k is None or int(top_k) <= 0) else int(top_k),
        "top_p": None if top_p is None else float(top_p),
        "stream": stream,
        "n": int(n),
        "pattern_len": _pattern_len_of(style),
        "enforce_meter": enforce_meter,
        "oov_dropped": oov_dropped,
        "logits_processor": processor,
    }, None


def _meter_processor(stoi, line_len=None):
    """构造本请求专属的句长约束处理器；词表缺句读时返回 None（由调用方响亮拒绝）。

    line_len：目标句长（5/7）。有诗体时由 `_STYLE_LINE_LEN` 显式传入，避免「四字起句
    被推断成四言」；杂言/不指定传 None，沿用 meter 的起句推断。

    口径与 tools/prosody_eval.py 一致：
      - punct_ids     「，」「。」（可作断句的标点）
      - non_hanzi_ids 词表**全部**非汉字：既定义「什么不算句长」，也在未满句长时被整体屏蔽。
                      必须全量——漏掉标点会让标点被误计成汉字、约束静默失效
      - newline_id    换行符（「。」断句后放行一次）；用 `is None` 显式判定，
                      因换行 id 恰为 0，任何 `or` 写法都会把它当假值吞掉

    每请求新建一个：处理器把推断出的句长 L 冻结在闭包里，共用会串台。
    """
    punct_ids = [stoi[c] for c in ("，", "。") if c in stoi]
    if len(punct_ids) != 2:
        return None
    return meter.make_meter_processor(
        punct_ids, stoi["，"], stoi["。"], line_len=line_len,
        non_hanzi_ids=[i for c, i in stoi.items() if not ("\u4e00" <= c <= "\u9fff")],
        newline_id=stoi.get("\n"))


def make_repetition_processor(penalty):
    """乘性重复惩罚处理器：`penalty == 1.0` 返回 None（调用方视同不启用，旧路径零开销）。

    只罚**本次续写**已生成的 token：首次调用时把 idx 长度记为起点并冻结，
    主人给的起句一个字都不罚（起句是给定条件，不该被降权）。
    正分除以 penalty、负分乘以 penalty，两个方向都是「更不可能」。
    """
    if penalty == 1.0:
        return None
    state = {"start": None}

    def processor(logits, idx):
        if state["start"] is None:              # 首次调用：此刻 idx 只含起句，长度即起点
            state["start"] = idx.shape[1]
        uniq = bnp.unique(idx[0][state["start"]:])
        if len(uniq) == 0:                       # 尚无续写 token：原样放行
            return logits
        out = logits.copy()
        v = out[uniq]
        out[uniq] = bnp.where(v > 0, v / penalty, v * penalty)
        return out
    return processor


def _compose_processors(*procs):
    """按给定顺序串联 logits 处理器；全为 None 时返回 None（不引入任何额外运算）。"""
    live = [p for p in procs if p is not None]
    if not live:
        return None
    if len(live) == 1:
        return live[0]

    def pipeline(logits, idx):
        for p in live:
            logits = p(logits, idx)
        return logits
    return pipeline


def _poem_target_of(style, done_half_lines):
    """返回「下一个成篇边界」所需的半句数；无诗体返回 None。

    绝句成篇 4 半句、律诗 8 半句；起句若已满一篇，则目标顺延到下一篇（便于「继续写」）。
    半句按起句里的逗号/句号计，与 meter 的断句口径一致。
    """
    unit = _STYLE_HALF_LINES.get(style)
    if unit is None:
        return None
    return (done_half_lines // unit + 1) * unit


def _pattern_len_of(style):
    """诗体 → 目标句长（5/7）；杂言与不指定返回 None（沿用格律工具的推断）。"""
    return _STYLE_LINE_LEN.get(style)


def _mean_logprob_from_logits(logits, ids, start):
    """续写片段的平均对数似然（nats，≤0）：纯数学，便于脱网对拍。

    ids 为 [1,T]，logits 为 [T,V]（与 ids 同长）；预测 ids[t] 用 logits[t-1]。
    故取 logits[start-1 : ...] 与 ids[start:] 逐位对齐，逐位 log-softmax（max 平移防溢出）。
    """
    tgt = onp.asarray(ids)[0][start:]
    if len(tgt) == 0:                        # 一个 token 都没续（极端取消情形）
        return 0.0
    x = onp.asarray(logits)[start - 1:start - 1 + len(tgt)]
    m = x.max(axis=-1, keepdims=True)
    lse = onp.log(onp.exp(x - m).sum(axis=-1, keepdims=True)) + m
    picked = x[onp.arange(len(tgt)), tgt]
    return float((picked - lse[:, 0]).mean())


def _mean_logprob(model, ids, start):
    """跑一次全量前向取平均对数似然；只在 n>1 选优时调用，n=1 不付这份开销。"""
    return _mean_logprob_from_logits(as_numpy(model.forward(ids))[0], as_numpy(ids), start)


def _strip_special(text):
    """剥掉模型可能吐出的诗体特殊 token（itos 中它们是字面量），避免污染格律打分。"""
    for tok in train.SPECIAL_TOKENS:
        text = text.replace(tok, "")
    return text


def _score_candidate(text, pattern_len):
    """候选打分：总分复用 prosody.score_candidate，分项供前端展示（同一套函数，无口径漂移）。"""
    score = prosody.score_candidate(text, pattern_len=pattern_len)
    lens = prosody.line_len_of(text, prosody.DEFAULT_PUNCT)
    expect = pattern_len if pattern_len is not None else (lens[0] if lens else prosody.DEFAULT_LINE_LEN)
    detail = {"line_len": round(prosody.check_line_len(text, expect), 4),
              "rhyme": round(prosody.check_rhyme(text).main, 4),
              "tone": round(prosody.check_tone(text, pattern_len).main, 4)}
    return round(score, 6), detail


def _candidate_key(c):
    """选优排序键（配合 reverse=True，越大越靠前）。

    先按「结构完整」分档：句长满 记 1，否则 0——残缺候选再通顺也压不过完整者；
    完整档内部按 **语言流畅度 logprob** 取高者，专治「格律满分但文字堆砌」；
    押韵/平仄并入格律总分 score 最后殿后。这样主选「最像人话的完整诗」，
    避免「只有一版押韵、其余都更通顺」时被满韵的生硬句独苗绑架。
    """
    formed = 1 if c["line_len"] >= 0.999 else 0
    return (formed, c["logprob"], c["score"])


def _rank_candidates(items, pattern_len):
    """给候选补打分与名次：结构完整优先，完整内按 logprob 取最通顺（见 _candidate_key）。

    items 每项须含 text（续写文本）、full（打分文本 = 起句 + 续写）、logprob、tokens；
    full 只在打分时用，排完即移除，绝不落进响应。
    """
    for it in items:
        it["score"], detail = _score_candidate(it.pop("full"), pattern_len)
        it.update(detail)
    items.sort(key=_candidate_key, reverse=True)   # 稳定排序，同键保持生成序
    for i, c in enumerate(items):
        c["rank"] = i + 1
    return items


def load_serving_model(path):
    """载入推理权重档，返回 (model, stoi, itos)。

    词表按当前语料重建（`train.load_corpus()`），辅助头配置由档内参数自动识别
    （`rhyme_head.W` 列数定 n_rhyme、有无 `tone_head.W` 定 use_tone）。按名载参后
    断言无缺失参数——配置与档不符必须报错，绝不能静默保留随机初始化。
    """
    d = onp.load(path)
    names = set(d.files)
    n_rhyme = int(d["rhyme_head.W"].shape[1]) if "rhyme_head.W" in names else 0
    use_tone = "tone_head.W" in names
    _text, _chars, stoi, itos, _data, _special = train.load_corpus()
    model = GPT(vocab_size=len(stoi), n_rhyme=n_rhyme, use_tone=use_tone, **ARCH)
    missing = train.load_params_partial(path, model)
    assert missing == 0, f"{path} 有 {missing} 个参数未载入（辅助头配置与档不符），拒绝服务"
    return model, stoi, itos


_INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>极简 LLM 试玩台</title>
<style>
  :root { --bg:#0f1115; --card:#171a21; --line:#262b36; --fg:#e6e8ee; --dim:#9aa3b2; --accent:#5b8cff; }
  * { box-sizing: border-box; }
  body { margin:0; min-height:100vh; background:var(--bg); color:var(--fg);
         font:15px/1.7 "Microsoft YaHei", system-ui, sans-serif;
         display:flex; justify-content:center; padding:32px 16px; }
  .card { width:min(780px,100%); background:var(--card); border:1px solid var(--line);
          border-radius:14px; padding:24px; }
  h1 { margin:0 0 4px; font-size:20px; }
  .hint { color:var(--dim); font-size:13px; margin-bottom:16px; }
  textarea { width:100%; height:84px; resize:vertical; padding:10px 12px; border-radius:10px;
             border:1px solid var(--line); background:#0d0f14; color:var(--fg); font:inherit; }
  .row { display:flex; flex-wrap:wrap; gap:14px; align-items:center; margin-top:14px; }
  label { color:var(--dim); font-size:13px; }
  select, input[type=number] { background:#0d0f14; color:var(--fg); border:1px solid var(--line);
             border-radius:8px; padding:6px 8px; font:inherit; }
  input[type=number] { width:76px; }
  input[type=range] { width:110px; vertical-align:middle; }
  button { margin-left:auto; padding:9px 24px; border:0; border-radius:9px; background:var(--accent);
           color:#fff; font:inherit; font-weight:600; cursor:pointer; }
  button:disabled { opacity:.55; cursor:wait; }
  button.chip { margin-left:0; padding:6px 16px; background:#20252f; color:var(--fg);
                border:1px solid var(--line); font-weight:500; }
  button.chip:hover { border-color:var(--accent); }
  pre { margin:16px 0 0; padding:14px 16px; min-height:96px; white-space:pre-wrap;
        word-break:break-all; background:#0d0f14; border:1px solid var(--line);
        border-radius:10px; font:inherit; }
  .meta { color:var(--dim); font-size:12px; margin-top:8px; min-height:18px; }
</style>
</head>
<body>
<div class="card">
  <h1>极简 LLM 试玩台</h1>
  <div class="hint">起句可含诗体标签（如 &lt;五绝&gt;）；句长约束会强制每半句五/七字并以逗号、句号收尾。</div>
  <div class="row" id="presets">
    <button class="chip" data-style="五绝" data-max="26">五绝</button>
    <button class="chip" data-style="七绝" data-max="34">七绝</button>
    <button class="chip" data-style="五律" data-max="52">五律</button>
    <button class="chip" data-style="七律" data-max="68">七律</button>
    <button class="chip" data-style="" data-max="64">自由</button>
  </div>
  <textarea id="p">床前明月光</textarea>
  <div class="row">
    <label>诗体
      <select id="s">
        <option value="">不指定</option><option>五绝</option><option>七绝</option>
        <option>五律</option><option>七律</option><option>杂言</option>
      </select>
    </label>
    <label>续写 <input id="n" type="number" value="64" min="1" max="120"></label>
    <label>温度 <input id="t" type="range" min="0.1" max="1.5" step="0.1" value="0.8"><span id="tv">0.8</span></label>
    <label>重复惩罚 <input id="rp" type="range" min="1" max="1.5" step="0.05" value="1.1"><span id="rpv">1.1</span></label>
    <label><input id="m" type="checkbox"> 句长约束</label>
    <label><input id="best" type="checkbox"> 选优8版</label>
    <label><input id="st" type="checkbox" checked> 流式</label>
    <button id="go">生成</button>
    <button id="retry" class="chip">换一版</button>
    <button id="stop" class="chip" hidden>停止</button>
    <button id="copy" class="chip">复制</button>
    <button id="cont" class="chip">继续</button>
  </div>
  <pre id="out"></pre>
  <div class="meta" id="meta"></div>
</div>
<script>
const $ = id => document.getElementById(id);
$('t').addEventListener('input', () => { $('tv').textContent = $('t').value; });
$('rp').addEventListener('input', () => { $('rpv').textContent = $('rp').value; });
$('p').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); run(); } });
$('go').addEventListener('click', run);
$('stop').addEventListener('click', () => { if (ac) ac.abort(); });   // 真断连 → 服务端真停
$('retry').addEventListener('click', () => {
  if (cands.length > 1 && candIdx + 1 < cands.length) { candIdx++; showCandidate(); }
  else run();                                     // 候选轮完（或无候选）再要一批
});
$('copy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('out').textContent); $('meta').textContent = '已复制'; }
  catch (e) { $('meta').textContent = '复制失败：' + e; }
});
$('cont').addEventListener('click', () => {
  $('p').value = $('out').textContent;            // 整首作新起句；诗体保留 → 服务端去重接得上
  run();
});
$('best').addEventListener('change', () => {
  $('st').disabled = $('best').checked;        // 选优必等全部候选，流式只能是假流式
  if ($('best').checked) $('st').checked = false;
});
// 各体裁成篇 token 数（汉字 + 标点 + 换行）：起句已占多少就扣多少，避免诗尾多出残句
const FULL_LEN = { '五绝': 26, '七绝': 34, '五律': 52, '七律': 68 };
document.querySelectorAll('#presets button').forEach(b => b.addEventListener('click', () => {
  const st = b.dataset.style;
  $('s').value = st;                           // 诗体一并锁句长与标签
  const start = $('p').value.replace(/<[^>]*>/g, '');
  $('n').value = st ? Math.max(1, FULL_LEN[st] - [...start].length + 8) : 64;  // +8 余量，配合服务端成篇收笔
  if (st) $('m').checked = true;               // 有诗体即默认开句长约束
}));

let ac = null, cands = [], candIdx = 0, lastPrompt = '';

function showCandidate() {
  const c = cands[candIdx];
  $('out').textContent = lastPrompt + c.text;
  $('meta').textContent = '候选 ' + (candIdx + 1) + '/' + cands.length +
    ' · 格律分 ' + c.score.toFixed(2) + ' · 句长 ' + c.line_len.toFixed(2) +
    ' · 押韵 ' + c.rhyme.toFixed(2) + ' · 平仄 ' + c.tone.toFixed(2) +
    ' · logprob ' + c.logprob.toFixed(2) + ' · tokens ' + c.tokens;
}

async function run() {
  const body = {
    prompt: $('p').value,
    max_tokens: +$('n').value,
    temperature: +$('t').value,
    repetition_penalty: +$('rp').value,
    stream: $('st').checked
  };
  if ($('s').value) body.style = $('s').value;
  if ($('m').checked) body.enforce_meter = true;
  if ($('best').checked) { body.n = 8; body.stream = false; }

  lastPrompt = body.prompt;
  cands = []; candIdx = 0;
  $('out').textContent = body.prompt;
  $('meta').textContent = '生成中…';
  $('go').disabled = true;
  $('stop').hidden = !body.stream;          // 非流式点了也停不了服务端，索性不给按
  ac = new AbortController();
  const t0 = performance.now();
  try {
    const resp = await fetch('/v1/completions', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body), signal: ac.signal
    });
    if (!body.stream) {
      const d = await resp.json();
      if (!resp.ok) { $('out').textContent = '错误：' + (d.detail || d.error); return; }
      $('out').textContent = body.prompt + d.text;
      cands = d.candidates || [];
      let meta = 'tokens ' + d.tokens + ' · 排队 ' + d.queued_ms + 'ms · 推理 ' + d.elapsed_ms + 'ms';
      if (d.candidates) {                       // 选优：亮出榜首的格律分项
        const c = d.candidates[0];
        meta += ' · 候选 ' + d.candidates.length + ' · 格律分 ' + c.score.toFixed(2) +
                ' · 句长 ' + c.line_len.toFixed(2) + ' · 押韵 ' + c.rhyme.toFixed(2) +
                ' · 平仄 ' + c.tone.toFixed(2);
      }
      $('meta').textContent = meta;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 2);
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (payload === '[DONE]') continue;
        const ev = JSON.parse(payload);
        if (ev.token) $('out').textContent += ev.token;
        else if (ev.error) $('out').textContent += '\n[' + (ev.detail || ev.error) + ']';
      }
    }
    $('meta').textContent = '流式结束 · 耗时 ' + (performance.now() - t0).toFixed(0) + 'ms';
  } catch (e) {
    if (e && e.name === 'AbortError') $('meta').textContent = '已停止';
    else $('out').textContent += '\n请求失败：' + e;
  } finally {
    $('go').disabled = false;
    $('stop').hidden = true;
    ac = null;
  }
}
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    """HTTP 路由、参数校验、SSE 写回。

    engine/tracker/stoi 一律经 `self.server.*` 取——**严禁类属性**：类属性全进程共用，
    起第二个服务即覆盖第一个，测试串台。
    """

    protocol_version = "HTTP/1.1"

    # ---------- 路由 ----------

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self._send_html(_INDEX_HTML)
        elif path == "/stats":
            self._send_json(200, self.server.tracker.summary())
        elif path == "/health":
            self._send_json(200, {"status": "ok", "model": self.server.model_path,
                                  "ctx_len": self.server.ctx_len})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if urlsplit(self.path).path != "/v1/completions":
            self._send_json(404, {"error": "not found"})
            return
        params, err = validate_params(self._read_body(), self.server.stoi, self.server.ctx_len)
        if err is not None:
            status = err["status"]
            self._send_json(status, {k: v for k, v in err.items() if k != "status"})
            return
        if params["stream"]:
            self._stream_completion(params)
            return

        req = Request(params)
        self.server.engine.submit(req)
        if not req.done.wait(self.server.timeout):
            req.cancelled = True            # 先插旗、再写 504：防推理线程继续写已断开的连接
            self._send_json(504, {"error": "inference timeout"})
            return
        if req.error is not None:
            self._send_json(500, {"error": "inference failed",
                                  "type": type(req.error).__name__,
                                  "detail": str(req.error)})
            return
        self.server.tracker.record(req.result["elapsed_ms"])
        self._send_json(200, req.result)

    # ---------- 流式（SSE） ----------

    def _stream_completion(self, params):
        """流式生成：先发 SSE 响应头，再逐 token 推送，末尾以 [DONE] 收尾。

        响应头一旦发出，状态码即锁死——此后任何异常都不能再改状态码（HTTP 协议使然），
        只能以一条 data: {"error": ...} 事件如实告知并立即收尾；故流式下的超时不回 504，
        改为在事件流内报错（非流式超时仍回 504）。

        取消协议（§6.3）：客户端半路断开时写 socket 会抛 BrokenPipeError /
        ConnectionAbortedError / OSError，捕获后置 req.cancelled = True 并停止写，
        推理线程据此不再回调——绝不让唯一的推理线程被已断开的连接拖垮。

        已知限制：on_token 在推理线程里直接写 socket，与超时收尾路径共用同一 wfile，
        故用 _sse_lock 串行化两处写入，避免事件行交错。
        """
        self._sse_lock = threading.Lock()
        self.close_connection = True                    # 无 Content-Length，以断连标记响应结束
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Connection", "close")         # send_header 会同步置 close_connection
        self.end_headers()

        req = Request(params)
        req.on_token = lambda ch: self._sse_token(req, ch)
        deadline = time.time() + self.server.timeout
        self.server.engine.submit(req)
        while not req.done.wait(0.2):
            if time.time() > deadline:
                req.cancelled = True                    # 先插旗：推理线程立即停止回调
                self._sse_send({"error": "inference timeout"})
                self._sse_raw("[DONE]")
                return
        if req.error is not None:
            self._sse_send({"error": "inference failed",
                            "type": type(req.error).__name__,
                            "detail": str(req.error)})
        elif not req.cancelled:
            self.server.tracker.record(req.result["elapsed_ms"])
        self._sse_raw("[DONE]")

    def _sse_token(self, req, ch):
        """推理线程回调：推一个 token 事件；连接已断则插旗令后续回调全部跳过。"""
        if req.cancelled:
            return
        if not self._sse_send({"token": ch}):
            req.cancelled = True

    def _sse_send(self, obj):
        """按 JSON 编码推一条 SSE 事件，返回 False 表示连接已断。"""
        return self._sse_raw(json.dumps(obj, ensure_ascii=False))

    def _sse_raw(self, text):
        """裸推一条 SSE 事件（text 原样作 data 内容）并立即 flush，返回 False 表示连接已断。

        flush 不可省：不刷新则事件攒在缓冲区里一并发出，流式退化为一次性返回。
        写入异常是本服务唯一允许静默的场景——客户端已断开，报了也无人可收；
        但必须返回 False 让调用方插旗停止，保住推理线程（§6.3）。
        """
        payload = ("data: %s\n\n" % text).encode("utf-8")
        try:
            with self._sse_lock:
                self.wfile.write(payload)
                self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionAbortedError, OSError):
            return False

    # ---------- 基础设施 ----------

    def _read_body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return b""
        return self.rfile.read(n) if n > 0 else b""

    def _send_json(self, status, obj):
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_html(self, html):
        payload = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def create_server(model, stoi, itos, ctx_len=ARCH["ctx_len"], host="127.0.0.1", port=0,
                  timeout=60.0, cap=200, model_path=""):
    """装配 Engine + Tracker + ThreadingHTTPServer，返回 (srv, engine, port)。

    port=0 由系统分配空闲端口（测试用），实际端口从 srv.server_address 读回。
    服务在后台 daemon 线程里 serve_forever，调用方负责 shutdown()/server_close()。
    """
    engine = InferenceEngine(model, itos, ctx_len=ctx_len)
    engine.start()
    tracker = Tracker(cap=cap)
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    # 实例挂载（严禁类属性）：每个服务各持自己的一套，多实例不串台
    srv.engine = engine
    srv.tracker = tracker
    srv.stoi = stoi
    srv.ctx_len = ctx_len
    srv.timeout = timeout
    srv.model_path = model_path
    threading.Thread(target=srv.serve_forever, name="http", daemon=True).start()
    return srv, engine, srv.server_address[1]


def main(argv=None):
    base = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="极简 LLM 推理服务")
    ap.add_argument("--model", default=os.path.join(base, "model-gelv-m3.npz"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--timeout", type=float, default=60.0, help="单请求等待上限（秒）")
    ap.add_argument("--cap", type=int, default=200, help="/stats 环形缓冲容量")
    args = ap.parse_args(argv)

    model, stoi, itos = load_serving_model(args.model)
    srv, engine, port = create_server(model, stoi, itos, ARCH["ctx_len"], host=args.host,
                                      port=args.port, timeout=args.timeout, cap=args.cap,
                                      model_path=args.model)
    print(f"serving on http://{args.host}:{port}  model={args.model}", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("shutting down", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()
        engine.stop()


if __name__ == "__main__":
    main()
