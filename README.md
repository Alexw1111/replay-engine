# replay-engine

这是一个事件驱动的回放引擎，用来回测在同一二元市场的两个交易所上挂单的策略。它模拟排队位置成交、往返延迟、在途订单、下单配额、现金结算，并按到达时间区分每个站点在每个时刻知道什么。引擎负责交易所和网络这一层，策略层另外编写：可以用 Rust 写成独立的 crate，也可以用 Python 写成 `Strategy` 子类。

只用于离线研究，不上交易服务器。

## 约定

- 交易所 `v`：0 为 `pf`（Predict.fun），1 为 `pm`（Polymarket）。各自从对应的站点下单（0 东京，1 都柏林），站点编号和交易所编号相同。
- 方向 `k`：0 为 YES 买单，1 为 NO 买单。按 `1 - b` 卖出 NO，等同于在 `b` 挂 YES 买单，所以卖单记在它竞争的那一方。
- 时间：毫秒，一律用数据源自己的时钟。
- 同一毫秒内的处理顺序：盘口行、成交、到达的消息（订单、通知）、决策。和某笔成交同一毫秒到达的订单拿不到这笔成交，同一毫秒的撤单也逃不过它。

## 不看未来

- 站点 `s` 在时刻 `now` 决策时，只能用 `t + lag <= now` 的数据行。`lag` 由参数 `pf_local_see`、`pm_see`（东京看 pm）、`pf_see`（都柏林看 pf）、`pm_local_see` 给出。
- 原始行情 `Feed` 对策略不可见。策略通过 `Series` 读取自己的信号和模型输出，延迟由 `Series` 内部施加：不管按哪个时刻去问，拿到的都只是那个时刻已经到达本站点的行。lag 为负，或数据的时间戳倒序，都会直接报错。
- 交易所的真实状态（`mkt`）和桌面知道的状态分开保存。成交立即改变前者；策略读到的 `rest`、`s`、`pos` 等，要等消息到达才会变。延迟按往返计算，订单要等回报到达才算生效。
- 一个桌面只能读自己交易所的状态（`c.pos(v)`、`c.rest(v)` 等，`v` 必须是正在决策的那个交易所），以及对方站点已经传过来的两样东西：`c.net_seen(对方)` 和 `c.rest_seen(对方)`。读对方桌面的状态、替对方叫醒决策，回放都会当场报错停下。成交明细和计数器只在回放结束后返回。
- 两个站点之间的消息走同一条连接，后发的不会先到。
- 策略 crate 可以加自己的检查，例如 `nexus_v3_1/replay_rs` 拒绝不在 250 ms 时钟上的模型行。

## 接口

参数 `params` 是标量字典，数组 `arrays` 是 numpy 数组字典，两边只按名字对应。

- 引擎参数及默认值：`python/replay_engine.py` 里的 `DEFAULTS`，含义见 `src/engine.rs` 的 `EP`。
- 行情数组：见 `src/feed.rs` 的 `Feed::from_args`。包括盘口 `pf_t`、`pf_px0/1`、`pf_sz0/1`（每行若干档，最优在前），pm 同名；公允价 `fyes`、`fspr`；成交的时间、方向、价格、数量；决策时刻 `pf_dec_t`、`pm_dec_t`。
- 结果按交易所给出成交，每笔为 `(t_ms, k, 价格, 数量, how)`，价格已含吃单费；另给一个计数器字典。

### Rust 策略

为策略实现 `engine::Strategy`（`begin`、`side`，可选 `wakes`、`on_net`），在 `run(&Args)` 中调用 `engine::run_engine`。导出时一行生成两个入口：

```rust
replay_engine::export!(my_replay, my_replay_many, my::run);
```

`my_replay` 回放一轮。`my_replay_many(calls, n, threads)` 回放一批，在 `threads` 个线程上并行（`std::thread::scope` 加原子计数分发任务），各轮之间不共享任何状态。crate 类型为 `cdylib`。

```python
lib = RE.Library(RE.lib_file(dir, "my_strategy"))
pf_fills, pm_fills, stat = lib.replay("my_replay", params, arrays)
results = lib.replay_many("my_replay", ((p, a) for p, a in jobs), then=lambda i, r: ...)
```

### Python 策略

继承 `RE.Strategy` 并实现 `side(e, v, k, t)`，返回 `RE.KEEP`、`RE.cancel()`、`RE.place(px, size)` 或 `RE.sell(px, size)`，然后调用 `RE.run(strategy, params, arrays)`。交易所机制和 Rust 策略完全相同，只是每次决策都回调 Python 一次，所以慢得多，适合在移植到 Rust 之前先把决策逻辑调对。示例见 `examples/touch_quoter.py`。

`e` 是正在决策的那个桌面的视图，只含它自己交易所的状态，按方向取：`e.rest[k]`、`e.b[k]`、`e.s[k]`、`e.pos[k]`、`e.cost[k]`、`e.hold[k]`（可写）。对方的情况只有 `e.peer_net` 和 `e.peer_rest[k]`，都是对方站点已经传过来的。`e.row[v]` 是本站点已有的两个盘口的最新行号，还没有时是 NaN。`e.wake(t)` 让本桌面在 `t` 再决策一次。

Python 策略自己拿着整轮的数组，引擎拦不住它往后读：盘口只能读到 `e.row[v]` 为止，自己的信号要自己减去延迟。

## 多核

总原则：一轮就是一个任务，轮与轮之间完全独立，所以按轮并行，单轮内部不拆。

| 场景 | 用法 | 说明 |
|---|---|---|
| Rust 策略，至多约 50 核 | `Library.replay_many` | 一个 Python 进程，引擎自己开线程。任务按 8×线程数一块块取，可以是生成器：引擎跑这一块时，Python 同时准备下一块、整理上一块的结果，`then` 也在这时调用。 |
| Rust 策略，50 核以上（64、128 …） | `replay_prep.shard(make, score, items)` | 默认每 48 核一个进程，每个进程各有一组引擎线程。每个进程自己读数据、做任务、算分，进程之间只传 `items` 和分数，不传数组或成交。 |
| Python 策略 | `replay_prep.many(PyJob…)` 或 `shard(..., procs=核数)` | 每个核一个解释器（spawn 进程池）。Windows 上一个进程池最多 60 个进程，超过时自动拆成几个池并排运行。 |

- 线程数取 `REPLAY_THREADS`；没设或不是正数时取本进程可用的核数。Python 3.13 起用 `os.process_cpu_count`，在 Windows 11 上跨所有处理器组；3.12 及以前在 Windows 上最多只算到一个处理器组的 64 核，更多核要设 `REPLAY_THREADS`。
- 一批里输入数组按对象只换算一次；输出按整批一次分配，每轮写入自己的那段。
- 某轮的吃单成交槽位不够时，只把这一轮加大容量重跑，结果不变。其他错误会报出是第几个任务。
- 批量和多进程的结果与逐轮回放逐笔相同，由 `scanners/nexus_v3_1/test_law.py` 的三个测试锁定。

实测（2026-12-28，Core Ultra 7 270K Plus，8P+16E 共 24 核，v3.1 规则，单轮约 6.6 ms）：

- 只算引擎：1、8、16、24 线程分别为 1×、7.3×、12.6×、14.9×。E 核比 P 核慢，所以 24 核到不了 24×。
- 连同 Python 端：24 线程每秒 2,200–2,350 轮，原来逐轮调用时是 1,875 轮。
- 主进程每轮的 Python 开销约 0.13 ms（造任务 0.042，换算数组 0.021，读结果 0.013，算分 0.038）。由此推算，一个进程每秒约能喂 7,700 轮，相当于 50 个左右的核，这就是 `shard` 默认每 48 核一个进程的依据。

以后可以考虑用 free-threaded Python（3.13t 及以上），省掉 `shard` 的进程。现在用的 venv 是 3.12，numpy 等依赖也还没在那个版本上验证。

## 编译与测试

```bash
cargo build --release            # target/release/replay_engine.{dll,so}
cargo test --release             # 18 项引擎测试：延迟、排队、配额、看不到未来、读不到对方桌面等
```

策略层的测试：`scanners/nexus_v3_1/test_law.py`（含批量和多进程）、`scanners/nexus_v3/speed/parity.py`（Rust 与 Python 参考逐个决策对比）、`speed/causal.py`（截断未来数据后，结果不变）。
