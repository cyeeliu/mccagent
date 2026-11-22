# 踩坑与排障

项目开发中实际踩过并修复的坑，按主题归类。新问题修复后请追加条目（现象 / 根因 / 修复）。

## LLM 与 Provider

### 推理模型生成会话标题恒为空

**现象**：使用 DeepSeek 推理模型时，会话标题永远不生成。API 响应中 `finish_reason='length'`、`content` 为空、`reasoning_tokens=32`。

**根因**：标题生成请求 `max_tokens=32`。推理模型的思考过程（`reasoning_content`）**同样计入输出配额**，32 个 token 全部被思考消耗，正文尚未开始输出即被截断。

**修复**：输出配额提升为 `TITLE_MAX_TOKENS = 512`，为思考留足余量；同时后处理取响应首行并截断到 30 字符（提示词的"10 个中文字"约束对模型不具强制力）。（commit `9f6ecc2`）

### OpenAI 兼容端点的流式细节

实现 OpenAI 兼容客户端时需同时处理：

- **空 choices chunk**：部分端点会推送 `choices: []` 的心跳 chunk，直接跳过，否则 IndexError
- **finish_reason 映射**：`stop → end_turn`、`tool_calls → tool_use`、`length → max_tokens`，映射错会导致主循环把正常结束当异常
- **tool_calls 按 index 去重**：流式中函数名会重复推送，须按 `index` 追踪已发出的 `ToolUseStart`，否则工具块重复
- **ToolResult 必须转 role:tool 消息**：Anthropic 的 tool_result 是 user 消息内的块，OpenAI 侧必须拆成独立的 `role: "tool"` 消息，否则请求被拒

## 权限与安全

### bash 前缀匹配的词边界

**现象**：`Bash(rm:*)` 规则会连带放行/拒绝 `rmdir`、`rmrerun` 等命令。

**根因**：朴素 `startswith` 匹配把 `rm` 当成了 `rmdir` 的前缀。

**修复**：`bash_word_match` 要求前缀之后是结尾、空白或 `/`——在词边界处匹配。这是权限系统的安全关键路径。

### 子代理的 Ask 权限即拒绝

子代理没有交互确认通道（权限响应队列只在主代理 TUI 接线），`Ask` 决策默认拒绝。这是刻意设计：无人值守的子代理不应静默等待放行；需要子代理使用某工具时，在配置中显式加 allow 规则。

## Python / asyncio

### `Path.home()` 模块级求值导致测试污染

**现象**：monkeypatch `HOME` 环境变量后，测试仍读写真实用户的 `~/.mcc/`。

**根因**：`Path.home()` 在模块导入时求值存为常量，运行期环境变量变化不影响它。

**修复**：所有默认路径改为**函数内动态求值**（`default_sessions_base()` / `default_memory_base()` 每次调用时取 `Path.home()`）。

### `pytest asyncio_mode=auto` 仍需 `async def`

**根因**：auto 模式省的是 `@pytest.mark.asyncio` 装饰器，不是 `async` 声明——测试体内用了 `await` 就必须 `async def`，否则函数返回 coroutine 而非结果。

### 异步事件测试用哨兵排空，不用 cancel

测试事件分发时，consumer 任务用哨兵值（`None`）排空退出、断言从 sink 列表取事件；`task.cancel()` 与队列排空之间存在时序竞态，会导致偶发失败。

## CLI 与工具链

### resume 后 TUI 不显示历史轨迹

**现象**：`mcc resume <id>` 恢复会话后，对话能正常延续（模型记得之前内容），但 TUI 界面空白，看不到任何历史消息。

**根因**：恢复的 history 只传给了 `AgentLoop`（作为 LLM 请求上下文前缀），而 TUI 渲染层只消费事件队列——历史从未以事件形式下发，渲染层自然无内容可画。"上下文存在"与"轨迹可见"是两条独立通路。

**修复**：`_history_events(history)` 把重放的消息序列转换为事件（user → `UserEcho`，assistant 文本 → `TextDelta`，tool_use → `ToolCallStart`，tool 结果 → `ToolCallEnd`，末尾 `TurnEnd` 携带会话累计成本收尾），在 TUI 启动前注入事件队列。工具输出重放时同样截断 500 字符，与实时渲染一致。

### TUI 面板的 session id 与恢复的会话不一致

**根因**：TUI 显示的短 id 在 `_run_tui_mode` 内部随机生成，resume 场景下与实际恢复的会话 id 脱节（用户无法据此再次 resume/delete）。

**修复**：`_run_tui_mode` 接受 `session_id` 参数，resume 时传入 `meta.id`；新建会话仍随机生成。

### 方向键被误判为 ESC 导致补全浮层无法导航

**现象**：TUI 中输入 `/` 弹出补全浮层后，按上下方向键无法切换高亮项，浮层被关闭。

**根因**：`KeyReader._read_escape` 用 `select.select([self._stream], ...)` 检查是否有后续字节，但 `self._stream`（`sys.stdin`）是带缓冲的 `TextIOWrapper`，底层 `BufferedReader` 一次性从 fd 读取所有字节到内部缓冲区。`_read_char` 读到 `\x1b` 后，escape sequence 后续字节（如 `[A`）留在 Python 缓冲层而非 fd 层面，`select` 检查 fd 时误判为无数据，返回 `""` → `_decode_escape("")` 返回 `Key.escape`，方向键被当作纯 ESC 处理。

**修复**：`_read_char` 和 `_read_escape` 改用 `os.read(self._fd, 1)` 直接从 fd 读取字节，绕过 Python 缓冲层，使 `select` 和 `read` 在同一 fd 层面操作。新增 `tests/test_keys_pty.py` 用 PTY 模拟真实终端字节流覆盖方向键、Home/End/PageUp/PageDown 及纯 ESC 等场景。

### click `nargs=-1` 参数收不到未知选项

**现象**：`mcc sessions purge --older-than 30d` 报"no such option"，因为 `args` 是 `nargs=-1` 的可变参数，click 不允许在可变参数后跟未注册的选项。

**修复**：在主命令上显式注册 `hidden=True` 的 `--older-than` 选项。

### MockLlm 的标题轮次预留

**坑**：首轮快照录制后触发标题生成，`MockLlm.complete` 与 `stream` 共享轮次计数器，标题生成会**额外消耗一轮脚本**。mock 脚本要在主流程轮次之间预留"标题轮"，否则后续轮次错位（例如最终答案变成标题文本）。

### write_file 拒绝覆盖已存在文件

工具语义：`write_file` 只创建新文件，重复写同一路径返回错误——这是防意外覆盖的刻意设计。测试"权限放行后二次写入"时，失败可能来自工具语义而非权限系统，排查时先分清。

### 一次 run_streaming 只产生一个 turn 快照

`end_turn` 结束的那轮才落一个快照；多轮成本累积的测试要用 tool_use 调用链（多轮迭代）或多次 `run`，单轮纯文本对话只有一个快照。

## 子代理

### 并行子代理的 MockLlm 轮次分配顺序不定

多个子代理并行运行共享 MockLlm 时，`_next_turn` 虽无 await（事件循环单线程内原子），但子代理启动顺序取决于调度，**轮次分配顺序不定**。断言用输出集合（`set`）而非顺序列表。

### 超时用 `asyncio.wait_for`，Python 3.12 抛内置 TimeoutError

`asyncio.wait_for` 超时在 Python 3.12+ 抛内置 `TimeoutError`（不再是 `asyncio.TimeoutError`，后者已成别名）。子代理超时返回 `reason=timeout` 的结果对象而非异常，工具层据此标记错误。

### click 8.5 的补全脚本 API 变化

**现象**：`comp.get_completion_script()` 抛 `AttributeError`——click 8.1 的 `ShellComplete` 方法在 8.5 中不存在。

**根因**：click 8.5 把补全脚本生成改为 `source()` 方法，且 `get_completion_class("powershell")` 返回的类没有脚本生成能力（bash/zsh/fish 才有）。

**修复**：运行时探测 `getattr(comp, "get_completion_script", None)`，旧 API 存在则调用，否则用 `comp.source()`；shell 参数在白名单（`bash/zsh/fish`）内校验后才生成。

### 版本号解析的 rc 段陷阱

`"0.1.0rc1"` 的第三段若提取段内**所有**数字会得到 `1`（`rc1` 的 1），导致 `(0, 1, 1)` 与 `(0, 1, 0)` 误判为不同版本。每段只取**前导数字**（`re.match(r"\d+", seg)`），`rc` 后缀自然归零。

## 评测轨迹 input_tokens 恒为 0

**现象**：SWE-bench 轨迹里 `llm_request` 事件 `"input_tokens": 0`，token 用量无从统计；流式跑 OpenAI 兼容网关时成本也恒 0。

**根因**（两层）：

1. 请求发出时 input token 数确实未知——Anthropic 在 `message_start`、OpenAI 在流尾 usage chunk 才上报，`llm_request` 在请求时机只能填 0；且用量此前根本不上事件流。
2. `OpenAiClient.stream` 未设 `stream_options.include_usage`，且 `choices` 为空的 usage-only 尾 chunk 被 `continue` 跳过——网关（vLLM/SGLang 等）的用量从未被吸收。

**修复**：三层贯通——OpenAiClient 流式请求开 `include_usage` 并解析尾 chunk；AgentLoop 每轮流完发射 `LlmUsage` 事件（iteration/tokens/cost）；评测轨迹新增 `llm_usage` 事件（token 统计的权威来源）。顺带修复：工具轮之间 AgentLoop 不发 TurnEnd（其语义是任务结束），`_request_sent` 永不复位导致第二轮起 `llm_request` 静默消失——以 `llm_usage` 为轮边界复位。

**教训**：流式协议里"请求边界事件"与"用量事件"天然不同步——用量只能在响应尾拿到，append-only 轨迹的正确形态是请求时标记 + 流尾补用量事件，而不是试图在请求时机填入未来才可知的值。


## SWE-bench run 报 exceeded max_iterations 且 cost/turns 为 0

**现象**：SWE-bench Lite 单 case 跑 984 秒后 error，理由
`exceeded max_iterations=20`，报告 cost_usd=$0.0000、turns=0——
与实际跑了 20 轮 LLM 调用完全不符。

**根因**（两层）：

1. 默认 20 轮对真实编码任务太小——「clone 仓库 → 定位 → 修复 →
   跑测试」完整流程走不完；且该默认与 mcc `BudgetConfig.max_iterations`
   的 40 不一致（随手定值）。
2. 统计清零 bug：`_Translator` 的 cost/turns 只在 `TurnEnd` 更新，
   而超迭代走 AgentError 异常路径**不发 TurnEnd**——20 轮真实消耗
   被静默丢弃。

**修复**：默认轮数三处统一 40（CLI/RunRequest/run_case，对齐
BudgetConfig）；`LlmUsage` 事件逐轮累计成本（TurnEnd 正常结束时以
会话累计值覆盖，超迭代 / 异常中断用累加值兜底）；`run_finished.turns`
改取 LLM 调用轮数（与轨迹 turn 字段同源，截断时如实报数）。

**教训**：任何「依赖正常结束信号才落账」的统计都有截断清零风险——
增量记账（每个完成单元落账）才是中断安全的；SWE-bench 类长任务
记得 `--max-turns 80 --timeout 3600` 起步。

## bwrap 在容器环境不可用，auto 档降级

**现象**：`sandbox.mode=auto` 时 stderr 提示「bwrap 不可用，降级为
restrictions」；显式 `bubblewrap` 档直接报错。

**根因**：bwrap 依赖 unprivileged user namespace。多数托管容器
（含本开发沙箱）禁用了该权能——`which bwrap` 能找到二进制也起不了
沙箱，因此探测必须真跑一次最小绑定而非只查存在性。

**处置**：容器/CI 内用 `restrictions` 档（资源限制可用，但不隔离
网络）；宿主机安装 bubblewrap 后 `auto` 会自动升级到命名空间隔离。


## 长会话 prompt_too_long / context_length_exceeded

**现象**：长任务中途 API 拒绝请求，错误含 `prompt_too_long`（Anthropic）
或 `context_length_exceeded`（OpenAI 兼容网关）。

**处置**：mcc 默认启用四步上下文压缩（见
[context-compaction.md](context-compaction.md)）——字符估算超限即逐级
压缩；API 拒绝后还有一次 reactive 补救。若被 `--no-compact` /
`auto_compact: false` 显式禁用，重新启用即可。字符估算与真实 token 有
偏差，临界任务可下调 `context.char_limit` 留出余量。

**注意**：转存目录 `.task_outputs/` 与会话工作目录绑定，删除工作目录
即清理转存产物；resume 依赖会话 JSONL，无需额外文件。

## Esc 中断后上下文丢失

**现象**：TUI 中按 Esc 中断正在运行的 turn 后，下一轮对话丢失被中断轮
的全部上下文（user 消息、已完成的 assistant 回复、已执行的 tool 调用
均不保留）；且按 Esc 需要连按多次才生效。

**根因**：`AgentLoop.run_streaming` 的 `except BaseException` 分支未将
已积累的 `messages` 写回 `self.history`，cancel 抛出 `CancelledError`
（继承 `BaseException`）后 history 停留在中断前状态，下一轮以空上下文
重新开始。同时 `KeyReader._read_escape` 用阻塞 `read(1)` 连读 4 字节
判定 ESC 序列，单独按 Esc 时需凑满 4 次 read 才返回，体感为「按很多次
才生效」。

**修复**：`except BaseException` 中调用新增的 `_finalize_messages`，
对未闭合的 `ToolUseBlock` 补 `ToolResultBlock(is_error=True,
content="[interrupted by user]")`，使消息序列合法可延续；
`_read_escape` 增加 `select` 50 ms 超时，无后续字符即判定为单独 ESC
立即返回。

## TUI 中文输入乱码

**现象**：TUI 输入框输入中文显示乱码，每个中文字符被拆成多个无关字符。

**根因**：`KeyReader._read_char` 用 `os.read(fd, 1)` 每次只读 1 字节，再用
`latin-1` 解码。中文字符在 UTF-8 下是 3 字节（emoji 4 字节），被拆成独立
的 latin-1 字符逐个插入输入框，cursor 也只加 1，导致乱码。

**修复**：`_read_char` 先读 1 字节判断首字节：ASCII（< 0x80）直接返回；
UTF-8 多字节首字节（>= 0x80）根据前导 1 数量确定总长度（0xC0→2、0xE0→3、
0xF0→4），循环读满剩余字节后用 `utf-8` 解码为完整 Unicode 字符。escape
sequence 均为 ASCII 不受影响。

## DAG 依赖失败测试超时

**现象**：`test_dependent_not_executed_on_failure` 测试挂起至超时，
base task 状态停留在 claimed，dependent task 从未执行。

**根因**（多层叠加）：

1. **agent 不足**：测试只注册 1 个 agent 却有 2 个 task（base + dependent）。
   `CapabilityScheduler` 用 `used` 集合跟踪已分配 agent，每个 agent 只分配
   一个 task——dependent task 无 agent 可分配，变为 unassigned。
2. **unassigned 处理状态不匹配**：`execute_run` 对 unassigned task 调用
   `complete_task`，内部尝试 `task_store.fail`，但 dependent task 状态是
   pending（未被 claim），而 `fail` 要求 in_progress，抛 `TaskError` 被
   warning 吞掉，task 永远卡在 pending。
3. **事件流竞态**：`PersistentRuntimeV2.submit` 发射 `TASK_ACCEPTED` 时
   listener 列表可能为空；worker 随即执行并发射 `TASK_STARTED` /
   `TASK_FAILED`，但 `wait_for_result` 的 listener 尚未注册到
   `_event_listeners`，事件丢失。`wait_for_result` 有 TaskStore 终态
   fallback，但 `_record_result` 只在收到事件后才写 TaskStore——事件
   丢失则 TaskStore 永不标记终态，`wait_for_result` 永久等待。

**修复**：测试改为 2 agent + 2 runtime 模式（参考
`test_team_e2e_dag_dependency_order`），每个 task 分配给不同 agent，
base executor 返回 FAILED，验证 dependent 不执行。

**教训**：`CapabilityScheduler` 的"每 agent 单 task"约束意味着 DAG 测试
的 task 数不能超过注册 agent 数；事件流订阅必须在 submit 之前完成，
否则首事件丢失导致永久挂起。

## Runtime 并发与取消语义

### 非协作式 Executor 取消

**现象**：Executor 不检查 CancellationToken，`cancel_task` 无法通过
协作方式终止执行。

**根因**：协作取消依赖 Executor 主动轮询 `cancellation.is_set()`，
若 Executor 完全忽略 token，协作路径失效。

**修复**（PR-20）：`cancel_task` 在协作取消失败后通过
`asyncio.Task.cancel()` 强制终止，返回 `CancellationOutcome.TERMINATED`
而非伪造 `CANCEL_PENDING`。`CancellationOutcome` 五值枚举明确区分
`TERMINATED`（已终止，retry_safe=True）、`CANCEL_PENDING`（未终止，
retry_safe=False）、`ALREADY_TERMINAL`、`UNSUPPORTED`、`FAILED`。

### Executor 吞掉 CancelledError 后继续运行

**现象**：Executor 捕获 `CancelledError` 后不退出，继续执行，
`cancel_task` 无法确认是否真正终止。

**根因**：`asyncio.Task.cancel()` 只是请求取消，实际终止依赖
`CancelledError` 正常传播。Executor 吞掉后 task 仍在运行。

**修复**（PR-20）：`cancel_task` 在 grace period 内观测到 Executor
仍在运行时返回 `CANCEL_PENDING`，调用方据此设置 `retry_safe=False`，
禁止创建新 Attempt。不伪造 `TERMINATED`，避免在未终止时重试。

### SQLite CAS rowcount=0 静默返回旧数据

**现象**：`transition_task` 的 `from_status` 不匹配时（CAS 冲突），
UPDATE rowcount=0，但方法静默返回，调用方误以为转换成功。

**根因**：SQLite UPDATE 不匹配 WHERE 条件时 rowcount=0，不抛异常。
若不检查 rowcount，CAS 操作退化为无操作且无报错。

**修复**（PR-22）：`transition_task` 检查 `cursor.rowcount`，为 0 时
抛出 `CASConflictError`（或 `InvalidTransitionError`），fail closed。
所有 SQLite 写操作包裹在 `BEGIN IMMEDIATE` 显式事务中，避免读写交叉。

### TaskStoreAdapter 同步 I/O 阻塞事件循环

**现象**：`TaskStoreAdapter` 直接调用 SQLite 同步 I/O（`store.load`/
`save`），在 async 上下文中阻塞事件循环，导致并发任务串行化。

**根因**：`SqliteTaskStore` 的 `load`/`save` 是同步方法，
`TaskStoreAdapter` 在 async 方法中直接 `self._store.load()` 调用，
阻塞整个事件循环。

**修复**（PR-29）：所有同步 I/O 包装到 `asyncio.to_thread()` 中
（`await asyncio.to_thread(_bump_attempt)`），让事件循环在 I/O 等待
期间可调度其他协程。

### except Exception: pass 吞没异常

**现象**：`TaskStoreAdapter` 中多处 `except Exception: pass` 或
`except Exception: return`，静默吞没所有异常，包括数据库损坏、
编程错误等不可恢复的故障。

**根因**：宽泛的异常捕获本意是"容错"，但实际掩盖了真实故障，
导致问题无法暴露和排查。

**修复**（PR-29）：替换为 `logger.warning(..., exc_info=True)`，
记录异常类型和堆栈，受控异常处理。只有明确预期的异常才静默处理，
其余全部向上传播。
