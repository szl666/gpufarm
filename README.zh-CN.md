# gpufarm

[English](README.md) | 中文

占住 GPU，在上面跑一个任务队列，任务之间从不把卡交还给调度器；作业被杀后自动重新提交。gpufarm 支持 Slurm 集群，也支持没有调度器的 GPU 服务器。只依赖 Python 标准库（3.8+），没有第三方依赖。

它来自几个月来在共享集群上跑长期训练的实际需要：卡一释放就被别人拿走，管理员会整批取消作业，GPU 会故障，登录节点会杀掉脱离会话的进程。**代码里不出现任何主机名、用户名或路径。** 各集群之间的差异全部放在一份配置文件里。

## 功能

| 功能 | 命令 | 做什么 |
|---|---|---|
| **任务农场** | `gpufarm add` / `worker` | 每个 worker 在整个分配期内占着一张卡，在同一个进程里循环「领任务 → 跑 → 提交 → 领下一个」，任务之间从不把卡交还给调度器 |
| **出错或空闲也不退出** | `worker` | 任务失败、队列为空、舰队暂停、输入未就绪、GPU 故障时都继续占着卡。只在收到腾空指令、分配即将到期（排队的后继会接班）或收到 SIGTERM 时退出 |
| **自动抢卡** | `claim` / `daemon start claim` | 保持足够多的 worker 在跑以占住 `target_gpus` 张卡，另外留 `standby` 个后继在后面排队。按 GPU 数计，不按作业数计 |
| **被杀自动重跑** | `job add` / `daemon start keepalive` | 注册过的作业消失后（被管理员取消、到达时限、节点重启）自动重新提交，并从检查点续跑。七道闸防止从零重开、两份同时写一个 run 目录、以及崩溃循环 |
| 跨站点看门狗与迁移 | `watch` / `migrate`（在工作站上跑） | 重启各站点上挂掉的守护进程；作业排队太久时，迁到有空卡的后备站点 |
| 运维 | `status` `stalls` `gpu-health` `orphans` `dedup` | 按任务自身节奏校准的停滞检测、故障卡检测、孤儿进程清扫、重复作业清理 |

## 安装

```bash
rsync -a --exclude .git ~/gpufarm/ <站点>:gpufarm/    # 不需要 pip install
ssh <站点> python3 gpufarm/bin/gpufarm -h             # 任何 python3 >= 3.8 都行
# 可选：pip install -e ~/gpufarm 之后直接用 `gpufarm`
```

每台机器部署同一份配置 `~/.config/gpufarm/config.json`（也可以用 `--config` / `$GPUFARM_CONFIG` 指定）。每个进程用 `--site`（或 `$GPUFARM_SITE`、`default_site`）选自己那一节。从 [`examples/config.example.json`](examples/config.example.json) 改起；`gpufarm config` 打印解析后的配置。

```bash
gpufarm --site clusterA init        # 创建状态目录和 CONTROL.json
```

## 用法一：任务农场 + 自动抢卡

```bash
# 添加任务。命令放在 -- 之后，或者用 --spec task.json。
# {placeholder} 用站点的 vars 展开。
gpufarm add band_gap --priority 10 --est 6h --requires '{data}/band_gap.parquet' \
    -- bash '{code}/run_task.sh' '{name}'

# 占 16 张卡，另留 2 个后继排队
gpufarm control --target 16 --standby 2
gpufarm claim --dry-run             # 先看会提交什么
gpufarm daemon start claim          # 常驻：每 fleet.interval 秒补一次

gpufarm status                      # 队列、认领、作业、守护进程、保活作业
gpufarm control --pause             # 不领新任务，但卡继续占着
gpufarm control --preempt band_gap  # 让它停下并交还队列（不算失败）
gpufarm control --drain <worker-id> # 这个 worker 做完当前任务后退出
gpufarm requeue band_gap            # 失败满 max_attempts 被停放的任务，修好后重新放行
```

`CONTROL.json` 每一轮都会重新读取，所以**调整舰队规模不需要重启**。`control` 写完后会重新读一遍文件，打印盘上实际的值。

**任务命令的约定**（模板见 [`examples/run_task.sh`](examples/run_task.sh)）：

| 退出码 | 含义 | worker 的处理 |
|---|---|---|
| 0 | 完成 | 写 `done/`，领下一个任务 |
| 130 | 按要求在检查点停下 | 释放，不计失败次数 |
| 75 | 暂时性失败 | 释放，稍后重试，不计失败次数 |
| 其他 | 失败 | `attempts + 1`；满 `max_attempts` 后停放；worker 继续跑别的任务 |

因 SIGTERM、抢占或停滞而停下的任务一律**释放，绝不记为失败**，所以任务必须能从自己的检查点续跑。

**调试一个任务**：任务出错时节点不会被释放；你改好代码后，它从检查点继续。

```bash
gpufarm add mytask --max-attempts 1 -- bash '{code}/run_task.sh' '{name}'   # 1：出错就停放，不自动重试
gpufarm control --target 1 && gpufarm claim                                   # 起一个 worker
# ……出错了：worker 日志提示任务已停放，卡继续占着
tail -f ~/gpufarm-state/logs/tasks/mytask.log                                 # 看报错
# ……改代码（脚本每次都是重新启动的，worker 不用重启）。
#    要改命令或参数：gpufarm add mytask --replace ...
gpufarm requeue mytask                                                        # 一个 idle_poll 周期内重新开跑
```

这依赖两点：脚本能从检查点续跑（见 `examples/run_task.sh`）；`idle_policy` 是 `hold`（默认值；在 `match-work` 下，空闲的 worker 过 `idle_exit_minutes` 分钟会退出）。默认 `max_attempts` 是 3，而 worker 会立刻重试，你还没改完，三次机会就已经用光了。调试时设成 1。`job add` 保活作业不适合这种情况：它出错时调度器作业就结束了，节点会被释放。

**多卡任务**：`gpufarm task submit <task> --gpus 4 --time 2-00:00:00` 先把任务挂起（这样没有 worker 能领走它），再把它注册成一个保活作业，由这个作业用 `task exec` 认领并运行。队列里始终只有一个认领者、一份结果，作业被杀了也会回来。

## 用法二：被杀后会自动回来的长作业

适用于每个作业就是一次训练、自带检查点、所在集群可能整批取消作业的场景：

```bash
gpufarm job add kvrh-f3 --gpus 1 --time 14:00:00 \
    --done-when '{runs}/arm/fold-3/test_predictions.json' \
    --resume-from '{runs}/arm/fold-3/last-state.pt' --fresh \
    --fingerprint-file '{runs}/arm/ARGS.txt' --expect 'ARGS: ...' \
    --sync '{runs}/arm/fold-3' --verify '{data}/graphs.npz' \
    --submit -- bash '{code}/train.sh' --fold 3
# 或者：gpufarm job add --spec examples/job.example.json --submit

gpufarm daemon start keepalive      # 常驻；每 keepalive.interval 秒走一遍
gpufarm job list                    # 每个作业的状态和最近一次判定
gpufarm keepalive tick --dry-run    # 看这一轮会做什么
```

**以后在这个站点上提交长作业，只用 `job add --submit`。** 手写的 `sbatch` 不在注册表里，一旦被杀就再也不会回来。

每一轮按顺序让每个作业通过这些闸：

1. 完成标记存在 → 跳过。
2. 同名作业已在队列中（R/PD/CG）→ 跳过。绝不能有两份同时写一个 run 目录。
3. 作业已迁到别的站点 → 跳过。
4. 没有检查点：作业没标 `fresh` → **拒绝**（否则会从零重开）。以前见过检查点、现在没了 → **拒绝**。
5. 指纹文件（例如 ARGS.txt 的第一行）对不上 → **拒绝**（参数漂移会让结果不可比）。
6. 连续 N 次重新提交检查点都没动，或 24 小时内提交过多 → **拒绝**（崩溃循环）。
7. 第一次发现作业消失时，先等一轮再重新提交（去抖：在 NFS 上，作业可能已经离开队列，而它的完成标记还不可见）。

全部通过后才重新提交，而且总是带**有限的时限**。拒绝的原因修好之后，用 `gpufarm job reset <name>` 解除。每一轮都持有锁，所以手动 tick 和守护进程不会同时提交。万一已经出现重复，保留最早的那个，取消其余的（只针对注册表里的名字）。

## 用法三：没有调度器的 GPU 服务器

设置 `"scheduler": "local"`，在 `local.gpus` 里列出可用的卡。命令和用法一、二相同：

- `claim` 在每张空卡上起一个 worker（死掉的 worker 下一轮会被补上）；
- `job add --submit` 把作业放到一张空卡上，被杀或机器重启后由 keepalive 补回来；
- 空卡按**预留**跟踪：每个启动的作业都记录它分到的卡。只看 `memory.used` 不够，因为训练进程要几十秒才申请显存，在那段时间里同一张卡看起来是空的，会被分给第二个作业；
- 作业用 setsid 双 fork 启动，所以 ssh 断开不受影响，结束后也不会留下占着预留的僵尸进程。

## 用法四：工作站看门狗 + 跨站点迁移

```bash
gpufarm watch                              # 前台运行，或装成 systemd 用户服务（examples/gpufarm-watch.service）
gpufarm watch --ticks 1 --dry-run          # 只看，不动
gpufarm migrate kvrh-f3 --from clusterA --to box --dry-run
gpufarm remote clusterA -- status          # 在某个站点上运行任意 gpufarm 命令
```

每一轮，对 `watch.sites` 中的每个站点，看门狗重启心跳已过期的守护进程。满足以下全部条件时，它会迁移一个注册作业：作业排队超过 `pending_limit`；作业有 `migrate.sync` 列表；`fallback` 里某个站点有足够的空卡。迁移过程如下：

1. `migrate.verify` 中的每个输入文件在两个站点上的 md5 必须相同。重建的缓存可能有细微差别，在不同的数据上续跑会悄悄改变训练数据。
2. 先在源站点取消作业并标记为已迁走，这样源站点的 keepalive 不会把它重新提交，也就不会有两台机器训练同一个 run。看门狗随后确认作业已离开源站点的队列。
3. 经工作站用 rsync 复制 `migrate.sync` 中的路径（站点之间常常互不连通）。
4. 在目标站点注册同一份 spec 并立即 tick。spec 里的 `{placeholder}` 用各站点自己的 vars 展开，所以同一份 spec 在两台机器上都指向正确的路径。

排队时长在站点本地计算，因为 squeue 打印的是控制器的本地时间。

## 运维

```bash
gpufarm status [--json] [--html page.html --loop 120]   # HTML 页面在浏览器里自己检查是否过期
gpufarm stalls                    # 输出已停止更新的已认领任务
gpufarm gpu-health [--jobs]       # --jobs：进入我们的每个作业检查它持有的卡
gpufarm orphans --all-nodes [--kill]   # 我们的、ppid 为 1 且匹配 orphans.patterns 的进程
gpufarm dedup [--dry-run]         # 同名重复作业只保留最早的那个
gpufarm gpus --json               # 本站点的空卡数（在 Slurm 上还会检查是否有空闲 CPU）
gpufarm daemon check|stop keepalive
```

## 主要配置

| 键 | 作用 |
|---|---|
| `scheduler` | `slurm` / `local` / `auto` |
| `root` | 状态目录：`queue/`（任务农场）、`jobs/`（保活注册表）、`logs/`、`locks/`。必须在所有节点都能看到的文件系统上 |
| `ssh`、`remote_cmd` | 工作站怎么连到站点、怎么在站点上调用 gpufarm |
| `vars` | spec 中 `{placeholder}` 的取值，每个站点一套；spec 可以加自己的 `vars`（如 `arm`、`fold`）。字面花括号写成 `{{` `}}`；`${VAR}` 原样保留 |
| `env_setup` | 每个作业脚本开头运行的 shell 片段（激活环境等） |
| `slurm.allow_cpus_per_task` / `allow_mem` | 提交过滤器会拒绝这两个参数的集群上设为 false |
| `slurm.default_time` / `allow_unlimited_time` | 默认必须是有限时限：UNLIMITED 的作业永远不会被回填，还会让调度器无法为其他用户的大作业做规划 |
| `slurm.cpus_per_gpu_job` | 统计空卡时把节点 CPU 也算进去（所有 CPU 都已分配的节点，在空闲的卡上也起不了作业） |
| `daemons.mode` | `detach`（setsid），或 `in-job`：登录节点会杀掉 ssh 会话留下的进程时，循环通过 `srun --overlap` 运行在我们自己的一个单卡作业里 |
| `fleet.idle_policy` | `hold`：没活可跑也占着卡。`match-work`：worker 数永远不超过任务数，空闲的 worker 过 `idle_exit_minutes` 分钟退出 |
| `fleet.term_grace` | SIGTERM 到 SIGKILL 的宽限时间；必须小于 Slurm 的 KillWait（默认 30 秒） |
| `fleet.stall_action` | `report` 只报告；`restart` 杀掉停滞的任务并释放，重启次数过多后记为失败 |
| `queue.est_seconds_cap` | 估计耗时的上限。未校准的估计值可能让每个任务看起来都比任何 worker 的剩余时间长，结果谁也不领任务 |

所有默认值以及每个键的说明，见 [`gpufarm/config.py`](gpufarm/config.py) 中的 `DEFAULT_SITE`。

## 目录结构

```
bin/gpufarm             入口（无需安装）
gpufarm/queue.py        NFS 安全的任务队列（mkdir 原子认领、心跳、用 rename 抢回过期认领）
gpufarm/worker.py       pilot worker：占卡、进程组、健康闸、停滞检测、exec_task
gpufarm/claim.py        自动抢卡（纯函数 plan() + tick()）
gpufarm/control.py      通过 CONTROL.json 实时控制
gpufarm/jobs.py         保活注册表和每一轮的各道闸
gpufarm/daemon.py       常驻循环：用锁心跳判活、停止文件、detach / in-job 两种启动方式
gpufarm/watch.py        工作站看门狗和迁移
gpufarm/backends/       slurm.py、local.py；新增一种调度器就是再写一个后端
gpufarm/gpu.py procs.py status.py
examples/               配置、任务、作业、runner 模板、systemd 单元
docs/lessons.md         每条设计规则背后的事故
tests/                  python3 -m unittest（在 tests/ 下运行），包含一个假 Slurm
```

## 测试

```bash
cd tests && python3 -m unittest -v      # 55 个测试，约 45 秒；不需要 GPU，也不需要 Slurm
```

测试覆盖：

- **队列**：12 个进程争抢 40 个任务时，每个任务恰好运行一次；过期认领会被抢回；挂起与多卡执行；失败计数、停放与重新放行。
- **Worker**：失败后继续运行；暂停或输入缺失时占着卡但不领任务；收到 SIGTERM 或被抢占时释放认领并杀掉所有孙进程；重启停滞的任务，之后记为失败。
- **保活**：每一道闸；并发的多轮只提交一次。
- **抢卡**：按 GPU 数做规划。
- **本地后端**：卡的预留、双 fork 启动、已结束作业的清理。
- **端到端**：用假的 sbatch/squeue/scancel，从命令行完整运行一遍「注册 → 被杀 → 从检查点续跑」；看门狗把一个卡在排队中的作业从（假）Slurm 站点迁到本地站点，输入不一致时拒绝迁移。
