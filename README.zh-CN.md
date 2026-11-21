# gpufarm

[English](README.md) | 中文

占卡、跑任务农场、作业被杀自动重跑，做成一个通用工具。支持 Slurm 集群和没有调度器的 GPU 服务器，纯 Python 标准库（3.8+），没有第三方依赖。

这些功能原本散落在 matdata 各个会话里写的两百来个脚本中，主机名、用户名、路径、分区策略全写死在代码里。这里按通用设计重写：**代码里不出现任何主机名或路径**，各集群的差异都放进一份配置文件。原始脚本只保留在本地的 `legacy/` 目录，作溯源参考（见文末）；里面有真实的主机名和用户名，已在 `.gitignore` 中排除，不进仓库。

## 四块功能

| 功能 | 命令 | 做什么 |
|---|---|---|
| **任务农场** | `gpufarm add` / `worker` | 每个 worker 长期占一张卡，在进程内循环「领任务 → 跑 → 提交 → 领下一个」，任务之间不退出，卡不交回调度器 |
| **出错/空闲也不退出** | `worker` | 任务失败、队列为空、暂停、依赖未就绪、GPU 故障时都继续占着卡。只在收到腾空指令、时限将到（排队的后继会接班）或收到 SIGTERM 时退出 |
| **自动抢卡** | `claim` / `daemon start claim` | 让在跑的 worker 占满 `target_gpus` 张卡，另外留 `standby` 个后继排队接班；按 GPU 数而不是作业数计 |
| **被杀自动重跑** | `job add` / `daemon start keepalive` | 注册过的作业消失后（管理员 scancel、超时、节点重启）自动重新提交，从检查点续跑；有七道闸防止从零重开、两份同时写一个目录、崩溃循环 |
| 跨站点看门狗与迁移 | `watch` / `migrate`（在工作站上跑） | 守护进程挂了就重启；作业排队太久且后备站点有空卡时迁过去 |
| 运维 | `status` `stalls` `gpu-health` `orphans` `dedup` | 停滞检测（按任务自身节奏自校准）、坏卡检测、孤儿进程清扫、重复作业去重 |

## 安装

```bash
rsync -a --exclude .git --exclude legacy ~/gpufarm/ <站点>:gpufarm/   # 不需要 pip install
ssh <站点> python3 gpufarm/bin/gpufarm -h                             # 任何 python3 ≥3.8 都能直接跑
# 可选：pip install -e ~/gpufarm 之后直接用 `gpufarm`
```

每台机器放同一份配置 `~/.config/gpufarm/config.json`（也可以用 `--config` 或 `$GPUFARM_CONFIG` 指定），每个进程用 `--site`（或 `$GPUFARM_SITE`、`default_site`）选自己那一节。从 [`examples/config.example.json`](examples/config.example.json) 改起；`gpufarm config` 打印解析后的配置。

```bash
gpufarm --site clusterA init        # 建 state 目录和 CONTROL.json
```

## 用法一：任务农场 + 自动抢卡

```bash
# 加任务（命令放在 -- 之后；也可以 --spec task.json；{placeholder} 用站点 vars 展开）
gpufarm add band_gap --priority 10 --est 6h --requires '{data}/band_gap.parquet' \
    -- bash '{code}/run_task.sh' '{name}'

# 占 16 张卡、另留 2 个后继排队
gpufarm control --target 16 --standby 2
gpufarm claim --dry-run             # 先看会提交什么
gpufarm daemon start claim          # 常驻：每 fleet.interval 秒补一次

gpufarm status                      # 队列、认领、作业、守护进程、注册作业
gpufarm control --pause             # 不领新任务，但卡继续占着
gpufarm control --preempt band_gap  # 让它停下交还队列（不算失败）
gpufarm control --drain <worker-id> # 这个 worker 干完手头的就退出
gpufarm requeue band_gap            # 失败满 max_attempts 的任务，修好后重新放行
```

`CONTROL.json` 每一轮都会重新读取，**改规模不需要重启**。`control` 写完会把文件重新读一遍，打印盘上实际的值。

**任务命令的约定**（模板见 [`examples/run_task.sh`](examples/run_task.sh)）：

| 退出码 | 含义 | worker 的处理 |
|---|---|---|
| 0 | 完成 | 写 `done/`，领下一个 |
| 130 | 按指令在检查点停下 | 释放，不计失败次数 |
| 75 | 暂时性失败 | 释放，稍后重试，不计失败次数 |
| 其他 | 失败 | `attempts+1`，满 `max_attempts` 后停放；worker 继续跑别的 |

被 SIGTERM、抢占、停滞而停下的任务一律**释放而不是记失败**，所以任务自己必须能从检查点续跑。

**调试一个任务**：任务出错后不释放节点，改完代码后续算。

```bash
gpufarm add mytask --max-attempts 1 -- bash '{code}/run_task.sh' '{name}'   # 1 次：出错就停放，不自动重试
gpufarm control --target 1 && gpufarm claim                                   # 起一个 worker
# …出错了：worker 日志提示「已停放」，卡继续占着
tail -f ~/gpufarm-state/logs/tasks/mytask.log                                 # 看报错
# …改代码（脚本每次都是重新启动的，worker 不用重启）；要改命令或参数用 gpufarm add mytask --replace ...
gpufarm requeue mytask                                                        # 一个轮询周期（idle_poll）内重新开跑
```

前提有两条：一是脚本自己能从检查点续跑（模板见 `examples/run_task.sh`）；二是 `idle_policy` 为 `hold`（默认值，`match-work` 下空闲 `idle_exit_minutes` 分钟后会退出）。默认 `max_attempts` 是 3，worker 会立刻重试，你还没改完就把次数用光了，所以调试时设成 1。`job add` 保活作业不适合这种场景：作业出错后调度器作业就结束了，节点会被释放。

**多卡任务**：`gpufarm task submit <task> --gpus 4 --time 2-00:00:00` 会先把任务挂起（worker 领不走），再注册成一个保活作业，作业内用 `task exec` 认领并运行。队列始终只有一个认领者、一份结果，被杀了也会自动重投。

## 用法二：单个长作业被杀自动重跑

适用于每个作业就是一次训练、自带检查点、可能被管理员整批 scancel 的场景：

```bash
gpufarm job add kvrh-f3 --gpus 1 --time 14:00:00 \
    --done-when '{runs}/arm/fold-3/test_predictions.json' \
    --resume-from '{runs}/arm/fold-3/last-state.pt' --fresh \
    --fingerprint-file '{runs}/arm/ARGS.txt' --expect 'ARGS: ...' \
    --sync '{runs}/arm/fold-3' --verify '{data}/graphs.npz' \
    --submit -- bash '{code}/train.sh' --fold 3
# 或者：gpufarm job add --spec examples/job.example.json --submit

gpufarm daemon start keepalive      # 常驻，每 keepalive.interval 秒走一遍
gpufarm job list                    # 每个作业的状态和最近一次判定
gpufarm keepalive tick --dry-run    # 看这一轮会做什么
```

**以后在这个站点上手动提交长作业，一律走 `job add --submit`。** 手投的 sbatch 不在注册表里，被杀之后就不会回来（以前就是这么丢过六条）。

每轮 tick 对每个作业按顺序过这些闸：

1. 完成标记存在 → 跳过
2. 同名作业已在队列（R/PD/CG）→ 跳过，绝不让两份同时写一个 run 目录
3. 已迁到别的站点 → 跳过
4. 检查点不存在：作业没标 `fresh` → **拒绝**（否则会从零重开）；以前见过检查点、现在没了 → **拒绝**
5. 指纹文件（例如 ARGS.txt 第一行）和期望不一致 → **拒绝**（参数漂移会让结果不可比）
6. 连续 N 次重投检查点都没动，或 24 小时内重投过多 → **拒绝**（崩溃循环）
7. 第一次发现作业消失时先等一轮再重投（去抖：NFS 上作业可能已经离开队列，但完成标记还没可见）

之后才以**有限时限**重新提交。被拒绝的作业修好后用 `gpufarm job reset <name>` 解除。tick 期间持有锁，手动 tick 和守护进程不会同时提交；万一已经出现同名重复，保留最早的那个、取消其余的（只动注册表里的名字）。

## 用法三：没有调度器的 GPU 服务器

配置 `"scheduler": "local"`，`local.gpus` 列出可以用的卡。命令和用法一、二完全相同：

- `claim` 在每张空卡上起一个 worker（worker 挂了下一轮会补起来）；
- `job add --submit` 把作业放到一张空卡上，被杀或机器重启后由 keepalive 补回；
- 用**预留**判定空卡：每个启动的作业都记录自己拿到的卡。不能只看 `memory.used`，因为训练进程启动后要几十秒才申请显存，那段时间里同一张卡会被判成空卡、被分给第二个作业；
- 作业以 setsid 双 fork 方式启动，ssh 断开不受影响，结束后也不会留下僵尸进程占着预留。

## 用法四：工作站看门狗 + 跨站点迁移

```bash
gpufarm watch                              # 前台；或装成 systemd 用户服务（examples/gpufarm-watch.service）
gpufarm watch --ticks 1 --dry-run          # 只看不动
gpufarm migrate kvrh-f3 --from clusterA --to box --dry-run
gpufarm remote clusterA -- status          # 在站点上跑任意 gpufarm 命令
```

每一轮对 `watch.sites` 里的每个站点：守护进程心跳过期就重启；注册作业排队超过 `pending_limit`、作业带 `migrate.sync`、并且 `fallback` 里的站点有足够空卡时，执行迁移：

1. `migrate.verify` 里的每个输入文件两边 md5 必须相同（重建的缓存可能有细微差别，在另一份数据上续跑等于换了训练数据）；
2. 先在源站点取消作业并标记"已迁走"（防止源站点的 keepalive 又投回去，造成两台机器同时训同一个 run），确认作业已离开队列；
3. 经工作站 rsync `migrate.sync` 里的路径（站点之间常常互不连通）；
4. 在目标站点注册同一份 spec 并立即 tick。spec 里的 `{placeholder}` 按各站点自己的 vars 展开，所以同一份 spec 在两台机器上都指向正确的路径。

排队时长在站点本地计算（squeue 打印的是控制器的本地时间）。

## 运维命令

```bash
gpufarm status [--json] [--html page.html --loop 120]   # HTML 页在浏览器端判断页面是否过期
gpufarm stalls                    # 输出停止更新的已认领任务
gpufarm gpu-health [--jobs]       # --jobs：进入我们的每个作业检查它持有的卡
gpufarm orphans --all-nodes [--kill]   # ppid=1 且匹配 orphans.patterns 的我们的进程
gpufarm dedup [--dry-run]         # 同名重复作业只保留最早的
gpufarm gpus --json               # 本站空卡数（Slurm 下考虑 CPU 是否也有空）
gpufarm daemon check|stop keepalive
```

## 配置要点

| 键 | 作用 |
|---|---|
| `scheduler` | `slurm` / `local` / `auto` |
| `root` | 状态目录：`queue/`（任务农场）、`jobs/`（保活注册表）、`logs/`、`locks/`。必须放在所有节点都能看到的盘上 |
| `ssh`、`remote_cmd` | 工作站怎么连站点、怎么在站点上调 gpufarm |
| `vars` | spec 里 `{placeholder}` 的取值，每个站点一套；spec 自己的 `vars` 可以追加（如 `arm`、`fold`）。字面花括号写成 `{{` `}}`，`${VAR}` 原样保留 |
| `env_setup` | 每个作业脚本开头执行的 shell 片段（激活环境等） |
| `slurm.allow_cpus_per_task` / `allow_mem` | 提交过滤器拒绝这两个参数的集群设为 false |
| `slurm.default_time` / `allow_unlimited_time` | 默认必须是有限时限：UNLIMITED 的作业永远不会被回填，也会让调度器没法为别人的大作业规划 |
| `slurm.cpus_per_gpu_job` | 空卡计数时把节点 CPU 也算进去（节点 CPU 被占满时，空卡也起不了作业） |
| `daemons.mode` | `detach`（setsid），或 `in-job`（会收割 ssh 残留进程的登录节点上，挂进自己的一个单卡作业里用 `srun --overlap` 跑） |
| `fleet.idle_policy` | `hold`：没活也占着卡；`match-work`：worker 数不超过实际任务数，空闲 `idle_exit_minutes` 分钟后退出 |
| `fleet.term_grace` | SIGTERM 到 SIGKILL 的宽限，必须小于 Slurm 的 KillWait（默认 30 s） |
| `fleet.stall_action` | `report` 只报告；`restart` 会杀掉停滞的任务并释放，超过次数上限就记失败 |
| `queue.est_seconds_cap` | 估计耗时的上限。未校准的估计值可能让所有任务都"超出剩余时限"，导致整个队列没人领 |

完整默认值和每个键的说明见 [`gpufarm/config.py`](gpufarm/config.py) 的 `DEFAULT_SITE`。

## 目录

```
bin/gpufarm             入口（无需安装）
gpufarm/queue.py        NFS 安全的任务队列（mkdir 原子认领、心跳、rename 抢回过期认领）
gpufarm/worker.py       pilot worker：占卡不放、进程组管理、健康闸、停滞检测、exec_task
gpufarm/claim.py        自动抢卡（纯函数 plan() + tick()）
gpufarm/control.py      CONTROL.json 实时控制
gpufarm/jobs.py         保活注册表与 tick 的各道闸
gpufarm/daemon.py       常驻循环：锁心跳判活、停止文件、detach / in-job 两种启动方式
gpufarm/watch.py        工作站看门狗与迁移
gpufarm/backends/       slurm.py、local.py；新增调度器只需再写一个后端
gpufarm/gpu.py procs.py status.py
examples/               配置、任务、作业、runner 模板、systemd 单元
docs/lessons.md         每个设计决定背后踩过的坑
legacy/                 原始的、站点专用的脚本（只在本地，不进仓库）
tests/                  python3 -m unittest（在 tests/ 下运行），含一个假 Slurm
```

## 测试

```bash
cd tests && python3 -m unittest -v      # 55 个，约 45 秒；不需要 GPU 和 Slurm
```

覆盖：12 个进程并发抢 40 个任务时每个任务只跑一次；过期认领被抢回；挂起与多卡执行；失败计数、停放与重新放行；worker 在失败后继续跑、暂停和依赖缺失时占卡不领、SIGTERM 和抢占时释放认领并杀干净孙进程；停滞后重启再到记失败；保活的每道闸；并发 tick 只提交一次；按 GPU 计数的抢卡规划；本地后端的卡预留、双 fork 和退出回收；通过假的 sbatch/squeue/scancel 从命令行完整走一遍"注册 → 被杀 → 从检查点续上"；看门狗把排队超时的作业从（假）Slurm 站点迁到本地站点（输入不一致时拒绝）。

## legacy/

从 matdata 各会话中收集的原始实现，保留原样作为溯源参考。**里面有真实的主机名、用户名和路径，所以只放在本地（`.gitignore` 已排除），不在 GitHub 仓库里。**

| 目录 | 原始文件 | 对应的通用实现 |
|---|---|---|
| `farm/` | taskq.py、worker.py、claim_gpus.py、control.py、README.md | queue.py、worker.py、claim.py、control.py |
| `gz-keepalive/` | requeue_gz.sh（写死的表）、gz_keepalive.sh、gz_dedup.sh | jobs.py、daemon.py、`dedup` |
| `workstation/` | watch_gz.sh、migrate_to_huan.sh、dash.sh | watch.py、`status --html` |
| `hkust-ops/` | topup4.sh、claim_standby.sh、heal.sh、requeue.sh、orphans.sh、_kill_remote.sh、psurv2.sh、stall_lib.sh、gpuhealth.sh、ddp_task.sbatch、one_task.sbatch | claim.py、`requeue`、`orphans`、worker 的停滞检测、`gpu-health`、`task submit/exec` |
| `bare-box/` | huan_launch2.sh、ens_folds.sh、phon_ad.sh | backends/local.py + worker |
