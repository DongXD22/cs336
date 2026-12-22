# CS336 作业 2 · Colab Benchmark 与 Nsight Systems

在 VS Code 的 Colab 远程终端或 Remote SSH 终端操作。复用 Colab 自带的 CUDA 版 PyTorch。

## 首次拉取

~~~console
cd /content
git clone --branch colab --single-branch https://github.com/DongXD22/cs336.git
~~~

已经克隆 colab 分支时，在仓库中执行 git pull --ff-only 即可。

## 准备环境

~~~console
cd /content/cs336/assignment2-systems
nvidia-smi
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/cs336-basics:$PYTHONPATH"
mkdir -p profiles results
~~~

每次新开终端都要重新设置 PYTHONPATH，优先使用本目录的课程模型，避免误用作业 1 的同名包。

## 单次运行和队列

~~~console
python cs336_systems/benchmark.py -m cs336_systems/small.json -b cs336_systems/forward.json --show-steps
python cs336_systems/benchmark.py -q cs336_systems/queue.json --csv results/small.csv
~~~

默认队列依次运行 Small 的前向、前向加反向、完整训练步。每个任务在独立进程中运行，失败会停止队列。CSV 按次追加。experiments/ 下的配置用于端到端测试，默认上下文长度为 512。l4.json 包含显存边界测试，部分 Large 和 XL 组合可能超出 L4 容量。先验证单项，再运行长队列。

## FP32 和 BF16 混合精度对比

上面的默认队列只有完整训练步启用 BF16。做配对实验时，先按「准备环境」设置 PYTHONPATH，再选择以下一条命令。新版 CSV 新增精度和逐步耗时字段，请使用新文件。

~~~console
python cs336_systems/benchmark.py -q cs336_systems/experiments/mixed_precision_small.json --csv results/mixed_precision_small.csv
python cs336_systems/benchmark.py -q cs336_systems/experiments/mixed_precision.json --csv results/mixed_precision.csv
python cs336_systems/benchmark.py -q cs336_systems/experiments/mixed_precision_10b.json --csv results/mixed_precision_10b.csv
~~~

三条命令依次对应 Small 验证、全部五种规模和单独重跑 10B。完整队列共 20 项，按 FP32 和 BF16 配对，分别测前向、前向加反向，均关闭优化器更新。每项预热 5 步、计时 10 步，批大小为 4，序列长度为 512。10B 在队尾，显存不足会中断队列，已完成的记录保留在 CSV 中。

用 autocast 和 logits_dtype 核对精度。step_times_s 保存每步秒数，mean_ms 是单步平均毫秒数。

## XL 显存分析

完成环境准备后，在 assignment2-systems 目录运行。每次实验用独立目录存放 CSV，避免把新旧 CSV 表头或重复运行的结果混在一起。

~~~console
run_dir="results/memory_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir"
python cs336_systems/benchmark.py -q cs336_systems/experiments/memory.json --csv "$run_dir/summary.csv"
~~~

队列包含长度 128 和 2048，各测 FP32 与 BF16 的推理及 AdamW 完整训练步。每项预热 2 步后测 2 步。当前仅前向模式使用 no_grad，旧版保留计算图的前向结果应单独分析。

每个成功任务写入一行，peak_allocated_mib 和 peak_reserved_mib 的单位为 MiB。快照默认写入 results/memory/，通过 snapshot_path 对应到每一行。用 [PyTorch Memory Visualizer](https://pytorch.org/memory_viz) 打开自己的快照。释放实例前保存 CSV 和对应的 .pickle 文件。队列遇错会停止，之前的记录仍在。显存追踪会影响用时，常规计时请关闭 record_mem。

## Nsight Systems

先检查 nsys --version。如未安装，可从 [NVIDIA 官方下载页](https://developer.nvidia.com/nsight-systems/get-started)选择 Linux x86_64 CLI Only。以下为 2026.6.1 版本，适用于有安装权限的 Colab 终端。

~~~console
wget -O /content/nsys-2026.6.1.deb https://developer.nvidia.com/downloads/assets/tools/secure/nsight-systems/2026_6/nsightsystems-linux-cli-public-2026.6.1.251-39333969.deb
apt-get install -y /content/nsys-2026.6.1.deb
nsys --version
~~~

先采集单次运行，避免把多个子进程混在一份报告中。

~~~console
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx,cublas --pytorch=functions-trace,autograd-shapes-nvtx -o profiles/small_forward python cs336_systems/benchmark.py -m cs336_systems/small.json -b cs336_systems/forward.json
nsys stats --report cuda_gpu_kern_sum,nvtx_sum profiles/small_forward.nsys-rep
~~~

如报告缺少 CUDA Kernel 数据，请检查运行时的跟踪权限。重复采集请更换输出名。报告覆盖整个脚本，包含初始化和预热。关闭实例前下载 profiles 中的 .nsys-rep 和 results 中的 CSV。Colab 的 /content 是临时存储。

## 串行采集

在 assignment2-systems 目录中运行。请先用 --dry-run 检查任务数量。

~~~console
python cs336_systems/run_nsys.py --dry-run
python cs336_systems/run_nsys.py -o profiles/l4
~~~

默认按 cs336_systems/nsys/queue.json 顺序采集 18 项，覆盖 Small 和 Medium 的 256、512、1024 三种长度及三种模式。--all-lengths 增加 2048 和 4096，共 30 项，可能超出显存。单独采集某一组可指定 -q cs336_systems/nsys/small_512.json。最终选择的最大上下文长度须根据实测确认。

每项启动一个独立进程。history.csv 记录尝试状态及报告路径，elapsed_s 含启动和导出时间。每次尝试独立保存 .nsys-rep、profile.log 和成功运行时的 timing.csv。报告覆盖初始化和预热，分析时区分测量区间。采集期间的计时含跟踪开销。

脚本会临时导出 SQLite 核验 CUDA 内核和 NVTX 事件，确保有足够的临时磁盘空间。失败后默认继续，最终退出码非零。--fail-fast 在第一次失败时停止。重复运行会根据成功标记、配置、采集参数、工具版本和报告大小跳过已完成项。更换 GPU、运行环境或源码后请另选输出目录或使用 --rerun。下载整个输出目录后再释放 Colab 运行时。
