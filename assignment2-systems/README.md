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
