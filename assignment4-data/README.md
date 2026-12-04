# CS336 2026 年春季作业 4 · 数据

完整作业要求见[中文版作业讲义](./cs336_assignment4_data.html)（[英文原版](./cs336_assignment4_data.pdf)）。

如发现讲义或代码中的问题，欢迎在 GitHub 提交议题，或发起拉取请求提供修正。

## 配置

[本地共享数据目录](./local-shared-data/)包含 Paloma 验证集和 Common Crawl 路径清单。

当前作业目录的结构如下。

- [`./cs336_basics`](./cs336_basics/)包含课程团队对作业 1 的语言模型实现。你将用这份训练代码在筛选后的数据上训练语言模型。排行榜提交必须原样使用训练逻辑。
- [`./cs336_data`](./cs336_data/)起初几乎是空的。你将在此模块实现数据筛选和处理代码。

目录结构大致如下。

``` sh
.
├── cs336_basics  # 名为 cs336_basics 的 Python 模块
│   └── ... 优化过的训练实现 ...
├── cs336_data  # TODO(you)：你将在作业 4 中编写的代码
│   ├── __init__.py
│   └── ... TODO(you)：作业 4 所需的其他文件或目录 ...
├── README.md
├── pyproject.toml
└── ... TODO(you)：作业 4 所需的其他文件或目录 ...
```

本次作业同样使用 `uv` 管理依赖。

## 下载数据

### 选课学生

数据位于 `/shared-data`。例如，可以运行 `uv run modal shell ./scripts/download_data.py::main --cmd "ls -l /shared-data"` 查看。

如只需下载离线运行所需的文件，请运行 `uv run scripts/download_data.py --offline-only`。下载给选课学生的全部数据请运行 `uv run modal run scripts/download_data.py`。

### 非选课读者

如只需下载离线运行所需的文件，请运行 `uv run scripts/download_data.py --offline-only`。

下载完整数据之前，先实现 [`./cs336_data/wet_files.py`](./cs336_data/wet_files.py) 中的 `is_english` 方法。

#### 使用 Modal

从 [`./cs336_data/modal_utils.py`](./cs336_data/modal_utils.py) 中的 `shared_data_volume` 移除 `environment_name`，然后运行以下命令。

```sh
uv run modal run scripts/download_data.py
```

#### 直接在本地运行

修改 [`./cs336_data/common.py`](./cs336_data/common.py) 中的路径，然后运行 `uv run scripts/download_data.py`。

如果想下载少于 2,500 个 WET 文件，可以修改 [`./cs336_data/wet_files.py`](./cs336_data/wet_files.py) 中 `EnglishWetFiles` 的 `n_files`。

## 在 Modal 上训练

[`./scripts/train.py`](./scripts/train.py) 中的 Modal 入口包含完整训练配置。通过 `--train-bin` 传入用 GPT-2 分词器处理过的训练数据路径。

最终训练使用 8 张 B200 GPU。

```sh
uv run modal run scripts/train.py --train-bin /root/data/your_data.bin
```

## 提交

运行 `./test_and_make_submission.sh`。脚本会安装代码依赖、运行测试，并将输出打成 ZIP 文件。课程团队应能解开你提交的压缩文件，再次运行 `./test_and_make_submission.sh` 来验证测试结果。
