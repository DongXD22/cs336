# CS336 2026 年春季作业 2 · 系统

完整作业要求见[中文版作业讲义](./cs336_assignment2_systems.html)（[英文原版](./cs336_assignment2_systems.pdf)）。

如发现讲义或代码中的问题，欢迎在 GitHub 提交议题，或发起拉取请求提供修正。

## 配置

当前作业目录的结构如下。

- [`./cs336-basics`](./cs336-basics/)包含 `cs336_basics` 模块及对应的 `pyproject.toml`。该模块包含课程团队对作业 1 的语言模型实现。你也可以用自己的实现替换这个目录。
- [`./cs336_systems`](./cs336_systems/)起初几乎是空的。你将在这里实现优化后的 Transformer 语言模型。可以把作业 1 中需要的代码从 `cs336-basics` 复制过来作为起点。你还将在这个模块中实现分布式训练和优化。

目录结构大致如下。

``` sh
.
├── cs336_basics  # 名为 cs336_basics 的 Python 模块
│   ├── __init__.py
│   └── ... 从作业 1 沿用的 cs336_basics 模块中的其他文件 ...
├── cs336_systems  # TODO(you)：你将在作业 2 中编写的代码
│   ├── __init__.py
│   └── ... TODO(you)：作业 2 所需的其他文件或目录 ...
├── README.md
├── pyproject.toml
└── ... TODO(you)：作业 2 所需的其他文件或目录 ...
```

如果要用自己在作业 1 中实现的代码，可以替换 `cs336-basics` 目录，或修改外层的 `pyproject.toml`，使其指向你的实现。

我们使用 `uv` 管理依赖。可以运行以下命令确认 `cs336-basics` 包可以导入。

```sh
$ uv run python
Using CPython 3.13.13
Creating virtual environment at: /path/to/uv/env/dir
      Built cs336-systems @ file:///path/to/systems/dir
      Built cs336-basics @ file:///path/to/basics/dir
Installed 78 packages in 168ms
Python 3.13.13 (main, Apr  7 2026, 20:49:46) [Clang 22.1.1 ] on linux
Type "help", "copyright", "credits" or "license" for more information.
>>> import cs336_basics
...
```

`uv run` 会按 `pyproject.toml` 中的定义自动安装依赖。

## 提交

运行 `./test_and_make_submission.sh`。脚本会安装代码依赖、运行测试，并将输出打包为 gzip 压缩的 tar 文件。课程团队应能解开你提交的文件，再次运行 `./test_and_make_submission.sh` 来验证测试结果。
