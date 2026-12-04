# CS336 2025 年春季作业 1 · 基础

完整作业要求见[中文版作业讲义](./cs336_assignment1_basics.html)（[英文原版](./cs336_assignment1_basics.pdf)）。此处保留了上游 README 的学期标题。随本地资料分发的 PDF 标明为 2026 年春季版本。

如发现讲义或代码中的问题，欢迎在 GitHub 提交议题，或发起拉取请求提供修正。

## 配置

以下命令在当前作业目录中运行。

### 环境

我们用 `uv` 管理环境，方便复现、迁移和使用。建议参考[官方安装说明](https://github.com/astral-sh/uv#installation)，也可以运行 `pip install uv` 或 `brew install uv`。推荐阅读 `uv` 的[项目依赖管理指南](https://docs.astral.sh/uv/guides/projects/#managing-dependencies)。

现在可以使用下列命令运行仓库里的 Python 文件。必要时，`uv` 会自动解析依赖并激活环境。

```sh
uv run <python_file_path>
```

### 运行单元测试

```sh
uv run pytest
```

最初所有测试都会因为 `NotImplementedError` 而失败。请补全 [`./tests/adapters.py`](./tests/adapters.py) 中的函数，将自己的实现接入测试。

### 下载数据

下载 TinyStories 和 OpenWebText 的一个子集。本地目录已包含 [TinyStories 验证集](./data/TinyStoriesV2-GPT4-valid.txt)。

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```
