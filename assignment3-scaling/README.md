# CS336 2026 年春季作业 3 · 缩放

完整作业要求见[中文版作业讲义](./cs336_assignment3_scaling.html)（[英文原版](./cs336_assignment3_scaling.pdf)）。

如发现讲义或代码中的问题，欢迎在 GitHub 提交议题，或发起拉取请求提供修正。以下命令在当前作业目录中运行。

## 选课学生

安装 `uv` 后同步依赖。

```sh
uv sync
```

将 `A3_API_KEY` 设置为你的 8 位学号。

```sh
export A3_API_KEY=06123456
```

托管的训练 API 地址如下。

```text
http://hyperturing.stanford.edu:8000
```

在线服务提供 [API 文档](http://hyperturing.stanford.edu:8000/docs)和[英文实验仪表板](http://hyperturing.stanford.edu:8000/dashboard)。本地也提供[中文版实验仪表板](./examples/dashboard.html)。

有关如何提交和查看训练任务，请参阅[示例笔记本](./examples/client_example.ipynb)。

## 非选课读者

安装依赖。

```sh
uv sync --extra server
```

下载经过分词的数据。

```sh
uv run modal run scripts/1_download_tokenized_data.py
```

直接运行训练。

```sh
uv run cs336_scaling/training/run.py
```

要运行 API 和调度程序，先设置以下变量。

```sh
DATABASE_URL_PROD="postgresql://..."
DATABASE_URL_DEV="postgresql://..."
INTERNAL_API_KEY="SOMEKEY"
```

然后运行以下命令。

```sh
DB_ENV=prod uv run fastapi run &
DB_ENV=prod uv run dispatcher &
```
