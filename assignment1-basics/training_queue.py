"""训练任务列表。"""

import json
from pathlib import Path


def load_queue(path: Path) -> tuple[list[str], bool]:
    """按顺序读取配置名，并返回自动续训开关。"""
    queue = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(queue, dict) or queue.keys() - {"tasks", "auto_resume"}:
        raise ValueError(f"{path} 只接受 tasks 和 auto_resume 字段")
    tasks = queue.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{path} 的 tasks 必须是非空数组")
    names = []
    for task in tasks:
        if not isinstance(task, str) or not task.strip() or Path(task).name != task:
            raise ValueError(f"{path} 中的任务名无效 {task!r}")
        name = task.removesuffix(".json")
        if not name or name in names:
            raise ValueError(f"{path} 中的任务名为空或重复 {task!r}")
        names.append(name)
    auto_resume = queue.get("auto_resume", False)
    if not isinstance(auto_resume, bool):
        raise ValueError(f"{path} 中的 auto_resume 必须为 true 或 false")
    return names, auto_resume
