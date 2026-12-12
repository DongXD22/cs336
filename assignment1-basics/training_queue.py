"""训练任务列表。"""

import json
from pathlib import Path


def load_queue(path: Path) -> list[str]:
    """按顺序读取配置名。"""
    queue = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(queue, dict) or queue.keys() - {"tasks"}:
        raise ValueError(f"{path} 只接受 tasks 字段")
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
    return names
