"""在 Colab 笔记本中用 %run colab/run_queue.py 启动训练队列。"""

import json
import subprocess
import sys
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

SCRIPT_DIR = Path(__file__).resolve().parent
ASSIGNMENT = SCRIPT_DIR.parent / "assignment1-basics"


def cache_tokens(source: Path, directory: Path) -> Path:
    """按来源区分同名文件，复制完成后再原子替换缓存。"""
    source_id = sha256(str(source.resolve()).encode()).hexdigest()[:16]
    target = directory / source_id / source.name
    metadata = source.stat()
    if target.is_file():
        cached = target.stat()
        if (cached.st_size, cached.st_mtime_ns) == (metadata.st_size, metadata.st_mtime_ns):
            return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"复制 {source} 到 {target}", flush=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        temporary = Path(staging) / source.name
        copy2(source, temporary)
        temporary.replace(target)
    return target


def run_tasks(settings: dict) -> None:
    """为每个任务生成临时配置，让统一训练入口按顺序执行。"""
    sys.path.insert(0, str(ASSIGNMENT))
    try:
        from training_queue import load_queue
    finally:
        sys.path.pop(0)

    configs = ASSIGNMENT / "tests/configs"
    names = load_queue(ASSIGNMENT / settings["queue"])
    defaults = json.loads((configs / "tinystories.json").read_text())
    root = Path(settings["drive_root"])
    cache = Path(settings["token_cache_dir"])
    with TemporaryDirectory() as directory:
        paths = []
        for name in names:
            task = json.loads((configs / f"{name}.json").read_text())
            for key in ("train_data", "valid_data"):
                source = root / "tokens" / Path(task.get(key, defaults[key])).name
                task[key] = str(cache_tokens(source, cache))
            for key, folder, suffix in (("log_path", "logs", ".csv"), ("checkpoint_path", "checkpoints", ".pt")):
                task[key] = str(root / folder / Path(task.get(key, name + suffix)).name)
            if settings["auto_resume"] and Path(task["checkpoint_path"]).is_file():
                task.setdefault("resume_from", task["checkpoint_path"])
            path = Path(directory) / f"{name}.json"
            path.write_text(json.dumps(task), encoding="utf-8")
            paths.append(str(path))

        entry = "from pathlib import Path; import sys; from tests.train import main; main(*map(Path, sys.argv[1:]))"
        subprocess.run([sys.executable, "-u", "-c", entry, *paths], cwd=ASSIGNMENT, check=True)


def main() -> None:
    settings = json.loads((SCRIPT_DIR / "config.json").read_text())
    for key in ("auto_resume", "release_colab_on_finish"):
        if not isinstance(settings[key], bool):
            raise ValueError(f"{key} 必须是 true 或 false")
    drive = import_module("google.colab.drive")
    mount = Path(settings["mount_point"])
    if not (mount / "MyDrive").is_dir():
        drive.mount(str(mount))
    root = Path(settings["drive_root"])
    if not root.resolve().is_relative_to(mount.resolve()) or not (root / "tokens").is_dir():
        raise FileNotFoundError(f"请检查云盘路径 {root / 'tokens'}")
    run_tasks(settings)
    if settings["release_colab_on_finish"]:
        print("全部任务已完成，正在同步云盘并释放运行时", flush=True)
        drive.flush_and_unmount(timeout_ms=120_000)
        import_module("google.colab.runtime").unassign()


if __name__ == "__main__":
    main()
