"""在 Colab 笔记本中准备云盘和数据缓存，供 tests/train.py 使用。"""

import json
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

SCRIPT_DIR = Path(__file__).resolve().parent
SETTINGS_PATH = SCRIPT_DIR / "config.json"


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


def prepare_runtime() -> None:
    settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    if not isinstance(settings["release_colab_on_finish"], bool):
        raise ValueError("release_colab_on_finish 必须是 true 或 false")
    if not isinstance(settings["cache_files"], list):
        raise ValueError("cache_files 必须是文件名列表")
    drive = import_module("google.colab.drive")
    mount = Path(settings["mount_point"])
    if not (mount / "MyDrive").is_dir():
        drive.mount(str(mount))
    root = Path(settings["drive_root"])
    if not root.resolve().is_relative_to(mount.resolve()) or not (root / "tokens").is_dir():
        raise FileNotFoundError(f"请检查云盘路径 {root / 'tokens'}")
    cache = Path(settings["token_cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    for source in (root / "tokens").iterdir():
        if not source.is_file():
            continue
        target = cache_tokens(source, cache) if source.name in settings["cache_files"] else source
        link = cache / source.name
        if link.is_symlink():
            link.unlink()
        link.symlink_to(target)
    print("训练环境已准备好")


def finish_runtime() -> None:
    """在训练命令成功退出后调用。"""
    settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    if settings["release_colab_on_finish"] is True:
        print("正在同步云盘并释放运行时", flush=True)
        import_module("google.colab.drive").flush_and_unmount(timeout_ms=120_000)
        import_module("google.colab.runtime").unassign()


if __name__ == "__main__":
    prepare_runtime()
