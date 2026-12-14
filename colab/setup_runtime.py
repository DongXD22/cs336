"""在 Colab 笔记本中准备云盘和数据缓存，供 tests/train.py 使用。"""

import json
from hashlib import sha256
from importlib import import_module
from os import environ
from pathlib import Path
from shutil import copy2
from tempfile import NamedTemporaryFile, TemporaryDirectory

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


def prepare_runtime_address() -> None:
    """把当前 Notebook 的管理地址传给同一台临时虚拟机里的终端。"""
    path = Path("/content/.cs336-runtime-addr")
    address = environ.get("TBE_RUNTIME_ADDR", "").strip()
    if not address:
        print("未取得运行时管理地址。请在 Colab Notebook 单元格中用 %run 执行本脚本。")
        return
    # 仅写入虚拟机本地，不写入 Git 目录或 Google Drive。
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        file.write(address)
    Path(file.name).replace(path)
    print("已为当前虚拟机的训练进程准备运行时管理地址")


def prepare_runtime() -> None:
    prepare_runtime_address()
    settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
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


if __name__ == "__main__":
    prepare_runtime()
