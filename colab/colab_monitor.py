"""在本地 WSL 运行，监控一个 Colab 会话中的一次训练队列。"""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

# 通过已有内核读取文件，避免与 VS Code 争用 SSH。局部变量不写入用户命名空间。
READ_STATUS = """
print('CS336_STATUS=' + (lambda p: p.read_text(encoding='utf-8') if p.is_file() else '{}')(
    __import__('pathlib').Path('/content/cs336-status/training_status.json')
))
"""


def cli(*args: str) -> str:
    result = subprocess.run(
        ["colab", *args], text=True, timeout=60,
        input=READ_STATUS if args[0] == "exec" else "", capture_output=True,
    )
    if result.returncode:
        detail = (result.stderr.strip() or result.stdout.strip())[-800:]
        raise OSError(f"colab {args[0]} 退出码 {result.returncode}，{detail}")
    return result.stdout


def sessions() -> list[tuple[str, str]]:
    output = cli("sessions")
    rows = re.findall(r"^\[([^\]]+)\] (\S+) \| Hardware:", output, re.M)
    if not rows and "No active sessions found on server." not in output:
        raise ValueError("无法识别 colab sessions 输出")
    return rows


def check_target(name: str, endpoint: str) -> bool:
    rows = sessions()
    if any(n == endpoint and e != endpoint for n, e in rows):
        raise SystemExit("Endpoint 与其他会话名冲突，停止监控。")
    if (name, endpoint) in rows:
        return True
    if any(e == endpoint or n == name for n, e in rows):
        raise SystemExit("会话映射已变化，未继续发送释放请求。")
    return False


def read_status(name: str) -> dict:
    output = cli("exec", "-s", name, "--timeout", "15")
    lines = [line for line in output.splitlines() if line.startswith("CS336_STATUS=")]
    if len(lines) != 1:
        raise ValueError("未收到唯一的队列状态")
    row = json.loads(lines[0].split("=", 1)[1])
    if not isinstance(row, dict) or (row and (
        not isinstance(row.get("run_id"), str) or not re.fullmatch("[0-9a-f]{32}", row["run_id"])
        or not isinstance(row.get("queue"), str) or not isinstance(row.get("status"), str)
    )):
        raise ValueError("队列状态格式无效")
    return row


def monitor(name: str, queue: str | None, interval: int, dry_run: bool) -> None:
    targets = [e for n, e in sessions() if n == name and n != "?"]
    if len(targets) != 1:
        raise SystemExit("没有唯一匹配的活动会话，请用 colab sessions 核对方括号内的名字。")
    endpoint = targets[0]
    first = read_status(name)
    ignored = first.get("run_id") if first.get("status") not in ("running", "syncing") else None
    print(f"监控已就绪 | {name} | {endpoint} | 可启动远端训练", flush=True)
    pinned = None
    if first and not ignored and (not queue or first["queue"] == queue):
        pinned = (first["run_id"], first["queue"])
    previous = None
    failures = 0
    submitted = False
    while True:
        try:
            if not check_target(name, endpoint):
                print("原实例已不在活动会话列表中。")
                return
            if submitted:
                time.sleep(interval)
                continue
            row = read_status(name)
            if failures:
                print(f"监控连接已恢复，当前状态 {row.get('status', '等待任务')}", flush=True)
                failures = 0
            key = (row.get("run_id"), row.get("queue"))
            if pinned and key != pinned:
                raise SystemExit("已跟踪的任务消失或变更，取消释放。")
            if row and key[0] != ignored and (not queue or key[1] == queue):
                pinned = key
                status = row["status"]
                if status != previous:
                    print(f"{key[1]} | {key[0]} | {status}", flush=True)
                    previous = status
                if row.get("release_requested") is not True:
                    print("该队列未启用自动释放。")
                    return
                if status == "native_requested":
                    submitted = True
                elif status == "completed" and row.get("drive_synced") is True:
                    if read_status(name) != row or not check_target(name, endpoint):
                        raise SystemExit("释放前复核未通过，取消释放。")
                    if dry_run:
                        print(f"模拟通过，未执行 colab stop -s {endpoint}")
                        return
                    submitted = True
                    cli("stop", "-s", endpoint)
                    print("已发送释放请求，正在确认。", flush=True)
                elif status not in ("running", "syncing"):
                    detail = row.get("error", "请查看远端训练终端的异常信息")
                    raise SystemExit(f"未释放实例。阶段 {row.get('phase', '未知')}，{detail}")
        except (subprocess.SubprocessError, ValueError, OSError) as exc:
            if submitted:
                raise SystemExit(f"无法确认释放结果，请用 colab sessions 核对。{exc}") from exc
            failures += 1
            if failures == 1 or failures % 5 == 0:
                detail = "读取超时" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
                print(f"连续 {failures} 次无法核实状态，保留实例并重试。{detail}", flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="colab sessions 方括号中的会话名")
    parser.add_argument("--queue", type=Path, help="只监控指定的队列文件名")
    parser.add_argument("--interval", type=int, default=30, help="轮询间隔（秒）")
    parser.add_argument("--dry-run", action="store_true", help="仅禁止本监控器发送释放请求")
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval 必须为正整数")
    try:
        monitor(args.session, args.queue.name if args.queue else None, args.interval, args.dry_run)
    except (subprocess.SubprocessError, ValueError, OSError) as exc:
        raise SystemExit(f"监控启动失败，请检查 colab sessions 和 Colab 内核连接。{exc}") from exc
