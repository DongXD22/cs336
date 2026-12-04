from __future__ import annotations

import pathlib
from functools import lru_cache

FIXTURES_PATH = (pathlib.Path(__file__).resolve().parent) / "fixtures"


@lru_cache
def gpt2_bytes_to_unicode() -> dict[int, str]:
    """
    将每个可能的字节值（0 到 255 的整数）映射为一个可打印的 Unicode 字符。
    此函数来自 GPT-2 的代码。

    例如，`chr(0)` 是不可打印字符 U+0000。

    >>> chr(0)
    '\x00'
    >>> print(chr(0))

    因此，函数返回一个字典 `d`，其中 `d[0]` 为 `Ā`。
    可打印的字节保留原来的字符表示 [1]。例如，`chr(33)` 为 `!`，所以 `d[33]` 也为 `!`。
    空格 `chr(32)` 对应的 `d[32]` 为 'Ġ'。

    对于不可打印字符，函数用 Python 的 `ord` 取得其 Unicode 码位，再加 256。
    例如，`ord(" ")` 为 `32`，空格 ' ' 的码位变为 `256 + 32`。
    由于 `chr(256 + 32)` 为 `Ġ`，用它表示空格。

    这个映射可以简化 BPE 实现，也便于在合并规则序列化到文件后手动查看它们。
    """
    # 这 188 个整数可直接使用，因为它们对应的字符不是空白字符或控制字符。
    # 参见 https://www.ssec.wisc.edu/~tomw/java/unicode.html。
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    # 为其余需要偏移的 68 个整数生成字符表示
    # 将它们分别映射为 chr(256 + n)，循环中的 n 从 0 到 67。
    # 为其余 68 个整数生成可打印的字符表示。
    n = 0
    for b in range(2**8):
        if b not in bs:
            # 若该整数不在可直接表示的列表中，
            # 就把它映射到下一个可用字符（偏移量为 256）。
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    characters = [chr(n) for n in cs]
    d = dict(zip(bs, characters))
    return d
