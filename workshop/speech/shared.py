"""The planning and rendering workers run in separate Python interpreters."""
import os
import sys
from pathlib import Path

from catalog import D, ROOT as L, PROFILES, PRESETS, checked

roster = {}


def configure(db):
    roster.clear()
    roster.update(db)


def profile(key, side):
    row = roster[key]
    path = row[side]
    if path.parent.parent not in (PROFILES, PRESETS) or path.parent.name != key:
        raise ValueError('只读本地已登记的声线。')
    return checked(path, row[side + '_sha'])


def setup(side):
    if not __debug__ or 'frontdata' in sys.modules:
        raise RuntimeError('请在单独的解释器中运行。')
    kit = L / {'a': 'phrase', 'b': 'acoustics'}[side]
    sys.path.insert(0, str(kit / 'lib'))
    return kit


def guard(side):
    allowed = {m[side] for m in roster.values()}
    seen = set()

    def gate(event, args):
        if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto', 'subprocess.Popen'):
            raise PermissionError('合成器只在本机工作。')
        if event != 'open' or not isinstance(args[0], (bytes, str)):
            return
        path = Path(os.fsdecode(args[0])).absolute()
        if path.suffix.lower() in ('.wav', '.mp3', '.flac', '.ogg', '.pt', '.onnx', '.pth', '.ckpt'):
            raise PermissionError('读字不需要音频或外部模型。')
        if path.suffix.lower() == '.voice' and path not in allowed:
            raise PermissionError('声线未登记。')
        if path.is_relative_to(L):
            if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_TRUNC | os.O_CREAT):
                raise PermissionError('发声进程只读。')
            seen.add(path.relative_to(L).as_posix())

    sys.addaudithook(gate)
    return seen
