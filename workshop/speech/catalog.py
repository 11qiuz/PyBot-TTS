"""Only local, explicitly registered profiles. Never store a source path in a public preset."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

D = Path(__file__).resolve().parent
LIB = D
ROOT = D.parent
PROFILES = ROOT / 'profiles'
PRESETS = ROOT / 'presets'
KEY = re.compile(r'v[0-9a-f]{24}')


def digest(path):
    with path.open('rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def checked(path, value):
    if path.resolve() != path or digest(path) != value:
        raise ValueError('本地档案已变动，请重新登记或解压。')
    return path


def profile_meta(folder):
    file = folder / 'voice.json'
    if file.resolve() != file or file.stat().st_size > 65536:
        raise ValueError('请检查声线目录。')
    obj = json.loads(file.read_bytes())
    if obj.get('edition') != 1 or obj.get('key') != folder.name or obj.get('method') != 'A+vlx':
        raise ValueError('不支持这份声线档案。')
    fields = obj['offsets']
    if not (len(fields) == 6 and fields[0] == 0 and all(type(x) is int for x in fields)
            and all(a + 4320 < b <= 24000 * 180 for a, b in zip(fields, fields[1:]))):
        raise ValueError('声线时标不完整。')
    name = obj['label']
    if not isinstance(name, str) or not 0 < len(name.strip()) <= 40 or not name.isprintable():
        raise ValueError('声线名称无效。')
    result = dict(label=name, offsets=fields)
    for part in ('a', 'b'):
        p = folder / (part + '.voice')
        sha = obj[part + '_sha']
        if (p.resolve() != p or not p.is_file() or not 0 < p.stat().st_size == obj['bytes'][part] <= 256 << 20
                or not re.fullmatch('[0-9a-f]{64}', sha)):
            raise ValueError('声线档案缺失或损坏。')
        result[part] = p
        result[part + '_sha'] = sha
    return result


def roster():
    items = {k: profile_meta(PRESETS / k) for k in ('alto', 'tenor')}
    if PROFILES.is_dir() and PROFILES.resolve() == PROFILES:
        for p in sorted(PROFILES.iterdir()):
            if KEY.fullmatch(p.name) and p.is_dir():
                try:
                    entry = profile_meta(p)
                except (OSError, ValueError, TypeError, KeyError):
                    continue
                entry['label'] = '我的 · ' + entry['label'] + ' · ' + p.name[1:5]
                items[p.name] = entry
    return items


def voices():
    return {name: value['label'] for name, value in roster().items()}


def check_engine():
    if not all((ROOT / f).is_file() for f in ('library/bands.zst', 'library/index.npz',
                                              'assets/dictionary.bin', 'assets/fields.npz')):
        raise FileNotFoundError('找不到发音表，请完整解压整个压缩包。')
