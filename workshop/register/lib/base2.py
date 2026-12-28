"""Midpoint and boundary measurements share the same temporary controls."""
from common import *

STORE2 = CACHE / 'transition'


def combine(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def progress(*args):
    pass
