"""Five-clip registration. Lexical path."""

from __future__ import annotations


from lab import *

from phone_reader import load_readers

from response import ResponseBody

import phonetics as P

class Protected(ResponseBody):

    def __init__(self, a):
        super().__init__(a)
        self.readers = load_readers(a)
        self.falls = np.array([max(0.0, 1.0 - r.accuracy / max(0.01, s.accuracy)) for r, s in self.readers])
