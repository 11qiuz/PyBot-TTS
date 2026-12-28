"""Five-clip registration. Response."""

from __future__ import annotations


from lab import *

from pressure_map import reader

from pressure_map import getprofile

from pressure_map import home

class ResponseBody:

    def __init__(self, a):
        self.k = getprofile(a.sp, a.mode)
        self.map, self.fitted = reader(a)
        self.a = a
        self.quality = read(home(a.mode) / (a.sp + '.json'))['validation']
