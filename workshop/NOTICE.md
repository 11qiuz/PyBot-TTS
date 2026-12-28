# Distribution notes

PyBot code is distributed with the repository license. This edition uses the project's own Mandarin reader, a reduced set of shared pronunciation and acoustic tables, and two demonstration profiles built from the project's publicly released synthetic P8 voices. No user registrations, research speaker profiles or source recordings are included.

The portable distribution contains the CPython 3.13.9 embedded runtime and selected packages from the public P8 release. Python's license is in runtime/LICENSE.txt. Keep all licenses and notices in runtime/Lib/site-packages, including the notices for NumPy, SciPy, scikit-learn, OpenBLAS, SoundFile, libsndfile, CFFI, joblib, threadpoolctl, psutil and zstandard. The disjoint Python registration process uses Praat through Parselmouth for pitch analysis. The Parselmouth distribution includes its GPLv3 license. Matching upstream source is provided next to the Windows archive in the [release](https://github.com/11qiuz/PyBot-TTS/releases/tag/v2026.12.28).

- [Python](https://www.python.org/downloads/release/python-3139/)
- [zstandard](https://pypi.org/project/zstandard/0.24.0/)
- [Praat-Parselmouth](https://pypi.org/project/praat-parselmouth/0.4.7/)
- [DSP source](native/) and [build flags](compile_dsp.py)

The program requires no hosted speech service. The third-party components retain their respective licenses.
