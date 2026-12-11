import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fabrica.data import list_samples, make_split, save_split, DEFAULT_SPLIT

samples = make_split(list_samples(), test_frac=0.5, seed=42)
save_split(samples)
c = collections.Counter((s.fabric, "defect" if s.is_defect else "normal", s.split) for s in samples)
for k in sorted(c):
    print(*k, c[k])
print("written", DEFAULT_SPLIT)
