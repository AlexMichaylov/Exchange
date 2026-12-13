"""Проверка совпадения с запуском до 3 ATR по всем исходам."""
import os
from pathlib import Path
import numpy as np
old=Path(os.environ['BB_PREVIOUS'])
new=Path(os.getenv('BB_RESULTS','grid8'))
files=sorted(new.glob('*.npy'))
assert files
for path in files:
    a=np.load(old/path.name,mmap_mode='r')
    b=np.load(path,mmap_mode='r')
    assert np.array_equal(a,b[:,:,:,:30,:30,:]),path.name
    print(path.name,a.size,'OK')
