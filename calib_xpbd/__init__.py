"""Budget-aware XPBD compliance calibration study (R1: same-physics CPU baseline).

The frozen `src` package is imported read-only. Bytecode and numba caches are
redirected into this folder so importing never writes next to signed files.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
PROJECT_ROOT = CODE_ROOT.parent
DATA_ROOT = PROJECT_ROOT / '01_원본데이터'
RESULT_ROOT = PROJECT_ROOT / '03_분석결과' / '12_calib_xpbd'

sys.dont_write_bytecode = True
os.environ.setdefault('NUMBA_CACHE_DIR', str(HERE / '.numba_cache'))
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
