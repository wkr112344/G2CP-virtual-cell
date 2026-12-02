
# --- path resolution --------------------------------------------------------
# Everything below is resolved from this file's location or from environment
# variables, so the scripts do not depend on one machine's directory layout.
import os as _os
import pathlib as _pl


def _repo_root(_p=None):
    _p = _pl.Path(__file__).resolve() if _p is None else _p
    for _ in range(8):
        if (_p / "zenodo").is_dir() and (_p / "github").is_dir():
            return _p
        _p = _p.parent
    return _pl.Path(__file__).resolve().parents[2]


def _ext(var, hint):
    v = _os.environ.get(var)
    if not v:
        raise SystemExit(var + " is not set; point it at " + hint + " before running this script")
    return v


_REPO = str(_repo_root())
# ---------------------------------------------------------------------------
import time, sys
sys.path.insert(0, '.')
from unipret.data_bridge import PerturbationReader, select_hvg, build_samples, load_local_dataset

SCIPLEX3 = _os.path.join(_ext("DESKTOP_ROOT", "the desktop"), "virtual_cell_real_data/sciPlex3/SrivatsanTrapnell2020_sciplex3.h5ad")
LOCAL = 'dataset.json'

r = PerturbationReader(SCIPLEX3, backed=True)
r.load_full_sparse()   # 模拟阶段 B：整块加载（sciPlex3 实际约 7.7GB，修正估算后可通过）
local = load_local_dataset(LOCAL)

t0 = time.time()
hvg = select_hvg(r, n=2000)
print('select_hvg 用时 %.1fs  hvg维=%d' % (time.time() - t0, len(hvg)), flush=True)

t0 = time.time()
samples = build_samples(r, local, kind='compound', hvg=hvg)
print('build_samples 用时 %.1fs  化合物样本=%d' % (time.time() - t0, len(samples)), flush=True)
if samples:
    print('示例:', samples[0]['name'], 'delta维度', samples[0]['expr_delta'].shape, flush=True)
r.close()
print('SMOKE OK', flush=True)
