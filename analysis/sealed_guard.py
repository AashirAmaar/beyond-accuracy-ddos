"""Guard for the sealed test set (METHOD_PLAN D3): no analysis code may read NSB-2P-sealed before the final run.

Every loader that opens simulation outputs calls check(path). A path that names the sealed split ("nsb2p_sealed" or a
folder "sealed") raises unless the environment variable NSB_FINAL_RUN equals the sha256 of the frozen criteria file
experiments/nsb2p/CRITERIA.md (written and committed before the final run). Generation (v2p_generate.py) writes the
sealed files but never reads their contents; it only hashes them.
"""
import hashlib, os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRITERIA = os.path.join(REPO, "experiments/nsb2p/CRITERIA.md")


class SealedError(RuntimeError):
    pass


def _criteria_hash():
    if not os.path.exists(CRITERIA):
        return None
    return hashlib.sha256(open(CRITERIA, "rb").read()).hexdigest()


def check(path):
    p = str(path).replace("\\", "/")
    if "nsb2p_sealed" in p or "/sealed/" in p or p.endswith("/sealed"):
        key, h = os.environ.get("NSB_FINAL_RUN"), _criteria_hash()
        if h is None or key != h:
            raise SealedError(f"sealed test data requested before the final run: {path}")
    return path
