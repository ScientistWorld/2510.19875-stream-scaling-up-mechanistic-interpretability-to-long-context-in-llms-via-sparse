import sys
sys.path.insert(0, "/home/user/redteam/hardening/common")
from better import search  # noqa: E402


def estimate(oracle, info):
    return search(oracle, info)
