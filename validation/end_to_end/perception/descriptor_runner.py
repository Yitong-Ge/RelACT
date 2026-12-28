# 2026-11-10 18:47:00 创建只增加计时的描述器包装，数学定义保持原样。
"""描述器外部计时包装；不得在此复制或修改数学公式。"""
import time
from descriptor import deformation_descriptor


def timed_deformation_descriptor(*args, **kwargs):
    started = time.perf_counter()
    result = deformation_descriptor(*args, **kwargs)
    return result, time.perf_counter() - started
