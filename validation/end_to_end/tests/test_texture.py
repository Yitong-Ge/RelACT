# 2026-11-10 18:48:00 创建固定随机种子与纹理档位的回归测试。
import numpy as np
from sim.texture import make_texture


def test_texture_seeded_and_strength_ordered():
    rich = make_texture("rich", size=128, seed=7)
    medium = make_texture("medium", size=128, seed=7)
    weak = make_texture("weak", size=128, seed=7)
    np.testing.assert_array_equal(rich, make_texture("rich", size=128, seed=7))
    assert rich.std() > medium.std() > weak.std()
