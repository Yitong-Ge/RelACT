# 2026-11-13 15:45:48 写入XPBD最终悬臂标定柔度0.0275（10cm伸出仿真69.681mm/实测70mm）；此前于15:33:25确定50次迭代与0.95压缩下限。
"""端到端仿真配置；长度单位为米，角度接口默认为弧度。"""
from dataclasses import dataclass, asdict
import numpy as np

IMG_W, IMG_H = 640, 480
FX = FY = 605.0
CX, CY = 320.0, 240.0
CAM_POS = np.array([0.0, 0.0, 1.45], dtype=np.float64)
LOOK_AT = np.array([0.45, 0.0, 0.92], dtype=np.float64)


def _camera_rotation():
    """返回世界到OpenCV相机的旋转，三列分别为右、下、前。"""
    z = LOOK_AT - CAM_POS
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(x, z)
    return np.stack([x, y, z], axis=1)


R_WC = _camera_rotation()


def world_to_camera(points):
    return (np.asarray(points) - CAM_POS) @ R_WC


def camera_to_world(points):
    return np.asarray(points) @ R_WC.T + CAM_POS


def project(points):
    """世界点投影到OpenCV像素坐标，返回px、py和米制深度。"""
    pc = world_to_camera(points)
    z = pc[..., 2]
    return np.stack([FX * pc[..., 0] / z + CX,
                     FY * pc[..., 1] / z + CY, z], axis=-1)


def lift(pixels, depth):
    """按论文步骤，以米制深度将像素抬升到机器人基坐标系。"""
    pixels = np.asarray(pixels)
    depth = np.asarray(depth)
    pc = np.stack([(pixels[..., 0] - CX) / FX * depth,
                   (pixels[..., 1] - CY) / FY * depth,
                   depth], axis=-1)
    return camera_to_world(pc)


@dataclass
class EpisodeConfig:
    object_type: str = "cloth"       # cloth 或 tray
    failure: str = "normal"         # normal/distance/lateral/jitter
    level: float = 0.0               # 0/1/2/3 对应无/小/中/大
    texture: str = "rich"           # rich/medium/weak
    occlusion: str = "medium"       # none/medium/severe
    lighting: str = "uniform"       # uniform/side（侧光为可选扩展）
    n_points: int = 150
    seed: int = 0
    duration: float = 6.0
    fps: int = 30
    control_hz: int = 50
    physics_hz: int = 1200
    nx: int = 41
    ny: int = 31
    length: float = 0.25
    width: float = 0.13
    grasp_spacing: float = 0.19       # 搬运阶段两手中心间距
    bending_stiffness: float = 0.0377       # 第一轮质点-弹簧诊断参数，XPBD不使用
    strain_limit: float = 0.005
    bending_min: float = 0.90               # 第一轮弦约束诊断参数，XPBD不使用
    bending_compliance: float = 0.0275      # XPBD二面角柔度；10cm悬臂标定值
    compression_min: float = 0.95           # 材料边弦长下限；屈曲通过离面位移释放
    xpbd_iterations: int = 50
    xpbd_damping: float = 1.0
    air_damping: float = 0.02
    grasp_length: float = 0.03        # 每手沿25cm方向的抓取片目标长度
    grasp_width: float = 0.06         # 每手沿13cm方向的抓取片目标宽度
    thickness: float = 0.02           # 中面物理；渲染/深度采用上表面
    cloth_mass: float = 0.0425
    ssaa: int = 3
    blur_sigma: float = 0.65
    sensor_noise: float = 0.8         # 8-bit RGB灰度标准差
    hand_radius: float = 0.05
    dropout: float = 0.05
    depth_sigma: float = 0.002
    edge_dropout: bool = True
    mask_erode: int = 5
    depth_consistency: bool = True
    irls: bool = True
    temporal_consistency: bool = True
    temporal_speed_threshold: float = 3.0  # 中位速度之外至少允许3 px/帧，避免惩罚正常搬运
    smoothing_window: int = 5              # 居中滑动平均；1表示关闭
    keep_frames: bool = False

    @property
    def grasp_grid_intervals_u(self):
        return int(round(self.grasp_length / (self.length / (self.nx - 1))))

    @property
    def grasp_grid_intervals_v(self):
        return int(round(self.grasp_width / (self.width / (self.ny - 1))))

    @property
    def initial_grasp_spacing(self):
        """抓起前两手中心与两个离散抓取片中心对齐。"""
        patch_length = self.grasp_grid_intervals_u * self.length / (self.nx - 1)
        return self.length - patch_length

    @property
    def midplane_height(self):
        """桌面z=0.90m，另留1mm数值接触间隙。"""
        return 0.90 + self.thickness / 2 + 0.001

    @property
    def n_frames(self):
        return int(round(self.duration * self.fps)) + 1

    @property
    def tau0_frame(self):
        return int(round(0.6 * self.fps))

    @property
    def amplitude(self):
        """档位映射：距离m、横向m、抖动m；横向另映射为0–15度。"""
        scales = {"distance": 0.01, "lateral": 0.01, "jitter": 0.005 / 3.0}
        return self.level * scales.get(self.failure, 0.0)

    @property
    def roll(self):
        return np.deg2rad(5.0 * self.level) if self.failure == "lateral" else 0.0

    def to_dict(self):
        return asdict(self)


LEVEL_NAMES = {0.0: "zero", 1.0: "small", 2.0: "medium", 3.0: "large"}
