"""Kuavo 4Pro ROS I/O and action limits for RelAct deployment.

ROS and Kuavo message packages are imported lazily so that offline metric tests
and checkpoint loading do not require a ROS installation. The topic names, IK
request fields, and command limits match the original script.
"""
import numpy as np
import torch

EE_POS_LIMIT_LOW = np.array([-2.0, -2.0, -0.5])
EE_POS_LIMIT_HIGH = np.array([2.0, 2.0, 2.0])
HAND_CMD_LIMIT_LOW = 0.0
HAND_CMD_LIMIT_HIGH = 100.0


def clip_action(action_pred):
    """Clip one absolute 26-D action without modifying the caller's array."""
    if isinstance(action_pred, torch.Tensor):
        action_pred = action_pred.cpu().numpy()
    action_pred = action_pred.copy()
    action_pred[0:3] = np.clip(action_pred[0:3], EE_POS_LIMIT_LOW, EE_POS_LIMIT_HIGH)
    action_pred[7:10] = np.clip(action_pred[7:10], EE_POS_LIMIT_LOW, EE_POS_LIMIT_HIGH)
    action_pred[14:26] = np.clip(action_pred[14:26], HAND_CMD_LIMIT_LOW, HAND_CMD_LIMIT_HIGH)
    return action_pred


class KuavoROSInterface:
    """Subscribe to observations and publish arm/hand commands through ROS."""

    def __init__(self):
        import rospy
        from kuavo_msgs.msg import endEffectorData, armTargetPoses, robotHandPosition
        from sensor_msgs.msg import Image
        from kuavo_msgs.srv import changeArmCtrlMode, changeArmCtrlModeRequest
        from kuavo_msgs.srv import twoArmHandPoseCmdSrv, twoArmHandPoseCmdSrvRequest
        from kuavo_msgs.msg import twoArmHandPoseCmd, twoArmHandPose, armHandPose

        rospy.init_node("act_deploy", anonymous=True)
        self.qpos_sub = rospy.Subscriber(
            "/humanoid_ee_State", endEffectorData, self.qpos_cb
        )
        self.img_sub = rospy.Subscriber(
            "/camera/color/image_raw", Image, self.img_cb
        )
        self.arm_pub = rospy.Publisher(
            "/kuavo_arm_target_poses", armTargetPoses, queue_size=10
        )
        self.hand_pub = rospy.Publisher(
            "/control_robot_hand_position", robotHandPosition, queue_size=10
        )

        rospy.wait_for_service("/twoArmHandPoseCmdSrv")
        self.ik_client = rospy.ServiceProxy("/twoArmHandPoseCmdSrv", twoArmHandPoseCmdSrv)
        rospy.wait_for_service("/arm_traj_change_mode")
        change_mode = rospy.ServiceProxy("/arm_traj_change_mode", changeArmCtrlMode)
        req = changeArmCtrlModeRequest()
        req.control_mode = 2
        try:
            res = change_mode(req)
            rospy.loginfo(f"Arm mode switched: {res.result}, msg={res.message}")
        except Exception as e:
            rospy.logerr(f"Failed to switch arm mode: {e}")

        self.latest_qpos = None
        self.latest_image = None
        self.latest_q_arm = None

        try:
            from cv_bridge import CvBridge
            self.bridge = CvBridge()
        except ImportError:
            self.bridge = None
            rospy.logwarn("cv_bridge not found, fallback to manual decode")

        self._ArmHandPose = armHandPose
        self._TwoArmHandPose = twoArmHandPose
        self._TwoArmHandPoseCmd = twoArmHandPoseCmd
        self._ArmTargetPoses = armTargetPoses
        self._RobotHandPosition = robotHandPosition
        self._TwoArmHandPoseCmdSrvRequest = twoArmHandPoseCmdSrvRequest

    def qpos_cb(self, msg):
        """Read the 14-D xyzw end-effector state."""
        self.latest_qpos = np.array(msg.position, dtype=np.float64)

    def img_cb(self, msg):
        """Read the head RGB image as an (H, W, 3) array."""
        if self.bridge is not None:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            rgb = bgr[..., ::-1]
        else:
            rgb = self._manual_decode_image(msg)
        self.latest_image = rgb

    def _manual_decode_image(self, msg):
        import cv2
        if msg.encoding == "rgb8":
            img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            return img.copy()
        if msg.encoding in ("bgr8", "8UC3"):
            bgr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        elif msg.encoding == "mono8":
            gray = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        else:
            raise ValueError(f"Unsupported image encoding: {msg.encoding}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def call_ik(self, ee_state_14):
        """Convert a 14-D xyzw end-effector target to arm joint positions."""
        import rospy
        arm_hand_pose = self._ArmHandPose
        two_arm_pose = self._TwoArmHandPose
        two_arm_cmd = self._TwoArmHandPoseCmd
        req_cls = self._TwoArmHandPoseCmdSrvRequest

        left = arm_hand_pose()
        left.pos_xyz = ee_state_14[0:3].tolist()
        left.quat_xyzw = ee_state_14[3:7].tolist()
        left.elbow_pos_xyz = [0.0, 0.0, 0.0]
        left.joint_angles = [0.0] * 7

        right = arm_hand_pose()
        right.pos_xyz = ee_state_14[7:10].tolist()
        right.quat_xyzw = ee_state_14[10:14].tolist()
        right.elbow_pos_xyz = [0.0, 0.0, 0.0]
        right.joint_angles = [0.0] * 7

        hand_poses = two_arm_pose()
        hand_poses.header.stamp = rospy.Time.now()
        hand_poses.header.frame_id = "world"
        hand_poses.left_pose = left
        hand_poses.right_pose = right

        cmd = two_arm_cmd()
        cmd.hand_poses = hand_poses
        cmd.use_custom_ik_param = False
        cmd.joint_angles_as_q0 = True
        cmd.frame = 1

        req = req_cls()
        req.twoArmHandPoseCmdRequest = cmd
        try:
            resp = self.ik_client(req)
            if resp.success:
                return resp.q_arm
            rospy.logwarn_throttle(1.0, "IK call failed (success=False)")
            return None
        except Exception as e:
            rospy.logwarn_throttle(1.0, f"IK service call exception: {e}")
            return None

    def publish_arm_joints(self, q_arm):
        """Publish a single-point arm trajectory 20 ms in the future."""
        msg = self._ArmTargetPoses()
        msg.times = [0.02]
        if isinstance(q_arm, np.ndarray):
            q_arm = q_arm.tolist()
        msg.values = q_arm
        self.arm_pub.publish(msg)

    def publish_hand(self, hand_cmd):
        """Publish left and right six-joint hand commands."""
        msg = self._RobotHandPosition()
        msg.left_hand_position = hand_cmd[0:6].tolist()
        msg.right_hand_position = hand_cmd[6:12].tolist()
        self.hand_pub.publish(msg)

    def get_obs(self):
        """Wait for and return copies of the latest pose and image."""
        import rospy
        while self.latest_qpos is None or self.latest_image is None:
            rospy.sleep(0.001)
        return self.latest_qpos.copy(), self.latest_image.copy()

    def step(self, action_safe):
        """Solve the IK at every control step, then publish arm and hand commands.
        If the IK fails, the last valid joint target is repeated."""
        import rospy
        ee_target = action_safe[:14]
        hand_cmd = action_safe[14:26]
        q_arm = self.call_ik(ee_target)
        if q_arm is not None:
            self.latest_q_arm = q_arm
        if self.latest_q_arm is not None:
            self.publish_arm_joints(self.latest_q_arm)
        else:
            rospy.logwarn_throttle(1.0, "No valid q_arm cached, skipping arm command")
        self.publish_hand(hand_cmd)
