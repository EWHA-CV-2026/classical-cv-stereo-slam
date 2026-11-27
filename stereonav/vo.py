"""Visual odometry (to be implemented by team member C)

The current driving loop uses the ground-truth pose from the simulation (SimWorld.robot_pose)
Once implemented, run_navigation.py will use this module's estimated pose instead of the ground-truth pose

Plan: SIFT matching on consecutive left images → 3D coordinates from stereo depth → project onto the ground plane →
      estimate a 2D rigid transform (rotation + translation) with RANSAC → accumulate
"""


def estimate_motion(prev_left, prev_depth, cur_left, cur_depth, cfg):
    """Returns: motion in the robot frame (dx [m], dy [m], dyaw [rad])"""
    raise NotImplementedError("visual odometry 구현 예정")
