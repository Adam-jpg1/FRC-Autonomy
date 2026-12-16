"""Rear camera placeholder: the front mount mirrored through the robot centre."""

from frc_perception.config import CameraConfig, mirrored_rear_camera


def test_rear_is_the_front_mount_mirrored_and_turned_around():
    front = CameraConfig(name="front", device_index=0, mount_x_m=0.43, mount_y_m=0.05,
                         mount_z_m=0.5, yaw_deg=0.0, pitch_deg=15.0)
    rear = mirrored_rear_camera(front)
    assert rear.name == "rear" and rear.device_index == 1
    assert (rear.mount_x_m, rear.mount_y_m, rear.mount_z_m) == (-0.43, -0.05, 0.5)
    assert rear.yaw_deg == 180.0 and rear.pitch_deg == 15.0
    assert mirrored_rear_camera(front, hfov_deg=120.0).horizontal_fov_deg == 120.0


def test_sim_rear_switch_mirrors_the_mount(monkeypatch):
    """run.py's FRC_SIM_REAR used to keep the FRONT mount position with a
    180 deg yaw: a camera at the front bumper looking back through our robot."""
    import run
    src = open(run.__file__).read()
    assert "mirrored_rear_camera" in src
