"""Synthetic geometric upper bound. Run PYTHONPATH=. python scripts/sim/camera_azimuth.py."""
from dataclasses import replace
import math
import numpy as np
from frc_perception.config import _profile_frc_7447, SimCameraConfig, CLASS_ROBOT
from frc_perception.sim_camera import SimTruth, detections_for

cam = _profile_frc_7447().cameras[0]
sc = SimCameraConfig(box_noise_px=0, detect_prob_near=1, detect_prob_far=1,
                     false_positives_per_frame=0, frame_drop_prob=0)
rng = np.random.default_rng(71)
layouts = [(0,), (0,180), (-30,30), (45,-135), (0,150), (-30,30,180)]
for radius in (1.5, 3.0):
    visible = {}
    for yaw in sorted(set().union(*layouts)):
        visible[yaw] = set()
        for az in range(360):
            th = math.radians(az)
            robot = (8 + radius*math.cos(th), 4 + radius*math.sin(th), 0., True)
            scene = SimTruth((8.,4.,0.), (), (robot,), 0.)
            if detections_for(scene, replace(cam, yaw_deg=yaw), sc, [CLASS_ROBOT], rng):
                visible[yaw].add(az)
    for layout in layouts:
        angles = set().union(*(visible[yaw] for yaw in layout))
        print(radius, layout, len(angles), [a for a in (0,90,180,270) if a in angles])
