"""Local simulation only. SDL supplies standardized Xbox axes, never motor commands."""


import json
import math


def validate_recording(samples, seconds):
    """Validate the entire Xbox log before enabling the simulated driver."""
    if not isinstance(samples, list) or not samples or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("expected a nonempty array and positive finite duration")
    previous = None
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"invalid sample {index}")
        t, axes = sample.get("t"), sample.get("axes")
        if (type(t) not in (int, float) or not 0 <= t <= seconds
                or (t != 0 if previous is None else not previous < t <= previous + .25)):
            raise ValueError(f"sample {index} must start at zero or advance by at most 250 ms")
        if (not isinstance(axes, list) or len(axes) != 6
                or any(type(v) not in (int, float) or not -1 <= v <= 1 for v in axes)
                or axes[2] < 0 or axes[3] < 0):
            raise ValueError(f"sample {index} requires six numeric Xbox axes with nonnegative triggers")
        previous = t
    if seconds - previous > .25:
        raise ValueError("driver capture must span the trial within 250 ms")


def read_recording(path, seconds):
    def unique_keys(pairs):
        sample = dict(pairs)
        if len(sample) != len(pairs):
            raise ValueError("duplicate keys in driver recording")
        return sample

    samples = json.loads(path.read_text(), object_pairs_hook=unique_keys)
    validate_recording(samples, seconds)
    return samples


def normalize(left_x, left_y, trigger, right_x, right_y):
    def stick(v):
        return max(-1.0, min(v / 32767.0, 1.0))

    return [
        stick(left_x),
        stick(left_y),
        max(0.0, stick(trigger)),
        0.0,
        stick(right_x),
        stick(right_y),
    ]


class Gamepad:
    def __init__(self):
        import pygame
        from pygame._sdl2 import controller

        self.pg = pygame
        pygame.display.init()
        controller.init()
        if not controller.get_count() or not controller.is_controller(0):
            raise RuntimeError("SDL Xbox-compatible controller 0 required")
        self.device = controller.Controller(0)

    def ready(self):
        axes = self.read()
        return all(abs(v) <= .1 for v in axes) and self.device.get_button(
            self.pg.CONTROLLER_BUTTON_START
        )

    def read(self):
        pg = self.pg
        pg.event.pump()
        if not self.device.attached() or self.device.get_button(
            pg.CONTROLLER_BUTTON_BACK
        ):
            raise RuntimeError("driver aborted or controller disconnected")
        return normalize(
            *(
                self.device.get_axis(axis)
                for axis in (
                    pg.CONTROLLER_AXIS_LEFTX,
                    pg.CONTROLLER_AXIS_LEFTY,
                    pg.CONTROLLER_AXIS_TRIGGERLEFT,
                    pg.CONTROLLER_AXIS_RIGHTX,
                    pg.CONTROLLER_AXIS_RIGHTY,
                )
            )
        )
