"""Local simulation only. SDL supplies standardized Xbox axes, never motor commands."""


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
