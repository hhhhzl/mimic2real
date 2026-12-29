"""When a motion-capture frame was captured, on this host's clock.

Motive stamps every frame with its own high-resolution clock, at the camera's mid-exposure and
at transmission. The two clocks run at the same rate (20 parts in a million apart, measured on
the first robot session) but have unrelated origins, so one number connects them: the smallest
``received - transmit`` seen so far belongs to a frame that crossed the network without waiting.
Every other frame's excess over it is time that frame spent waiting.

Taking ``received - latency`` for the capture time instead, a frame that waited in the network
looks new. Over WiFi that is not rare: on the first robot session the stream stopped for about
80 ms every 5 s, and twice for 1.8 and 4.0 s, after which all the frames of the pause arrived
together, up to 4 s old.

What even an unhindered frame takes on the way shows in no stamp and is left in: a few
milliseconds through a relay over WiFi (the captured tilt followed the IMU's within 10 ms on
23 robot runs).
"""

import math


class CaptureClock:
    """``drift``: how fast the smallest offset may grow again, s per s, so that it
    follows the clocks' difference in rate. ``restart``: an offset this much larger than the
    smallest (s) means Motive's clock started again."""

    def __init__(self, drift=1e-4, restart=10.0):
        self.drift, self.restart = float(drift), float(restart)
        self._offset = self._received = None
        self.waited = 0.0  # s the newest frame waited beyond an unhindered one

    def captured(self, frame, received):
        """The capture time of ``frame`` (a ``natnet.Frame``) that arrived at ``received``."""
        if not (math.isfinite(frame.exposure) and math.isfinite(frame.transmit)):
            self.waited = 0.0
            return received - frame.latency  # no stamps: the source says how old it is, if anything
        offset = received - frame.transmit
        if self._offset is None or offset - self._offset > self.restart:
            self._offset = offset
        else:
            grown = self._offset + self.drift * max(0.0, received - self._received)
            self._offset = min(offset, grown)
        self._received = received
        self.waited = offset - self._offset
        return frame.exposure + self._offset
