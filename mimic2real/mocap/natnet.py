"""OptiTrack Motive's NatNet stream, read off the wire (stdlib and numpy).

Copied from our internal deployment code (``deploy/real/natnet.py``, commit 2a192637),
with its ``Body`` and ``Frame`` moved in here, ``NatNetSource.sockets``, the frames' stamps and
a receive time per packet added, and two encoders at the end (``frame_packet``,
``server_info_packet``), which the DDS simulator uses to stand in for Motive.

Layout: NatNet 4.1 and later, where every section of a frame of data starts with its count
and its size in bytes, so the sections not read here (marker sets, skeletons, assets, force
plates, devices) are skipped whole. From a frame `parse` keeps

- the rigid bodies: id, position, quaternion (sent xyzw, kept wxyz), mean marker error and
  the tracking flag;
- the loose markers: the labeled-marker section's unlabeled, unoccluded markers, or the
  legacy unlabeled section when the labeled one is empty;
- all single markers the cameras measured in that frame, with their labels;
- the times of mid-exposure and of transmission on the server's clock, and the latency between
  them, once that clock's frequency is known (it comes with `NAT_SERVERINFO`, the answer to a
  connect).

The connect asks for the 4.1 bitstream, as the NatNet SDK's own client does; a server older
than 4.1 is refused instead of misread.

Motive's settings: streaming on, up axis Z, meters, rigid bodies on; data port 1511,
command port 1510, unicast or multicast 239.255.42.99. Frames without bodies and their
timestamps were checked on the lab's Motive 3.5 (NatNet 4.5); the rigid-body section follows
the layout GeneDynamics' parser was checked with on Motive.

World frame: z up, meters, right-handed. A body's pose is its own frame in the world.
"""

import socket
import struct
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Body:
    id: int  # Motive's streaming id
    position: np.ndarray  # [3] m
    quaternion: np.ndarray  # [4] wxyz
    tracked: bool = True
    error: float = 0.0  # mean marker error (m)


@dataclass
class Frame:
    number: int  # Motive's frame counter: a gap is a dropped frame
    bodies: list = field(default_factory=list)  # Body
    markers: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # [N, 3]
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # [M, 3] all measured markers, loose or not
    labels: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # [M] rigid body's id * 65536 + marker
    latency: float = 0.0  # s, camera mid-exposure to leaving Motive
    timestamp: float = float("nan")  # s, Motive's own clock for this frame
    exposure: float = float("nan")  # s, camera mid-exposure on the server's high-resolution clock
    transmit: float = float("nan")  # s, leaving Motive on the same clock
    received: float | None = None  # s, this host's clock when the packet was read


CONNECT, SERVER_INFO, FRAME_OF_DATA, KEEP_ALIVE = 0, 1, 7, 10
MULTICAST = "239.255.42.99"
DATA_PORT, COMMAND_PORT = 1511, 1510

_BODY = struct.Struct("<i3f4ffh")  # 38 bytes
_MARKER = struct.Struct("<i3ffhf")  # 26 bytes: id, position, size, params, residual
_POINT = struct.Struct("<3f")
_OCCLUDED, _MEASURED, _UNLABELED = 0x01, 0x02, 0x10
BITSTREAM = (4, 1, 0, 0)  # the layout ``parse`` reads
_NAME = 256  # sSender.szName


class NatNetError(ValueError):
    pass


@dataclass
class ServerInfo:
    """What ``NAT_SERVERINFO`` says about the server."""

    application: str
    version: tuple  # the application's (major, minor, build, revision)
    natnet: tuple  # the NatNet version it streams
    frequency: int  # high-resolution clock (Hz) of the frame timestamps
    data_port: int
    multicast: bool
    group: str  # multicast group, when ``multicast``

    @property
    def supported(self):
        """Whether ``parse`` reads its frames (0 major: not stated)."""
        return self.natnet[0] == 0 or self.natnet[:2] >= BITSTREAM[:2]

    def summary(self):
        return {
            "application": self.application,
            "version": ".".join(map(str, self.version)),
            "natnet": ".".join(map(str, self.natnet)),
            "clock_hz": self.frequency,
            "transport": f"multicast {self.group}" if self.multicast else "unicast",
        }


def _section(data, offset):
    """(count, payload start, end) of the section at ``offset``."""
    count, size = struct.unpack_from("<ii", data, offset)
    start = offset + 8
    if count < 0 or size < 0 or start + size > len(data):
        raise NatNetError("Truncated NatNet section")
    return count, start, start + size


def parse(data, frequency=None):
    """A ``Frame`` from a NatNet packet, or None for other messages.
    ``frequency``: the server's clock (Hz), for the latency (else 0) and the stamps (else nan)."""
    message, _ = struct.unpack_from("<HH", data, 0)
    if message != FRAME_OF_DATA:
        return None
    frame = Frame(struct.unpack_from("<i", data, 4)[0])
    offset = 8
    _, _, offset = _section(data, offset)  # marker sets
    count, start, offset = _section(data, offset)  # legacy unlabeled markers
    legacy = [_POINT.unpack_from(data, start + 12 * i) for i in range(count)]
    count, start, offset = _section(data, offset)  # rigid bodies
    if offset - start != count * _BODY.size:
        raise NatNetError("Rigid bodies of an unexpected size")
    for i in range(count):
        id_, x, y, z, qx, qy, qz, qw, error, flags = _BODY.unpack_from(
            data, start + i * _BODY.size
        )
        frame.bodies.append(
            Body(
                id_,
                np.array([x, y, z]),
                np.array([qw, qx, qy, qz]),
                tracked=bool(flags & 1),
                error=error,
            )
        )
    _, _, offset = _section(data, offset)  # skeletons
    _, _, offset = _section(data, offset)  # assets
    count, start, offset = _section(data, offset)  # labeled markers
    if offset - start != count * _MARKER.size:
        raise NatNetError("Labeled markers of an unexpected size")
    loose, points, labels = [], [], []
    for i in range(count):
        id_, x, y, z, _, params, _ = _MARKER.unpack_from(data, start + i * _MARKER.size)
        model = id_ >> 16
        if (params & _UNLABELED or model == 0) and not params & _OCCLUDED:
            loose.append((x, y, z))
        if params & (_MEASURED | _UNLABELED) and not params & _OCCLUDED:  # not one filled in from the model
            points.append((x, y, z))
            labels.append(id_)
    if not count:
        loose = points = legacy
        labels = [0] * len(legacy)
    frame.markers = np.array(loose, dtype=np.float64).reshape(-1, 3)
    frame.points = np.array(points, dtype=np.float64).reshape(-1, 3)
    frame.labels = np.array(labels, dtype=np.int64)
    _, _, offset = _section(data, offset)  # force plates
    _, _, offset = _section(data, offset)  # devices
    if offset + 16 <= len(data):  # timecode, subframe, then the timestamp
        frame.timestamp = struct.unpack_from("<d", data, offset + 8)[0]
    if frequency and offset + 40 <= len(data):
        # timecode, subframe, timestamp, then mid-exposure, received, transmit
        exposure, _, transmit = struct.unpack_from("<QQQ", data, offset + 16)
        if transmit and not exposure:  # Motive leaves the exposure out for a second or two now and then
            frame.transmit = transmit / frequency
        elif transmit >= exposure:
            frame.latency = (transmit - exposure) / frequency
            if transmit:
                frame.exposure, frame.transmit = exposure / frequency, transmit / frequency
    return frame


def parse_server_info(data):
    """The ``ServerInfo`` of a ``NAT_SERVERINFO`` packet, or None for other
    messages: sSender (name, version, NatNet version), then the clock
    frequency, data port, multicast flag and group."""
    message, _ = struct.unpack_from("<HH", data, 0)
    if message != SERVER_INFO or len(data) < 4 + _NAME + 8 + 15:
        return None
    offset = 4 + _NAME
    name = data[4:offset].split(b"\0", 1)[0].decode(errors="replace")
    version = tuple(data[offset : offset + 4])
    natnet = tuple(data[offset + 4 : offset + 8])
    frequency, port, multicast = struct.unpack_from("<QH?", data, offset + 8)
    group = socket.inet_ntoa(data[offset + 19 : offset + 23])
    return ServerInfo(name, version, natnet, frequency, port, multicast, group)


def command(message, text=b""):
    return struct.pack("<HH", message, len(text)) + text


def connect_request(bitstream=BITSTREAM):
    """``NAT_CONNECT`` as the SDK's client sends it: sSender with the name
    "Ping", then the connection options (subscribed-data-only off, the
    bitstream version asked for)."""
    sender = bytearray(_NAME + 14)
    sender[:4] = b"Ping"
    sender[_NAME + 9 : _NAME + 13] = bytes(bitstream)
    return command(CONNECT, bytes(sender) + b"\0")


class NatNetSource:
    """Motive's stream on this host. ``poll()`` reads,
    without blocking, every frame that has arrived. ``local_ip``: this host's address on
    Motive's network (multicast is joined there). ``multicast=None``:
    unicast (Motive streams to whoever connects and keeps sending
    keep-alives); with no ``server`` either, it only listens on the data
    port, for packets a relay forwards (``tools/natnet_relay.py``).
    ``tap(received, packet)``, if given, sees every packet before it is
    parsed (``RawLog.write`` records them). ``clock``, if given, is read for
    every packet: reading a packet can wait for the interpreter lock, and one
    time for all packets of a poll was up to 30 ms before some of them came."""

    def __init__(
        self,
        local_ip,
        server=None,
        *,
        multicast=MULTICAST,
        data_port=DATA_PORT,
        command_port=COMMAND_PORT,
        keep_alive=1.0,
        tap=None,
        clock=None,
    ):
        self.clock = clock
        self.local_ip, self.server, self.multicast = local_ip, server, multicast
        self.data_port, self.command_port = int(data_port), int(command_port)
        self.keep_alive, self.tap = keep_alive, tap
        self.info = None  # ServerInfo, once the server answered
        self.frequency = None  # Hz, from the info
        self.received = {"command": 0, "data": 0}  # packets per socket
        self.rejected = 0
        self._data = self._command = None
        self._last_sent = None

    @property
    def relayed(self):
        """Listening only: a relay connects to Motive and forwards."""
        return self.multicast is None and not self.server

    def open(self):
        self._command = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._command.bind((self.local_ip, 0))
        self._command.setblocking(False)
        self._data = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._data.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._data.bind(("" if self.multicast else self.local_ip, self.data_port))
        if self.multicast:
            group = socket.inet_aton(self.multicast) + socket.inet_aton(self.local_ip)
            self._data.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, group)
        self._data.setblocking(False)
        self._send(connect_request())

    def sockets(self):
        """The two sockets, for a reader that waits on them (``select``)."""
        return (self._command, self._data)

    def _send(self, packet):
        if self.server:
            self._command.sendto(packet, (self.server, self.command_port))

    def describe(self):
        if self.relayed:
            transport = "relayed"
        elif self.multicast is None:
            transport = "unicast"
        else:
            transport = f"multicast {self.multicast}"
        return {
            "system": "OptiTrack Motive (NatNet)",
            "transport": transport,
            "listening": f"{self.local_ip}:{self.data_port}",
            "server": None if self.info is None else self.info.summary(),
            "packets": dict(self.received, rejected=self.rejected),
        }

    def problems(self):
        out, packets = [], sum(self.received.values())
        if self.relayed and not packets:
            out.append(
                "Nothing from the relay: is natnet_relay.py running with --to "
                f"<this host>:{self.data_port}, and can its network reach this "
                "host over UDP?"
            )
        elif not packets:
            out.append(
                "No packets at all: check Motive's Streaming > Local Interface "
                "(the card facing this host) and Transmission Type, this "
                "host's address, and the firewalls (UDP 1510 / 1511)."
            )
        elif self.info is None:
            out.append(
                "No server description (relayed: from the relay; else: is the "
                f"server's address right, does UDP {self.command_port} reach "
                "Motive?): latency unknown, counted as 0."
            )
        elif not self.relayed and self.info.multicast != (self.multicast is not None):
            mode = "multicast" if self.info.multicast else "unicast"
            out.append(f"Motive streams {mode}; connect in {mode}.")
        if self.rejected:
            out.append(f"{self.rejected} packets could not be parsed.")
        return out

    def poll(self, now=None):
        frames = []
        # A unicast server streams to the command socket's address.
        for socket_, sock in (("command", self._command), ("data", self._data)):
            for packet in _drain(sock):
                self.received[socket_] += 1
                received = now if self.clock is None else self.clock()
                if self.tap is not None:
                    self.tap(received, packet)
                try:
                    info = parse_server_info(packet)
                    frame = parse(packet, self.frequency)
                except (NatNetError, struct.error):
                    self.rejected += 1
                    continue
                if info is not None:
                    self.info, self.frequency = info, info.frequency or None
                    if not info.supported:
                        raise NatNetError(
                            f"{info.application} streams NatNet "
                            f"{'.'.join(map(str, info.natnet))}; frames are "
                            "read in the 4.1 layout or later"
                        )
                if frame is not None:
                    frame.received = received
                    frames.append(frame)
        unicast = now is not None and not self.multicast and self.keep_alive
        if unicast and (
            self._last_sent is None or now - self._last_sent >= self.keep_alive
        ):
            self._send(command(KEEP_ALIVE))
            self._last_sent = now
        return frames

    def close(self):
        for sock in (self._data, self._command):
            if sock is not None:
                sock.close()
        self._data = self._command = None


class RawLog:
    """NatNet packets as received, for checking the parser offline:
    ``MAGIC``, then per packet the receive time (f64, the poller's clock),
    its length (u32) and its bytes. ``write`` fits ``NatNetSource.tap``."""

    MAGIC = b"natnet raw log\n"
    _HEAD = struct.Struct("<dI")

    def __init__(self, path):
        self._file = open(path, "wb")  # noqa: SIM115 - open for the whole run
        self._file.write(self.MAGIC)
        self.count = 0

    def write(self, received, packet):
        stamp = float("nan") if received is None else received
        self._file.write(self._HEAD.pack(stamp, len(packet)) + packet)
        self.count += 1

    def close(self):
        self._file.close()

    @classmethod
    def read(cls, path):
        """(received, packet) for each packet, in order."""
        with open(path, "rb") as handle:
            if handle.read(len(cls.MAGIC)) != cls.MAGIC:
                raise ValueError(f"Not a NatNet raw log: {path}")
            while head := handle.read(cls._HEAD.size):
                received, length = cls._HEAD.unpack(head)
                packet = handle.read(length)
                if len(packet) != length:
                    raise ValueError(f"Raw log ends inside a packet: {path}")
                yield received, packet


class Forwarder:
    """Sends every packet on to another program (``tap`` of a ``NatNetSource``); that program
    reads them with a ``NatNetSource`` without a ``server``, as from ``tools/natnet_relay.py``."""

    def __init__(self, to):
        host, _, port = str(to).rpartition(":")
        self.address, self.count = (host or "127.0.0.1", int(port)), 0
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setblocking(False)

    def write(self, received, packet):
        del received
        try:
            self._socket.sendto(packet, self.address)
            self.count += 1
        except OSError:  # nobody listens, or the buffer is full: this program goes on
            pass

    def close(self):
        self._socket.close()


def raw_log_bodies(path):
    """``(bodies, markers)`` of a raw log. ``bodies``: Streaming ID -> arrays over the frames
    that carried that rigid body: ``received`` (s, the poller's clock: ``time.monotonic`` in the
    robot program, as the tick record's ``*_mono_ns``), ``frame`` (Motive's frame number),
    ``position`` [N, 3] m, ``quaternion`` [N, 4] wxyz, ``tracked`` [N]. ``markers``: the loose
    (unlabeled) markers of each frame that had any, as (received, frame, [M, 3]) tuples."""
    rows, markers = {}, []
    for received, packet in RawLog.read(path):
        try:
            frame = parse(packet)
        except (NatNetError, struct.error):
            continue
        if frame is None:
            continue
        for body in frame.bodies:
            rows.setdefault(body.id, []).append((received, frame.number, body.position, body.quaternion,
                                                 body.tracked))
        if len(frame.markers):
            markers.append((received, frame.number, frame.markers))
    bodies = {}
    for id_, entries in sorted(rows.items()):
        received, number, position, quaternion, tracked = zip(*entries, strict=True)
        bodies[id_] = {
            "received": np.array(received, dtype=np.float64),
            "frame": np.array(number, dtype=np.int64),
            "position": np.array(position, dtype=np.float64).reshape(-1, 3),
            "quaternion": np.array(quaternion, dtype=np.float64).reshape(-1, 4),
            "tracked": np.array(tracked, dtype=bool),
        }
    return bodies, markers


def _drain(sock):
    while True:
        try:
            packet, _ = sock.recvfrom(65536)
        except (BlockingIOError, InterruptedError):
            return
        yield packet


# -- encoders: Motive's side, for the DDS simulator and the tests --------------------------


def _encode_section(count, payload):
    return struct.pack("<ii", count, len(payload)) + payload


def frame_packet(number, bodies=(), markers=(), *, exposure=0, transmit=0, timestamp=0.0):
    """A NatNet 4.1 frame of data, as Motive sends it. ``bodies``: ``Body``s;
    ``markers``: loose points (sent as unlabeled labeled-markers); ``exposure``,
    ``transmit``: Motive's clock ticks of mid-exposure and transmit; ``timestamp``:
    Motive's frame time (s)."""
    data = struct.pack("<i", number)
    data += _encode_section(0, b"")  # marker sets
    data += _encode_section(0, b"")  # legacy unlabeled markers
    data += _encode_section(
        len(bodies),
        b"".join(
            _BODY.pack(
                int(b.id),
                *map(float, b.position),
                *map(float, (b.quaternion[1], b.quaternion[2], b.quaternion[3], b.quaternion[0])),
                float(b.error),
                1 if b.tracked else 0,
            )
            for b in bodies
        ),
    )
    data += _encode_section(0, b"")  # skeletons
    data += _encode_section(0, b"")  # assets
    data += _encode_section(
        len(markers),
        b"".join(
            _MARKER.pack(50000 + i, *map(float, p), 0.014, _UNLABELED, 0.0)
            for i, p in enumerate(markers)
        ),
    )
    data += _encode_section(0, b"") + _encode_section(0, b"")  # force plates, devices
    # timecode, subframe, timestamp (s), mid-exposure, received, transmit, then precision
    # timestamps and the parameters
    data += struct.pack("<IIdQQQIIh", 0, 0, float(timestamp), exposure, exposure, transmit, 0, 0, 0)
    return struct.pack("<HH", FRAME_OF_DATA, len(data) & 0xFFFF) + data


def server_info_packet(frequency, *, natnet=BITSTREAM, multicast=False, group=MULTICAST,
                       application="Motive", version=(3, 1, 0, 0)):
    """``NAT_SERVERINFO``: what Motive answers to a connect."""
    data = (
        application.encode().ljust(_NAME, b"\0")
        + bytes(version)
        + bytes(natnet)
        + struct.pack("<QH?4s", int(frequency), DATA_PORT, multicast, socket.inet_aton(group))
    )
    return struct.pack("<HH", SERVER_INFO, len(data)) + data
