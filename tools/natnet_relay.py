"""Forward OptiTrack Motive's NatNet stream to a host that cannot reach
Motive's network (one behind the lab router's NAT, say), as UDP to that
host's address. That host reads it with ``--mocap-relayed`` (tools/run_robot.py,
tools/watch_mocap.py).

Copied from our internal deployment code (``deploy/launch/natnet_relay.py``,
commit 2a192637).

Standard library only, and nothing from this repository: copy this one
file to any machine on Motive's network (Motive's own PC works) and run

    python natnet_relay.py --motive <Motive's address> --to <receiving host>:1511

Unicast (Motive's Transmission Type): the relay connects to Motive's
command port, asking for the 4.1 bitstream as the NatNet SDK's client
does, keeps the connection alive, and forwards every packet Motive sends.
``--multicast`` joins Motive's multicast group instead (it still connects,
for the server's description). The server's description is sent on every
two seconds, so the receiver may start after the relay. ``--seconds`` 0
runs until Ctrl-C.

Every five seconds it prints what it forwarded and how many frames Motive
skipped (gaps in the frame numbers it received): set against the frames
the receiver misses, this says whether frames are lost before or after the
relay.
"""

import argparse
import select
import socket
import struct
import time

CONNECT, SERVER_INFO, FRAME_OF_DATA, KEEP_ALIVE = 0, 1, 7, 10
COMMAND_PORT, DATA_PORT, GROUP = 1510, 1511, "239.255.42.99"
BITSTREAM = (4, 1, 0, 0)
KEEP_ALIVE_EVERY, INFO_EVERY, SILENT, REPORT_EVERY = 1.0, 2.0, 2.0, 5.0


def connect_request():
    """NAT_CONNECT: sSender named "Ping", then the connection options
    (subscribed-data-only off, the bitstream version asked for)."""
    sender = bytearray(256 + 14)
    sender[:4] = b"Ping"
    sender[256 + 9 : 256 + 13] = bytes(BITSTREAM)
    payload = bytes(sender) + b"\0"
    return struct.pack("<HH", CONNECT, len(payload)) + payload


def address(text, port):
    host, _, given = text.rpartition(":")
    return (host, int(given)) if host else (text, port)


def route_to(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((host, port))
        return probe.getsockname()[0]


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--motive", required=True, help="Motive's Local Interface")
    parser.add_argument("--to", required=True, help="HOST[:PORT] to forward to")
    parser.add_argument("--local-ip", help="this machine on Motive's network")
    parser.add_argument("--multicast", nargs="?", const=GROUP, help="group to join")
    parser.add_argument("--command-port", type=int, default=COMMAND_PORT)
    parser.add_argument("--data-port", type=int, default=DATA_PORT)
    parser.add_argument("--seconds", type=float, default=0.0)
    return parser


def run(args, out=print):
    motive = (args.motive, args.command_port)
    target = address(args.to, DATA_PORT)
    local_ip = args.local_ip or route_to(*motive)
    command = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    command.bind((local_ip, 0))
    sockets = [command]
    if args.multicast:
        data = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        data.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        data.bind(("", args.data_port))
        group = socket.inet_aton(args.multicast) + socket.inet_aton(local_ip)
        data.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, group)
        sockets.append(data)
    forward = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    mode = f"multicast {args.multicast}" if args.multicast else "unicast"
    out(f"relay {local_ip} -> Motive {motive[0]} ({mode}) -> {target[0]}:{target[1]}")
    start = now = time.monotonic()
    info = number = None
    last = {"packet": None, "alive": -1e9, "info": -1e9, "report": now, "connect": now}
    forwarded = window = skipped = 0
    command.sendto(connect_request(), motive)
    try:
        while not args.seconds or now - start < args.seconds:
            readable, _, _ = select.select(sockets, [], [], 0.05)
            now = time.monotonic()
            for sock in readable:
                try:
                    packet, _ = sock.recvfrom(65536)
                except (ConnectionResetError, BlockingIOError):  # Windows: ICMP
                    continue
                kind = struct.unpack_from("<H", packet)[0]
                if kind == SERVER_INFO:
                    info, last["info"] = packet, now
                elif kind == FRAME_OF_DATA and len(packet) >= 8:
                    new = struct.unpack_from("<i", packet, 4)[0]
                    if number is not None and new > number + 1:
                        skipped += new - number - 1
                    number = new if number is None else max(number, new)
                forward.sendto(packet, target)
                forwarded, window, last["packet"] = forwarded + 1, window + 1, now
            if info and now - last["info"] >= INFO_EVERY:
                forward.sendto(info, target)
                last["info"] = now
            if not args.multicast and now - last["alive"] >= KEEP_ALIVE_EVERY:
                command.sendto(struct.pack("<HH", KEEP_ALIVE, 0), motive)
                last["alive"] = now
            quiet = now - (last["packet"] or start)
            if quiet >= SILENT and now - last["connect"] >= SILENT:
                command.sendto(connect_request(), motive)  # Motive restarted?
                last["connect"] = now
            if now - last["report"] >= REPORT_EVERY:
                rate = window / (now - last["report"])
                state = (
                    f"{rate:.1f} packets/s"
                    if window
                    else (f"nothing from Motive for {quiet:.0f} s")
                )
                out(
                    f"{now - start:6.0f} s  forwarded {forwarded}  {state}  "
                    f"Motive skipped {skipped} frames"
                )
                last["report"], window = now, 0
    except KeyboardInterrupt:
        pass
    finally:
        for sock in (*sockets, forward):
            sock.close()
    out(f"done: forwarded {forwarded} packets, Motive skipped {skipped} frames")
    return forwarded


if __name__ == "__main__":
    raise SystemExit(0 if run(arguments().parse_args()) else 1)
