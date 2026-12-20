#!/usr/bin/env python3
"""Draw the last few minutes of HHZ for a few MB stations as PNG strips for the Home screen widget.

Runs in GitHub Actions every 5 minutes (see .github/workflows/snapshots.yml). It opens ONE
SeedLink connection to EarthScope's public real-time server (v4 over WebSocket, plain TCP as a
fallback), asks for a time window, filters
1-10 Hz (causal 4th-order Butterworth, like the live page), and writes:

    <out>/plots/<STA>.png   1600 x 400 px, black trace on white, minute marks
    <out>/latest.json       window start/end (UTC), when it ran, and per-station status

Requires Python >= 3.10, ObsPy >= 1.4, matplotlib >= 3.8, NumPy (1 or 2).

Examples:
    python tools/make_plots.py --out _site
    python tools/make_plots.py --out /tmp/test --demo     # synthetic data, no network
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from obspy import Stream, Trace, UTCDateTime

STATIONS = ["BUT", "LIMT", "WFMT", "HRY"]


def fetch(server: str, port: int, net: str, stations: list[str], cha: str, t0: UTCDateTime, t1: UTCDateTime, timeout: float) -> Stream:
    """Fallback: plain SeedLink v3 over TCP, one connection (selector without location matches any location)."""
    from obspy.clients.seedlink.basic_client import Client

    client = Client(server, port=port, timeout=timeout)
    multiselect = ",".join(f"{net}_{s}:{cha}" for s in stations)
    return client._multiselect_request(multiselect, t0, t1)


def fetch_ws(url: str, net: str, stations: list[str], cha: str, t0: UTCDateTime, t1: UTCDateTime, timeout: float) -> Stream:
    """SeedLink v4 over WebSocket (the route the live page uses), one connection for all stations.

    v4 packet: "SE", format, subformat, payload length (uint32 LE), sequence (uint64 LE),
    station-ID length (uint8), station ID, payload (miniSEED 2 read by ObsPy; miniSEED 3 counted and skipped).
    """
    import asyncio
    import io
    import struct

    import websockets
    from obspy import read

    sel = f"*_{cha[0]}_{cha[1]}_{cha[2]}"
    when = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")

    async def run() -> Stream:
        st, skipped, reach, refused = Stream(), 0, {}, set()
        async with websockets.connect(url, max_size=2**22, open_timeout=20, close_timeout=5,
                                      user_agent_header="mb-live-snapshots/1.0 (github.com/andresp-wave/mb-live)") as ws:
            async def text() -> str:
                r = await asyncio.wait_for(ws.recv(), 20)
                return r.decode(errors="replace") if isinstance(r, bytes) else r

            await ws.send("HELLO\r\n")
            hello = ""
            while hello.count("\n") < 2:
                hello += await text()
            print("server:", hello.splitlines()[0][:100], file=sys.stderr)
            if "SLPROTO:4" not in hello:
                raise RuntimeError("server does not offer SeedLink v4")
            cmds = ["SLPROTO 4.0"]
            for s in stations:
                cmds += [f"STATION {net}_{s}", f"SELECT {sel}", f"DATA ALL {when(t0)} {when(t1)}"]
            for c in cmds:
                await ws.send(c + "\r\n")
                r = await text()
                if not r.startswith("OK"):
                    print(f"{c} -> {r.strip()[:80]}", file=sys.stderr)
                    if c.startswith("STATION"):
                        refused.add(c.split("_", 1)[1])
            await ws.send("END\r\n")
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            while loop.time() < deadline:
                want = [s for s in stations if s not in refused]
                if want and all(reach.get(s, t0) >= t1 - 1 for s in want):
                    break
                try:
                    m = await asyncio.wait_for(ws.recv(), max(0.1, deadline - loop.time()))
                except (asyncio.TimeoutError, websockets.ConnectionClosed):
                    break
                if isinstance(m, str) or m[:2] != b"SE":
                    continue
                fmt, (n,), sl = m[2:3], struct.unpack_from("<I", m, 4), m[16]
                payload = m[17 + sl:17 + sl + n]
                if fmt != b"2":
                    skipped += 1
                    continue
                for tr in read(io.BytesIO(payload), format="MSEED"):
                    st += tr
                    reach[tr.stats.station] = max(reach.get(tr.stats.station, t0), tr.stats.endtime)
        if skipped:
            print(f"skipped {skipped} packets that were not miniSEED 2", file=sys.stderr)
        return st

    return asyncio.run(run())


def demo(stations: list[str], t0: UTCDateTime, t1: UTCDateTime) -> Stream:
    rng = np.random.default_rng(1)
    st = Stream()
    for s in stations[:-1]:                      # last station left empty on purpose
        n = int((t1 - t0) * 100)
        t = np.arange(n) / 100
        y = 3000 + 900 * np.sin(2 * np.pi * 0.17 * t) + 40 * rng.standard_normal(n)
        y += np.where(t > 300, 2500 * np.exp(-(t - 300) / 6) * np.sin(2 * np.pi * 4 * (t - 300)), 0)
        st += Trace(y.astype(np.int32), {"network": "MB", "station": s, "channel": "HHZ", "sampling_rate": 100, "starttime": t0})
    return st


def plot(tr: Trace | None, t0: UTCDateTime, t1: UTCDateTime, path: Path) -> None:
    fig = plt.figure(figsize=(16, 4), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, t1 - t0)
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    first = 60 - (t0.second + t0.microsecond / 1e6)        # minute marks, UTC minutes
    for x in np.arange(first, t1 - t0, 60):
        ax.axvline(x, color="#d9d9d9", lw=2, zorder=0)
    if tr is None or tr.stats.npts < 10:
        ax.set_ylim(-1, 1)
        ax.text((t1 - t0) / 2, 0, "No data", ha="center", va="center", fontsize=60, color="#8a8a8a")
    else:
        x = tr.times(reftime=t0)
        y = tr.data.astype(float)
        if np.ma.isMaskedArray(tr.data):
            y = np.ma.filled(tr.data.astype(float), np.nan)
        peak = np.nanmax(np.abs(y)) or 1.0
        ax.plot(x, y, color="#111111", lw=1.4)
        ax.set_ylim(-1.08 * peak, 1.08 * peak)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="output folder (plots/ and latest.json go here)")
    ap.add_argument("--ws", default="wss://rtserve.earthscope.org/seedlink", help="SeedLink v4 WebSocket address, tried first")
    ap.add_argument("--server", default="rtserve.earthscope.org", help="plain SeedLink host, the fallback")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--net", default="MB")
    ap.add_argument("--stations", default=",".join(STATIONS), help="comma-separated station codes")
    ap.add_argument("--channel", default="HHZ")
    ap.add_argument("--minutes", type=float, default=10, help="window length")
    ap.add_argument("--lag", type=float, default=30, help="seconds before now where the window ends (data latency)")
    ap.add_argument("--timeout", type=float, default=90)
    ap.add_argument("--demo", action="store_true", help="synthetic data, no network")
    a = ap.parse_args()

    stations = [s.strip().upper() for s in a.stations.split(",") if s.strip()]
    now = UTCDateTime()
    t1 = UTCDateTime(int((now - a.lag).timestamp))
    t0 = t1 - a.minutes * 60
    pad = 60                                                  # filter warm-up, trimmed off
    error = None
    st, source = Stream(), "demo"
    if a.demo:
        st = demo(stations, t0 - pad, t1)
    else:
        for source, get in ((a.ws, lambda: fetch_ws(a.ws, a.net, stations, a.channel, t0 - pad, t1, 45)),
                            (f"{a.server}:{a.port}", lambda: fetch(a.server, a.port, a.net, stations, a.channel, t0 - pad, t1, a.timeout))):
            try:
                st, error = get(), None
                if len(st):
                    break
                error = "no data"
            except Exception as e:                            # try the next route; still write plots and status
                error = f"{type(e).__name__}: {e}"
            print(f"{source} failed: {error}", file=sys.stderr)

    (a.out / "plots").mkdir(parents=True, exist_ok=True)
    status = {}
    for s in stations:
        sel = st.select(station=s).copy()
        tr = None
        if len(sel):
            sel.merge(method=1, fill_value=None)
            tr = sel[0]
            tr.data = tr.data.astype(np.float64) if not np.ma.isMaskedArray(tr.data) else tr.data.astype(np.float64)
            if not np.ma.isMaskedArray(tr.data):
                tr.detrend("demean")
                tr.filter("bandpass", freqmin=1, freqmax=min(10, 0.45 * tr.stats.sampling_rate), corners=4, zerophase=False)
            else:                                             # gaps: filter each piece
                pieces = tr.split()
                pieces.detrend("demean")
                pieces.filter("bandpass", freqmin=1, freqmax=10, corners=4, zerophase=False)
                pieces.merge(method=1, fill_value=None)
                tr = pieces[0]
            tr.trim(t0, t1)
        plot(tr, t0, t1, a.out / "plots" / f"{s}.png")
        last = tr.stats.endtime if tr is not None and tr.stats.npts else None
        status[s] = {"last": str(last) if last else None, "behind_s": round(t1 - last, 1) if last else None}

    info = {"generated": str(UTCDateTime()), "start": str(t0), "end": str(t1), "minutes": a.minutes,
            "filter": "1-10 Hz Butterworth, 4 poles, causal", "source": source,
            "stations": status, "error": error}
    (a.out / "latest.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
