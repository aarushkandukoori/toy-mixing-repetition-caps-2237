"""Minimal standard-library plotting to PNG (zlib + struct only).

Used by run_demo.py only when matplotlib is not installed, so the demo can
always write results/figure.png. Text is drawn with a built-in 5x7 bitmap
font (upper case only).
"""
import math
import struct
import zlib

BLACK = (0, 0, 0)
GRAY = (105, 105, 105)
LIGHT = (225, 225, 225)
WHITE = (255, 255, 255)

_GLYPHS = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    " ": "00000 00000 00000 00000 00000 00000 00000",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    ",": "00000 00000 00000 00000 01100 00100 01000",
    "%": "11000 11001 00010 00100 01000 10011 00011",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "+": "00000 00100 00100 11111 00100 00100 00000",
    ":": "00000 01100 01100 00000 01100 01100 00000",
    "/": "00000 00001 00010 00100 01000 10000 00000",
    "=": "00000 00000 11111 00000 11111 00000 00000",
}
FONT = {ch: [int(r, 2) for r in rows.split()] for ch, rows in _GLYPHS.items()}


class Canvas:
    """RGB pixel buffer with simple drawing primitives."""

    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.px = bytearray(b"\xff" * (width * height * 3))

    def dot(self, x, y, color):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.px[i:i + 3] = bytes(color)

    def polyline(self, pts, color, width=2, dash=None):
        """Connected segments; dash=(on, off) in pixels, phase kept across segments."""
        phase = 0.0
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            n = max(int(length), 1)
            for i in range(n + 1):
                t = i / n
                if dash is not None and (phase + t * length) % (dash[0] + dash[1]) >= dash[0]:
                    continue
                x = int(round(x0 + t * (x1 - x0)))
                y = int(round(y0 + t * (y1 - y0)))
                for dx in range(width):
                    for dy in range(width):
                        self.dot(x + dx - width // 2, y + dy - width // 2, color)
            phase += length

    def line(self, x0, y0, x1, y1, color, width=1, dash=None):
        self.polyline([(x0, y0), (x1, y1)], color, width, dash)

    def _shape(self, x, y, kind, color, r):
        cx, cy = int(round(x)), int(round(y))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if kind == "o":
                    inside = dx * dx + dy * dy <= r * r
                elif kind == "s":
                    inside = True
                else:  # "^" triangle pointing up
                    inside = 2 * abs(dx) <= dy + r
                if inside:
                    self.dot(cx + dx, cy + dy, color)

    def marker(self, x, y, kind, color, filled=True, r=5):
        self._shape(x, y, kind, color, r)
        if not filled:
            self._shape(x, y, kind, WHITE, r - 2)

    def text(self, x, y, s, color=BLACK, scale=2, align="left", vertical=False):
        """Draw text. Horizontal: (x, y) is the top-left anchor (adjusted by align).
        Vertical: reads bottom to top, x is the left edge, y the anchor point."""
        s = s.upper()
        adv = 6 * scale
        length = len(s) * adv - scale
        off = {"left": 0.0, "center": length / 2.0, "right": float(length)}[align]
        for i, ch in enumerate(s):
            rows = FONT.get(ch, FONT[" "])
            for r, bits in enumerate(rows):
                for c in range(5):
                    if (bits >> (4 - c)) & 1:
                        along = i * adv + c * scale - off
                        for sy in range(scale):
                            for sx in range(scale):
                                if vertical:
                                    self.dot(int(x + r * scale + sy),
                                             int(y - along - sx), color)
                                else:
                                    self.dot(int(x + along + sx),
                                             int(y + r * scale + sy), color)

    def save(self, path):
        stride = self.w * 3
        raw = b"".join(b"\x00" + bytes(self.px[y * stride:(y + 1) * stride])
                       for y in range(self.h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        with open(path, "wb") as fh:
            fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class Axes:
    """A plotting box on a Canvas with linear or log10 axes."""

    def __init__(self, canvas, box, xlim, ylim, xlog=False, ylog=False):
        self.c = canvas
        self.l, self.t, self.r, self.b = box
        self.xlim, self.ylim = xlim, ylim
        self.xlog, self.ylog = xlog, ylog

    @staticmethod
    def _frac(v, lim, log):
        if log:
            lo, hi = math.log10(lim[0]), math.log10(lim[1])
            return (math.log10(v) - lo) / (hi - lo)
        return (v - lim[0]) / (lim[1] - lim[0])

    def to_px(self, x, y):
        return (self.l + self._frac(x, self.xlim, self.xlog) * (self.r - self.l),
                self.b - self._frac(y, self.ylim, self.ylog) * (self.b - self.t))

    def frame(self, xticks, xlabels, yticks, ylabels, xlabel, ylabel, title):
        c = self.c
        for v in xticks:
            px, _ = self.to_px(v, self.ylim[0])
            c.line(px, self.t, px, self.b, LIGHT)
        for v in yticks:
            _, py = self.to_px(self.xlim[0], v)
            c.line(self.l, py, self.r, py, LIGHT)
        c.line(self.l, self.t, self.r, self.t, BLACK)
        c.line(self.l, self.b, self.r, self.b, BLACK)
        c.line(self.l, self.t, self.l, self.b, BLACK)
        c.line(self.r, self.t, self.r, self.b, BLACK)
        for v, lab in zip(xticks, xlabels):
            px, _ = self.to_px(v, self.ylim[0])
            c.line(px, self.b, px, self.b + 5, BLACK)
            c.text(px, self.b + 9, lab, align="center")
        for v, lab in zip(yticks, ylabels):
            _, py = self.to_px(self.xlim[0], v)
            c.line(self.l - 5, py, self.l, py, BLACK)
            c.text(self.l - 9, py - 7, lab, align="right")
        c.text((self.l + self.r) / 2.0, self.b + 34, xlabel, align="center")
        c.text(self.l - 92, (self.t + self.b) / 2.0, ylabel, align="center", vertical=True)
        c.text(self.l, self.t - 26, title)

    def plot(self, xs, ys, color, marker=None, dash=None, filled=True, line=True):
        pts = [self.to_px(x, y) for x, y in zip(xs, ys)]
        if line and len(pts) > 1:
            self.c.polyline(pts, color, 2, dash)
        if marker:
            for px, py in pts:
                self.c.marker(px, py, marker, color, filled)


def nice_ticks(lo, hi, n=5):
    """Round-number linear ticks inside [lo, hi] and their labels."""
    raw = (hi - lo) / n
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    dec = max(0, -int(math.floor(math.log10(step))))
    ticks = [k * step for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]
    return ticks, [f"{t:.{dec}f}" for t in ticks]


def decade_ticks(lo, hi):
    """Powers of ten inside [lo, hi] and their labels."""
    k0 = math.ceil(math.log10(lo) - 1e-9)
    k1 = math.floor(math.log10(hi) + 1e-9)
    ticks = [10.0 ** k for k in range(k0, k1 + 1)]
    return ticks, [f"{t:g}" for t in ticks]
