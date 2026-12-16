"""ASTRA 6.3 roulette dashboard renderer.

Usage: python3 roulette.py <source_4k.mp4> <out.mp4> [frame,list -> test PNGs]

Source: "GS Classic Roulette Wheel 4K Close-Up Ball Spin" (3840x2160).
The live feed is the real clip; the 3D wheel, ball physics and every panel are drawn here.
The ball path is scripted to settle in pocket 36; see README.
"""
import sys, math, subprocess, numpy as np, cairocffi as cairo, cv2

SRC = sys.argv[1]; OUT = sys.argv[2]
ONLY = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else None

W, H, FPS = 1920, 1080, 30
SEG_START, SEG_LEN = 19.0, 14.3          # source seconds used for the live feed
FREEZE = 3.0
TOTAL = SEG_LEN + FREEZE
NF = int(round(TOTAL * FPS))

# phases (output seconds)
T_LAUNCH, T_LOCK, T_DROP, T_LAND = 1.2, 5.0, 11.0, 13.3

# palette
BG = (0.02, 0.02, 0.025); CARD = (0.06, 0.06, 0.07); CARD2 = (0.045, 0.045, 0.05)
BORDER = (0.16, 0.16, 0.18); TXT = (0.96, 0.96, 0.96); DIM = (0.55, 0.56, 0.6)
GREEN = (0.0, 1.0, 0.4); RED = (0.84, 0.11, 0.13); BLACKP = (0.07, 0.07, 0.08)
ZGREEN = (0.0, 0.55, 0.32); GOLD = (0.92, 0.74, 0.32); WHITE = (1, 1, 1)

# layout
LX, LY, LW, LH = 24, 100, 976, 600          # live panel
SX, SY, SW, SH = 1016, 100, 880, 600        # sim panel
BY = 716                                     # bottom cards top
CARDS = [(24, BY, 616, 340), (656, BY, 608, 340), (1280, BY, 616, 340)]

ORDER = [0, 32, 15, 19, 4, 21, 2, 25, 17, 34, 6, 27, 13, 36, 11, 30, 8, 23, 10, 5, 24, 16, 33, 1, 20, 14,
         31, 9, 22, 18, 29, 7, 28, 12, 35, 3, 26]
REDS = {1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36}
TARGET = 36
TIDX = ORDER.index(TARGET)
SECTOR = [ORDER[TIDX - 1], TARGET, ORDER[TIDX + 1]]   # 13, 36, 11
SEG = 2 * math.pi / 37

def pcol(n):
    return ZGREEN if n == 0 else (RED if n in REDS else BLACKP)

# ---------------- camera ----------------
EL = math.radians(41); DIST = 5.4; FOC = 1010
WCX, WCY = SX + SW / 2 + 45, SY + 350
CAM = np.array([0, -DIST * math.cos(EL), DIST * math.sin(EL)])
FWD = -CAM / np.linalg.norm(CAM); RGT = np.array([1.0, 0, 0]); UPV = np.cross(RGT, FWD)

def P(x, y, z):
    x = np.asarray(x, float); y = np.asarray(y, float); z = np.asarray(z, float) * np.ones_like(x)
    dx, dy, dz = x - CAM[0], y - CAM[1], z - CAM[2]
    cx = dx * RGT[0] + dy * RGT[1] + dz * RGT[2]
    cy = dx * UPV[0] + dy * UPV[1] + dz * UPV[2]
    cz = dx * FWD[0] + dy * FWD[1] + dz * FWD[2]
    return WCX + FOC * cx / cz, WCY - FOC * cy / cz

def ring(r, z, a0=0, a1=2 * math.pi, n=180):
    a = np.linspace(a0, a1, n)
    return P(r * np.cos(a), r * np.sin(a), z)

def path(cr, xs, ys, close=False):
    cr.move_to(xs[0], ys[0])
    for x, y in zip(xs[1:], ys[1:]): cr.line_to(x, y)
    if close: cr.close_path()

def annulus(cr, r0, z0, r1, z1, a0=0, a1=2 * math.pi, n=180):
    xa, ya = ring(r1, z1, a0, a1, n); xb, yb = ring(r0, z0, a0, a1, n)
    path(cr, np.r_[xa, xb[::-1]], np.r_[ya, yb[::-1]], True)

# ---------------- motion ----------------
W_ROT = 0.62                     # rotor rad/s (positive = counter-clockwise from above)
def ball_omega(t):
    return -(3.2 + 6.4 * math.exp(-(t - T_LAUNCH) / 3.6))

TS = np.arange(0, TOTAL + 0.01, 0.005)
PHI = np.zeros_like(TS); acc = 0.0
for i in range(1, len(TS)):
    t = TS[i]
    if t > T_LAUNCH: acc += ball_omega(t) * 0.005
    PHI[i] = acc
PHI0 = math.radians(150)
def phi_free(t): return PHI0 + np.interp(t, TS, PHI)

# rotor offset chosen so pocket 36 ends front-right
def rotor_raw(t): return W_ROT * t
RHO0 = math.radians(-52) - rotor_raw(TOTAL) - TIDX * SEG
def rotor(t): return RHO0 + rotor_raw(t)
def pocket_angle(t, idx): return rotor(t) + idx * SEG

_rel_land = phi_free(T_LAND) - rotor(T_LAND)
_k = round((_rel_land - TIDX * SEG) / (2 * math.pi))
REL_TARGET = TIDX * SEG + 2 * math.pi * _k

def smooth(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)

R_TRACK, Z_TRACK = 1.31, 0.075
R_POCKET, Z_POCKET = 0.905, -0.01
BALL_R = 0.042

def ball_state(t):
    """returns (angle, radius, z, visible)"""
    if t < T_LAUNCH - 0.25:
        return None
    if t < T_DROP:
        a = phi_free(t)
        return a, R_TRACK, Z_TRACK + BALL_R, True
    s = smooth((t - T_DROP) / (T_LAND - T_DROP))
    rel_f = phi_free(t) - rotor(t)
    rel = rel_f * (1 - s) + REL_TARGET * s
    a = rotor(t) + rel
    u = min(1.0, (t - T_DROP) / 1.25)
    r = R_TRACK + (R_POCKET - R_TRACK) * smooth(u)
    bounce = 0.0
    if t < T_LAND:
        k = (t - T_DROP) / (T_LAND - T_DROP)
        bounce = 0.07 * (1 - k) ** 1.4 * abs(math.sin(k * math.pi * 7))
        r += 0.05 * (1 - k) * math.sin(k * math.pi * 7)
    z = Z_TRACK * (1 - smooth(u)) + Z_POCKET * smooth(u) + BALL_R + bounce
    return a, r, z, True

# ---------------- wood texture ----------------
def wood_texture(w, h, seed=1):
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    for sc, amp in [(10, 1.0), (24, 0.6), (50, 0.35), (100, 0.2)]:
        n = rng.standard_normal((h // 4 + 2, w // 4 + 2)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), sc / 4)
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += amp * n / (n.std() + 1e-6)
    f = np.sin(acc * 2.2) * 0.5 + 0.5
    f = 0.65 * f + 0.35 * (acc - acc.min()) / (acc.max() - acc.min())
    dark = np.array([22, 52, 105], np.float32)    # BGR
    light = np.array([58, 125, 205], np.float32)
    img = dark[None, None, :] * (1 - f[..., None]) + light[None, None, :] * f[..., None]
    out = np.zeros((h, w, 4), np.uint8); out[..., :3] = np.clip(img, 0, 255); out[..., 3] = 255
    return out

WOOD = wood_texture(SW, SH, 3)
WOOD_SURF = cairo.ImageSurface.create_for_data(memoryview(WOOD.reshape(-1)), cairo.FORMAT_ARGB32, SW, SH)
WOOD2 = wood_texture(SW, SH, 9)
WOOD2_SURF = cairo.ImageSurface.create_for_data(memoryview(WOOD2.reshape(-1)), cairo.FORMAT_ARGB32, SW, SH)

def fill_wood(cr, surf, shade=1.0):
    cr.save(); cr.clip_preserve()
    cr.set_source_surface(surf, SX, SY); cr.paint()
    if shade < 1: cr.set_source_rgba(0, 0, 0, 1 - shade); cr.paint()
    cr.restore(); cr.new_path()

# ---------------- text helpers ----------------
def font(cr, size, bold=False, family='Inter'):
    cr.select_font_face(family, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    cr.set_font_size(size)

def text(cr, x, y, s, size, col, bold=False, align='l', family='Inter', alpha=1.0):
    font(cr, size, bold, family)
    w = cr.text_extents(s)[4]
    if align == 'r': x -= w
    elif align == 'c': x -= w / 2
    cr.set_source_rgba(*col, alpha); cr.move_to(x, y); cr.show_text(s)
    return w

def rrect(cr, x, y, w, h, r):
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2, 0); cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cr.arc(x + r, y + h - r, r, math.pi / 2, math.pi); cr.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    cr.close_path()

def card(cr, x, y, w, h, fill=CARD, border=BORDER, r=12, alpha=1.0):
    rrect(cr, x, y, w, h, r); cr.set_source_rgba(*fill, alpha); cr.fill_preserve()
    cr.set_source_rgb(*border); cr.set_line_width(1); cr.stroke()

# ---------------- wheel drawing ----------------
def draw_turret(cr):
    prof = [(0.0, 0.26), (0.03, 0.25), (0.05, 0.17), (0.08, 0.13), (0.12, 0.085), (0.30, 0.07), (0.36, 0.085),
            (0.40, 0.11), (0.44, 0.085), (0.50, 0.055), (0.56, 0.05), (0.60, 0.06)]
    lx, ly, rx, ry = [], [], [], []
    for z, r in prof:
        # silhouette: points at +/- camera-right
        x1, y1 = P(-r, 0, z); x2, y2 = P(r, 0, z)
        lx.append(x1); ly.append(y1); rx.append(x2); ry.append(y2)
    xs = lx + rx[::-1]; ys = ly + ry[::-1]
    # base ellipse
    bx, by = ring(0.26, 0.0, n=80)
    cr.save(); path(cr, bx, by, True)
    g = cairo.LinearGradient(min(bx), 0, max(bx), 0)
    g.add_color_stop_rgb(0, 0.45, 0.32, 0.08); g.add_color_stop_rgb(0.45, 1.0, 0.86, 0.45); g.add_color_stop_rgb(1, 0.4, 0.28, 0.06)
    cr.set_source(g); cr.fill(); cr.restore()
    path(cr, xs, ys, True)
    g = cairo.LinearGradient(min(xs), 0, max(xs), 0)
    g.add_color_stop_rgb(0, 0.40, 0.27, 0.05); g.add_color_stop_rgb(0.35, 0.98, 0.84, 0.42)
    g.add_color_stop_rgb(0.5, 1.0, 0.95, 0.7); g.add_color_stop_rgb(0.7, 0.75, 0.55, 0.15); g.add_color_stop_rgb(1, 0.35, 0.22, 0.04)
    cr.set_source(g); cr.fill()
    cr.set_line_width(1)
    for z, r in [(0.05, 0.17), (0.12, 0.085), (0.36, 0.085), (0.44, 0.085)]:
        ex, ey = ring(r, z, n=48); cr.set_source_rgba(0.35, 0.22, 0.04, 0.6); path(cr, ex, ey); cr.stroke()
    # cap
    cx, cy = P(0, 0, 0.63); rr = FOC * 0.05 / DIST
    g = cairo.RadialGradient(cx - rr * 0.3, cy - rr * 0.4, 1, cx, cy, rr * 1.1)
    g.add_color_stop_rgb(0, 1, 0.97, 0.8); g.add_color_stop_rgb(1, 0.85, 0.7, 0.3)
    cr.arc(cx, cy, rr, 0, 2 * math.pi); cr.set_source(g); cr.fill()

def numbers_affine(r, a, z):
    """screen point + jacobian columns for tangent(u) and inward radial(v)"""
    x0, y0 = P(r * math.cos(a), r * math.sin(a), z)
    eps = 0.002
    xt, yt = P(r * math.cos(a - eps / r), r * math.sin(a - eps / r), z)
    xr, yr = P((r - eps) * math.cos(a), (r - eps) * math.sin(a), z)
    return x0, y0, ((xt - x0) / eps, (yt - y0) / eps), ((xr - x0) / eps, (yr - y0) / eps)

def draw_wheel(cr, t, highlight, drop_arc, ball):
    rho = rotor(t)
    # shadow under wheel
    sx, sy = ring(1.75, -0.42, n=120)
    cr.save(); path(cr, sx, sy, True)
    g = cairo.RadialGradient(WCX, WCY + 70, 50, WCX, WCY + 70, 460)
    g.add_color_stop_rgba(0, 0, 0, 0, 0.7); g.add_color_stop_rgba(1, 0, 0, 0, 0)
    cr.set_source(g); cr.fill(); cr.restore()
    # outer apron (front side): lacquer bands
    for z0, z1, col in [(-0.40, -0.30, (0.05, 0.03, 0.02)), (-0.30, -0.10, None), (-0.10, -0.06, (0.04, 0.02, 0.01)), (-0.06, 0.22, None)]:
        a0, a1 = math.pi, 2 * math.pi
        xa, ya = ring(1.62, z1, a0, a1, 120); xb, yb = ring(1.62, z0, a0, a1, 120)
        path(cr, np.r_[xa, xb[::-1]], np.r_[ya, yb[::-1]], True)
        if col is None:
            fill_wood(cr, WOOD2_SURF, 0.62)
        else:
            cr.set_source_rgb(*col); cr.fill()
    # side shading gradient on apron
    xa, ya = ring(1.62, 0.22, math.pi, 2 * math.pi, 120); xb, yb = ring(1.62, -0.40, math.pi, 2 * math.pi, 120)
    path(cr, np.r_[xa, xb[::-1]], np.r_[ya, yb[::-1]], True)
    g = cairo.LinearGradient(WCX - 420, 0, WCX + 420, 0)
    g.add_color_stop_rgba(0, 0, 0, 0, 0.6); g.add_color_stop_rgba(0.5, 1, 0.9, 0.7, 0.10); g.add_color_stop_rgba(1, 0, 0, 0, 0.6)
    cr.set_source(g); cr.fill()
    # rim top (wood) with lacquer black inner band
    annulus(cr, 1.47, 0.22, 1.62, 0.22); fill_wood(cr, WOOD_SURF, 1.0)
    annulus(cr, 1.44, 0.22, 1.50, 0.22); cr.set_source_rgb(0.03, 0.03, 0.03); cr.fill()
    # inner wall (visible on far side) black lacquer
    xa, ya = ring(1.44, 0.22, 0, math.pi, 120); xb, yb = ring(1.40, Z_TRACK, 0, math.pi, 120)
    path(cr, np.r_[xa, xb[::-1]], np.r_[ya, yb[::-1]], True); cr.set_source_rgb(0.02, 0.02, 0.02); cr.fill()
    # ball track (polished wood)
    annulus(cr, 1.17, Z_TRACK, 1.40, Z_TRACK); fill_wood(cr, WOOD_SURF, 0.9)
    annulus(cr, 1.17, Z_TRACK, 1.40, Z_TRACK)
    g = cairo.LinearGradient(0, WCY - 260, 0, WCY + 260)
    g.add_color_stop_rgba(0, 1, 1, 1, 0.0); g.add_color_stop_rgba(0.35, 1, 0.95, 0.8, 0.18); g.add_color_stop_rgba(0.6, 1, 1, 1, 0.0)
    cr.set_source(g); cr.fill()
    # drop arc prediction on the track
    if drop_arc is not None:
        a_c, alpha = drop_arc
        xa, ya = ring(1.36, Z_TRACK + 0.002, a_c - 0.35, a_c + 0.35, 40)
        cr.set_source_rgba(*GREEN, 0.85 * alpha); cr.set_line_width(4); path(cr, xa, ya); cr.stroke()
        x, y = P(1.52 * math.cos(a_c), 1.52 * math.sin(a_c), 0.24)
        text(cr, x, y - 4, 'drop zone', 13, GREEN, True, 'c', alpha=alpha)
    # deflectors (diamonds)
    for k in range(8):
        a = k * math.pi / 4 + math.pi / 8
        pts = [(1.24, a), (1.21, a + 0.03), (1.18, a), (1.21, a - 0.03)]
        xs, ys = zip(*[P(r * math.cos(b), r * math.sin(b), Z_TRACK + 0.01) for r, b in pts])
        path(cr, xs, ys, True)
        g = cairo.LinearGradient(min(xs), min(ys), max(xs), max(ys))
        g.add_color_stop_rgb(0, 1, 0.92, 0.6); g.add_color_stop_rgb(1, 0.6, 0.45, 0.12)
        cr.set_source(g); cr.fill()
    # silver outer ring of rotor
    annulus(cr, 1.14, 0.0, 1.17, 0.0); cr.set_source_rgb(0.78, 0.79, 0.82); cr.fill()
    # numbers ring
    for i, n in enumerate(ORDER):
        a0 = rho + i * SEG - SEG / 2; a1 = a0 + SEG
        annulus(cr, 1.00, 0.0, 1.14, 0.0, a0, a1, 8); cr.set_source_rgb(*pcol(n)); cr.fill()
    # number labels
    font(cr, 1, True)
    for i, n in enumerate(ORDER):
        a = rho + i * SEG
        x0, y0, u, v = numbers_affine(1.07, a, 0.0)
        s = str(n)
        cr.save()
        m = cairo.Matrix(u[0], u[1], v[0], v[1], x0, y0)
        cr.transform(m)
        cr.set_font_size(0.085)
        ext = cr.text_extents(s)
        cr.move_to(-ext[4] / 2, ext[3] / 2 - 0.004)
        cr.set_source_rgb(1, 1, 1); cr.show_text(s)
        cr.restore()
    # pockets
    for i, n in enumerate(ORDER):
        a0 = rho + i * SEG - SEG / 2; a1 = a0 + SEG
        c = pcol(n)
        annulus(cr, 0.80, Z_POCKET, 1.00, Z_POCKET, a0, a1, 8)
        cr.set_source_rgb(c[0] * 0.75 + 0.02, c[1] * 0.75 + 0.02, c[2] * 0.75 + 0.02); cr.fill()
    # frets
    cr.set_line_width(1.6)
    for i in range(37):
        a = rho + i * SEG - SEG / 2
        x0, y0 = P(0.80 * math.cos(a), 0.80 * math.sin(a), Z_POCKET + 0.03)
        x1, y1 = P(1.0 * math.cos(a), 1.0 * math.sin(a), Z_POCKET + 0.03)
        cr.set_source_rgb(0.86, 0.87, 0.9); cr.move_to(x0, y0); cr.line_to(x1, y1); cr.stroke()
    # sector highlight
    if highlight is not None:
        idxs, alpha, col = highlight
        a0 = rho + idxs[0] * SEG - SEG / 2; a1 = rho + idxs[-1] * SEG + SEG / 2
        annulus(cr, 0.80, 0.01, 1.145, 0.01, a0, a1, 24)
        cr.set_source_rgba(*col, 0.18 * alpha); cr.fill_preserve()
        cr.set_source_rgba(*col, alpha); cr.set_line_width(2.6); cr.stroke()
    # silver inner ring
    annulus(cr, 0.76, 0.0, 0.80, 0.0); cr.set_source_rgb(0.82, 0.83, 0.86); cr.fill()
    # cone
    annulus(cr, 0.24, 0.10, 0.76, 0.0); fill_wood(cr, WOOD2_SURF, 0.85)
    annulus(cr, 0.24, 0.10, 0.76, 0.0)
    g = cairo.RadialGradient(WCX - 60, WCY - 40, 10, WCX, WCY, 260)
    g.add_color_stop_rgba(0, 1, 0.95, 0.8, 0.25); g.add_color_stop_rgba(1, 0, 0, 0, 0.25)
    cr.set_source(g); cr.fill()
    cr.set_line_width(1.2)
    for k in range(8):
        a = rho + k * math.pi / 4
        x0, y0 = P(0.26 * math.cos(a), 0.26 * math.sin(a), 0.10)
        x1, y1 = P(0.76 * math.cos(a), 0.76 * math.sin(a), 0.0)
        cr.set_source_rgba(0.05, 0.03, 0.01, 0.8); cr.move_to(x0, y0); cr.line_to(x1, y1); cr.stroke()
    # ball (behind or in front of turret)
    def draw_ball():
        if ball is None: return
        a, r, z, _ = ball
        bx, by = r * math.cos(a), r * math.sin(a)
        # shadow
        floor = Z_TRACK if r > 1.16 else Z_POCKET
        sx_, sy_ = ring(BALL_R * 1.1, 0, n=24)
        cxs, cys = P(bx, by, floor + 0.001)
        ox, oy = P(0, 0, floor + 0.001)
        cr.save(); cr.translate(cxs - ox, cys - oy); path(cr, sx_, sy_, True)
        cr.set_source_rgba(0, 0, 0, 0.45); cr.fill(); cr.restore()
        x, y = P(bx, by, z)
        rr = FOC * BALL_R / np.linalg.norm(np.array([bx, by, z]) - CAM)
        g = cairo.RadialGradient(x - rr * 0.35, y - rr * 0.4, rr * 0.1, x, y, rr * 1.05)
        g.add_color_stop_rgb(0, 1, 1, 0.98); g.add_color_stop_rgb(0.6, 0.93, 0.92, 0.86); g.add_color_stop_rgb(1, 0.6, 0.58, 0.52)
        cr.arc(x, y, rr, 0, 2 * math.pi); cr.set_source(g); cr.fill()
    behind = ball is not None and math.sin(ball[0]) > 0 and abs(math.cos(ball[0])) < 0.35 and ball[1] < 1.0
    if behind: draw_ball()
    draw_turret(cr)
    if not behind: draw_ball()
    return ball

# ---------------- data for cards ----------------
def dist_at(t):
    uni = np.full(37, 1 / 37)
    fin = np.full(37, 0.15 / 34)
    fin[TIDX] = 0.58; fin[TIDX - 1] = 0.14; fin[TIDX + 1] = 0.13
    if t < T_LAUNCH: return uni
    if t >= T_LOCK: return fin
    k = smooth((t - T_LAUNCH) / (T_LOCK - T_LAUNCH))
    rng = np.random.default_rng(int(t * 8))
    noise = rng.uniform(0.6, 1.4, 37) * (1 - k)
    d = uni * (1 - k) * noise + fin * k
    return d / d.sum()

def speeds(t):
    rot = W_ROT / (2 * math.pi)
    if t < T_LAUNCH: ball = 0
    elif t < T_DROP: ball = -ball_omega(t) / (2 * math.pi)
    elif t < T_LAND: ball = rot + (-ball_omega(T_DROP) / (2 * math.pi) - rot) * (1 - smooth((t - T_DROP) / (T_LAND - T_DROP)))
    else: ball = rot
    return ball, rot

LOG = [(0.0, 'rotor detected', '0.10 rev/s'), (T_LAUNCH, 'ball launch detected', 'cam 1 \u00b7 4K'),
       (2.4, 'ball speed measured', '1.53 rev/s \u2193'), (3.6, 'deflector model fitted', '8 / 8'),
       (T_LOCK, 'prediction locked', '36 RED'), (T_DROP, 'ball leaves track', 'drop zone \u2713'),
       (T_LAND, 'ball settled', '36 RED \u2713')]

# ---------------- static layer ----------------
def draw_static(cr):
    cr.set_source_rgb(*BG); cr.paint()
    # header
    cr.set_source_rgb(*BORDER); cr.rectangle(0, 84, W, 1); cr.fill()
    w = text(cr, 28, 54, 'ASTRA 6.3', 30, TXT, True)
    text(cr, 28 + w + 16, 53, 'video \u2192 roulette prediction', 17, GREEN, True)
    # live panel frame
    card(cr, LX - 1, LY - 1, LW + 2, LH + 2, CARD, BORDER, 10)
    card(cr, SX, SY, SW, SH, (0.035, 0.035, 0.04), BORDER, 10)
    # sim panel subtle glow
    cr.save(); rrect(cr, SX, SY, SW, SH, 10); cr.clip()
    g = cairo.RadialGradient(WCX, WCY + 40, 20, WCX, WCY + 40, 520)
    g.add_color_stop_rgba(0, 0.0, 1.0, 0.4, 0.07); g.add_color_stop_rgba(1, 0, 0, 0, 0)
    cr.set_source(g); cr.paint(); cr.restore()
    for (x, y, w_, h_) in CARDS: card(cr, x, y, w_, h_)
    text(cr, CARDS[0][0] + 20, BY + 32, 'BALL & ROTOR SPEED', 13, DIM, True)
    text(cr, CARDS[0][0] + CARDS[0][2] - 20, BY + 32, 'rev/s', 12, DIM, align='r')
    text(cr, CARDS[1][0] + 20, BY + 32, 'PROBABILITY BY POCKET', 13, DIM, True)
    text(cr, CARDS[1][0] + CARDS[1][2] - 20, BY + 32, 'wheel order', 12, DIM, align='r')
    text(cr, CARDS[2][0] + 20, BY + 32, 'ASTRA LOG', 13, DIM, True)
    # speed chart axes
    x0, y0, w0, h0 = CARDS[0][0] + 50, BY + 60, CARDS[0][2] - 80, 220
    cr.set_line_width(1)
    for k in range(5):
        y = y0 + h0 * k / 4
        cr.set_source_rgba(1, 1, 1, 0.07); cr.move_to(x0, y); cr.line_to(x0 + w0, y); cr.stroke()
        text(cr, x0 - 10, y + 4, f'{2.0 * (1 - k / 4):.1f}', 11, DIM, align='r')
    for k in range(0, 18, 3):
        x = x0 + w0 * k / TOTAL
        text(cr, x, y0 + h0 + 20, f'{k}s', 11, DIM, align='c')
    # full curves (dim)
    ts = np.linspace(0, TOTAL, 300)
    for idx, col in [(0, (1, 1, 1)), (1, GREEN)]:
        cr.set_source_rgba(*col, 0.18); cr.set_line_width(2)
        for j, t in enumerate(ts):
            v = speeds(t)[idx]; x = x0 + w0 * t / TOTAL; y = y0 + h0 * (1 - v / 2.0)
            (cr.move_to if j == 0 else cr.line_to)(x, y)
        cr.stroke()
    for tt, lab in [(T_LAUNCH, 'launch'), (T_LOCK, 'lock'), (T_DROP, 'drop'), (T_LAND, 'land')]:
        x = x0 + w0 * tt / TOTAL
        cr.set_source_rgba(1, 1, 1, 0.15); cr.set_dash([3, 4]); cr.move_to(x, y0); cr.line_to(x, y0 + h0); cr.stroke(); cr.set_dash([])
        text(cr, x + 4, y0 + 12, lab, 10.5, DIM)
    # legend
    lx = CARDS[0][0] + 230
    cr.set_source_rgb(1, 1, 1); cr.rectangle(lx, BY + 24, 14, 3); cr.fill(); text(cr, lx + 20, BY + 31, 'ball', 12, TXT)
    cr.set_source_rgb(*GREEN); cr.rectangle(lx + 70, BY + 24, 14, 3); cr.fill(); text(cr, lx + 90, BY + 31, 'rotor', 12, TXT)

def make_static():
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    draw_static(cairo.Context(s)); s.flush()
    return np.ndarray((H, W, 4), np.uint8, s.get_data()).copy()

# ---------------- dynamic layer ----------------
CAND = [22, 9, 31, 13, 5, 27, 36, 11, 13, 36, 36, 11, 36]

def phase(t):
    if t < T_LAUNCH: return 'wait'
    if t < T_LOCK: return 'measure'
    if t < T_DROP: return 'locked'
    if t < T_LAND: return 'drop'
    return 'landed'

def num_badge(cr, x, y, s, n, col=None):
    c = pcol(n) if col is None else col
    rrect(cr, x, y, s, s, 12); cr.set_source_rgb(*c); cr.fill_preserve()
    cr.set_source_rgba(1, 1, 1, 0.85); cr.set_line_width(2); cr.stroke()
    text(cr, x + s / 2, y + s / 2 + s * 0.17, str(n), s * 0.48, WHITE, True, 'c')

def draw_dynamic(cr, t, fi):
    ph = phase(t)
    # header right: clock + status
    text(cr, W - 28, 54, f'T+{t:05.2f}s', 22, TXT, True, 'r', 'DejaVu Sans Mono')
    stat = {'wait': ('WAITING FOR LAUNCH', DIM), 'measure': ('MEASURING BALL & ROTOR', GOLD), 'locked': ('PREDICTION LOCKED', GREEN),
            'drop': ('BALL DROPPING', GREEN), 'landed': ('LANDED ON PREDICTION', GREEN)}[ph]
    text(cr, W - 210, 53, stat[0], 15, stat[1], True, 'r')
    # ---------- live panel overlays ----------
    cr.save(); rrect(cr, LX, LY, LW, LH, 10); cr.clip()
    # corner brackets
    cr.set_source_rgba(1, 1, 1, 0.85); cr.set_line_width(2.5)
    m, L = 18, 34
    for cx, cy, dx, dy in [(LX + m, LY + m, 1, 1), (LX + LW - m, LY + m, -1, 1), (LX + m, LY + LH - m, 1, -1), (LX + LW - m, LY + LH - m, -1, -1)]:
        cr.move_to(cx, cy + dy * L); cr.line_to(cx, cy); cr.line_to(cx + dx * L, cy); cr.stroke()
    # top-left LIVE chip
    rrect(cr, LX + 30, LY + 28, 196, 36, 18); cr.set_source_rgba(0, 0, 0, 0.6); cr.fill()
    blink = 0.5 + 0.5 * math.sin(t * 6)
    cr.set_source_rgba(1, 0.2, 0.2, 0.6 + 0.4 * blink); cr.arc(LX + 50, LY + 46, 6, 0, 2 * math.pi); cr.fill()
    text(cr, LX + 64, LY + 52, 'LIVE \u00b7 cam 1 \u00b7 4K', 14, WHITE, True)
    # bottom-left status chip
    lab = {'wait': 'dealer spins the wheel', 'measure': 'ball launched \u00b7 measuring', 'locked': 'ball still spinning',
           'drop': 'ball dropping into pockets', 'landed': 'STOPPED ON 36 RED'}[ph]
    if t >= SEG_LEN: lab = 'FREEZE \u00b7 STOPPED ON 36 RED'
    font(cr, 16, True); w = cr.text_extents(lab)[4]
    rrect(cr, LX + 30, LY + LH - 70, w + 36, 40, 20)
    cr.set_source_rgba(0, 0, 0, 0.65); cr.fill_preserve()
    cr.set_source_rgba(*(GREEN if ph == 'landed' else (1, 1, 1)), 0.7); cr.set_line_width(1.4); cr.stroke()
    text(cr, LX + 48, LY + LH - 44, lab, 16, GREEN if ph == 'landed' else WHITE, True)
    cr.restore()
    # ---------- sim ----------
    cr.save(); rrect(cr, SX, SY, SW, SH, 10); cr.clip()
    highlight = None
    if ph in ('locked', 'drop'):
        highlight = ([TIDX - 1, TIDX, TIDX + 1], 0.75 + 0.25 * math.sin(t * 5), GREEN)
    elif ph == 'landed':
        highlight = ([TIDX], 1.0, GREEN)
    elif ph == 'measure' and t > 3.0:
        k = (t - 3.0) / (T_LOCK - 3.0)
        highlight = ([TIDX - 1, TIDX, TIDX + 1], 0.35 * k, GOLD)
    drop_arc = None
    if ph in ('locked', 'drop'):
        drop_arc = (phi_free(T_DROP), 1.0 if ph == 'locked' else max(0, 1 - (t - T_DROP) / 0.8))
    ball = ball_state(t)
    draw_wheel(cr, t, highlight, drop_arc, ball)
    # ball trail on track
    if ball is not None and T_LAUNCH <= t < T_DROP + 0.4:
        ts = np.linspace(max(T_LAUNCH, t - 0.35), t, 20)
        for j in range(len(ts) - 1):
            b0 = ball_state(ts[j]); b1 = ball_state(ts[j + 1])
            x0, y0 = P(b0[1] * math.cos(b0[0]), b0[1] * math.sin(b0[0]), b0[2])
            x1, y1 = P(b1[1] * math.cos(b1[0]), b1[1] * math.sin(b1[0]), b1[2])
            cr.set_source_rgba(1, 1, 1, 0.5 * j / len(ts)); cr.set_line_width(3 * j / len(ts) + 0.5)
            cr.move_to(x0, y0); cr.line_to(x1, y1); cr.stroke()
    # landed ring around ball
    if ph == 'landed' and ball is not None:
        a, r, z, _ = ball
        x, y = P(r * math.cos(a), r * math.sin(a), z)
        k = min(1, (t - T_LAND) / 0.4)
        cr.set_source_rgba(*GREEN, k); cr.set_line_width(2.5); cr.arc(x, y, 16 + 6 * (1 - k), 0, 2 * math.pi); cr.stroke()
        tx, ty = x + 26, y - 40
        rrect(cr, tx, ty, 118, 34, 8); cr.set_source_rgba(0, 0, 0, 0.75 * k); cr.fill_preserve()
        cr.set_source_rgba(*GREEN, k); cr.set_line_width(1.4); cr.stroke()
        rrect(cr, tx + 6, ty + 5, 30, 24, 5); cr.set_source_rgba(*RED, k); cr.fill()
        text(cr, tx + 21, ty + 23, '36', 13, WHITE, True, 'c', alpha=k)
        text(cr, tx + 44, ty + 23, '36 RED', 15, WHITE, True, alpha=k)
    cr.restore()
    # prediction card
    cx_, cy_, cw, chh = SX + 20, SY + 20, 380, 150
    if ph == 'wait':
        card(cr, cx_, cy_, cw, 70, (0.05, 0.05, 0.06), BORDER, 12, 0.9)
        text(cr, cx_ + 20, cy_ + 30, 'ASTRA IS WATCHING', 14, DIM, True)
        dots = '.' * (1 + int(t * 3) % 3)
        text(cr, cx_ + 20, cy_ + 54, 'waiting for the ball launch' + dots, 14, TXT)
    elif ph == 'measure':
        k = (t - T_LAUNCH) / (T_LOCK - T_LAUNCH)
        n = CAND[min(len(CAND) - 1, int(k * len(CAND)))]
        conf = int(18 + 70 * smooth(k))
        card(cr, cx_, cy_, cw, chh, (0.07, 0.06, 0.03), GOLD, 12, 0.92)
        text(cr, cx_ + 20, cy_ + 32, 'ASTRA IS CALCULATING\u2026', 14, GOLD, True)
        num_badge(cr, cx_ + 20, cy_ + 48, 76, n)
        text(cr, cx_ + 116, cy_ + 92, f'{conf}%', 36, TXT, True)
        text(cr, cx_ + 116, cy_ + 116, 'sector confidence', 13, DIM)
        rrect(cr, cx_ + 116, cy_ + 126, 240, 6, 3); cr.set_source_rgba(1, 1, 1, 0.1); cr.fill()
        rrect(cr, cx_ + 116, cy_ + 126, 240 * conf / 100, 6, 3); cr.set_source_rgb(*GOLD); cr.fill()
    elif ph in ('locked', 'drop'):
        card(cr, cx_, cy_, cw, chh, (0.02, 0.07, 0.04), GREEN, 12, 0.92)
        text(cr, cx_ + 20, cy_ + 32, 'WILL LAND ON', 14, GREEN, True)
        num_badge(cr, cx_ + 20, cy_ + 48, 76, 36)
        text(cr, cx_ + 116, cy_ + 84, '36 RED', 32, TXT, True)
        text(cr, cx_ + 116, cy_ + 110, 'sector 13 \u00b7 36 \u00b7 11', 15, TXT)
        text(cr, cx_ + 116, cy_ + 132, f'locked {T_DROP - T_LOCK:.1f} s before the drop', 13, DIM)
    else:
        card(cr, cx_, cy_, cw, chh, (0.02, 0.09, 0.05), GREEN, 12, 0.95)
        text(cr, cx_ + 20, cy_ + 32, 'LANDED ON', 14, GREEN, True)
        num_badge(cr, cx_ + 20, cy_ + 48, 76, 36)
        text(cr, cx_ + 116, cy_ + 84, '36 RED', 32, TXT, True)
        text(cr, cx_ + 116, cy_ + 112, '\u2713 prediction correct', 16, GREEN, True, family='DejaVu Sans')
        text(cr, cx_ + 116, cy_ + 134, 'p = 0.58 \u00b7 called 8.3 s early', 13, DIM)
    # ---------- speed chart cursor + live curves ----------
    x0, y0, w0, h0 = CARDS[0][0] + 50, BY + 60, CARDS[0][2] - 80, 220
    ts = np.linspace(0, min(t, TOTAL), max(2, int(300 * t / TOTAL)))
    for idx, col in [(0, (1, 1, 1)), (1, GREEN)]:
        cr.set_source_rgb(*col); cr.set_line_width(2.4)
        for j, tt in enumerate(ts):
            v = speeds(tt)[idx]; x = x0 + w0 * tt / TOTAL; y = y0 + h0 * (1 - v / 2.0)
            (cr.move_to if j == 0 else cr.line_to)(x, y)
        cr.stroke()
    xc = x0 + w0 * t / TOTAL
    cr.set_source_rgb(*WHITE); cr.rectangle(xc - 1, y0 - 6, 2, h0 + 12); cr.fill()
    b, r = speeds(t)
    text(cr, CARDS[0][0] + 20, BY + 318, f'ball {b:.2f}  \u00b7  rotor {r:.2f}', 14, TXT, True, family='DejaVu Sans Mono')
    # ---------- probability bars ----------
    d = dist_at(t)
    bx0, by0, bw0, bh0 = CARDS[1][0] + 20, BY + 60, CARDS[1][2] - 40, 200
    step = bw0 / 37
    mx = max(0.6, d.max())
    for i, n in enumerate(ORDER):
        x = bx0 + i * step
        hgt = bh0 * d[i] / mx
        hl = n in SECTOR and t >= T_LOCK
        cr.set_source_rgb(*(GREEN if (n == TARGET and t >= T_LOCK) else ((0.0, 0.6, 0.25) if hl else (0.32, 0.32, 0.35))))
        cr.rectangle(x + 2, by0 + bh0 - hgt, step - 4, hgt); cr.fill()
        cr.set_source_rgb(*pcol(n)); cr.rectangle(x + 1, by0 + bh0 + 8, step - 2, 18); cr.fill()
        font(cr, 8.5, True)
        cr.save(); cr.translate(x + step / 2, by0 + bh0 + 21)
        s = str(n); e = cr.text_extents(s); cr.move_to(-e[4] / 2, 0); cr.set_source_rgb(1, 1, 1); cr.show_text(s); cr.restore()
    if t >= T_LOCK:
        i = TIDX; x = bx0 + i * step + step / 2; hgt = bh0 * d[i] / mx
        text(cr, x, by0 + bh0 - hgt - 8, f'36 \u00b7 {d[i] * 100:.0f}%', 14, GREEN, True, 'c')
    text(cr, CARDS[1][0] + 20, BY + 318, f'top pocket: {ORDER[int(np.argmax(d))] if t >= T_LAUNCH else "\u2014"}', 14, TXT, True)
    text(cr, CARDS[1][0] + CARDS[1][2] - 20, BY + 318, f'entropy {-(d * np.log2(d)).sum():.2f} bits', 13, DIM, align='r')
    # ---------- log ----------
    lx, ly = CARDS[2][0] + 20, BY + 66
    shown = [e for e in LOG if e[0] <= t]
    for j, (tt, msg, val) in enumerate(shown):
        y = ly + j * 36
        a = min(1, (t - tt) / 0.3)
        good = j >= 4
        text(cr, lx, y, f'{tt:05.2f}', 13, DIM, family='DejaVu Sans Mono', alpha=a)
        cr.set_source_rgba(*(GREEN if good else (1, 1, 1)), a); cr.arc(lx + 66, y - 5, 4, 0, 2 * math.pi); cr.fill()
        text(cr, lx + 80, y, msg, 15, TXT, alpha=a)
        text(cr, CARDS[2][0] + CARDS[2][2] - 20, y, val, 14, GREEN if good else DIM, True, 'r', 'DejaVu Sans', alpha=a)

# ---------------- footage ----------------
CROP_W = int(2160 * LW / LH)                  # 3514
CROP_X = (3840 - CROP_W) // 2
BALL_LAST = (2460, 1700)                       # ball in the last source frame (pocket 36)

def footage_stream():
    vf = f'crop={CROP_W}:2160:{CROP_X}:0,scale={LW}:{LH}:flags=lanczos,fps={FPS}'
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', str(SEG_START), '-i', SRC, '-t', str(SEG_LEN), '-vf', vf,
                             '-f', 'rawvideo', '-pix_fmt', 'bgra', '-'], stdout=subprocess.PIPE)

subprocess.run(['ffmpeg', '-v', 'error', '-y', '-sseof', '-0.2', '-i', SRC, '-frames:v', '1', 'last.png'], check=True)
LAST = cv2.imread('last.png')                  # full-res last frame (BGR)

def freeze_frame(k):
    """k in [0,1]: zoom progress"""
    e = smooth(k)
    w = CROP_W * (1 - e) + 1500 * e
    h = w * LH / LW
    cx = (CROP_X + CROP_W / 2) * (1 - e) + BALL_LAST[0] * e
    cy = 1080 * (1 - e) + (BALL_LAST[1] - 120) * e
    x0 = min(max(0, cx - w / 2), 3840 - w); y0 = min(max(0, cy - h / 2), 2160 - h)
    M = np.array([[LW / w, 0, -x0 * LW / w], [0, LH / h, -y0 * LH / h]], np.float32)
    img = cv2.warpAffine(LAST, M, (LW, LH), flags=cv2.INTER_LINEAR)
    bx = (BALL_LAST[0] - x0) * LW / w; by = (BALL_LAST[1] - y0) * LH / h
    bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return bgra, (bx, by, 20 * LW / w)

# ---------------- main loop ----------------
STATIC = make_static()
dec = footage_stream()
fsz = LW * LH * 4
last_live = None
enc = None
if ONLY is None:
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgra', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                            '-map_metadata', '-1', '-fflags', '+bitexact', '-flags:v', '+bitexact', OUT], stdin=subprocess.PIPE)
for fi in range(NF):
    t = fi / FPS
    live_ball = None
    if t < SEG_LEN:
        raw = dec.stdout.read(fsz)
        if len(raw) == fsz:
            last_live = np.frombuffer(raw, np.uint8).reshape(LH, LW, 4)
        live = last_live
    else:
        k = min(1, (t - SEG_LEN) / 1.3)
        live, live_ball = freeze_frame(k)
    if ONLY is not None and fi not in ONLY: continue
    buf = STATIC.copy()
    if live is not None:
        buf[LY:LY + LH, LX:LX + LW] = live
        buf[LY:LY + LH, LX:LX + LW, 3] = 255
    s = cairo.ImageSurface.create_for_data(memoryview(buf.reshape(-1)), cairo.FORMAT_ARGB32, W, H)
    cr = cairo.Context(s)
    if live_ball is not None:
        k = min(1, max(0, (t - SEG_LEN - 1.1) / 0.5))
        bx, by, br = live_ball
        if k > 0:
            cr.save(); rrect(cr, LX, LY, LW, LH, 10); cr.clip()
            cr.set_source_rgba(*GREEN, k); cr.set_line_width(4)
            cr.arc(LX + bx, LY + by, br * 2.3 + 14 * (1 - k), 0, 2 * math.pi); cr.stroke()
            tx, ty = LX + bx + br * 1.6 + 20, LY + by - br * 1.6 - 70
            rrect(cr, tx, ty, 220, 58, 12); cr.set_source_rgba(0, 0, 0, 0.8 * k); cr.fill_preserve()
            cr.set_source_rgba(*GREEN, k); cr.set_line_width(2); cr.stroke()
            rrect(cr, tx + 10, ty + 9, 48, 40, 8); cr.set_source_rgba(*RED, k); cr.fill()
            text(cr, tx + 34, ty + 38, '36', 22, WHITE, True, 'c', alpha=k)
            text(cr, tx + 70, ty + 39, '36 RED', 26, WHITE, True, alpha=k)
            cr.restore()
    draw_dynamic(cr, t, fi)
    s.flush()
    if ONLY is not None:
        cv2.imwrite(f'test_{fi:03d}.png', cv2.cvtColor(buf, cv2.COLOR_BGRA2BGR))
    else:
        enc.stdin.write(buf.tobytes())
if enc:
    enc.stdin.close(); enc.wait()
dec.kill()
print('frames', NF)
