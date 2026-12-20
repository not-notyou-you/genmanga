# genmanga/synthetic_refs.py
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw

try:
    import cairocffi as cairo
except (ImportError, OSError):
    cairo = None

POSES = {
    "stand_ready": dict(torso=5, a_up=-20, a_lo=40, b_up=20, b_lo=-40, a_th=-12, a_sh=6, b_th=12, b_sh=-6),
    "run": dict(torso=12, a_up=-60, a_lo=-130, b_up=50, b_lo=120, a_th=-45, a_sh=10, b_th=30, b_sh=80),
    "jump_spike": dict(torso=0, a_up=-150, a_lo=160, b_up=143, b_lo=143, a_th=-21, a_sh=14, b_th=14, b_sh=-18),
    "land_squat": dict(torso=0, a_up=-49, a_lo=-121, b_up=49, b_lo=121, a_th=-31, a_sh=9, b_th=31, b_sh=-9),
    "serve_toss": dict(torso=-5, a_up=-170, a_lo=-175, b_up=120, b_lo=170, a_th=-8, a_sh=0, b_th=10, b_sh=0),
    "bump_receive": dict(torso=0, a_up=20, a_lo=40, b_up=-20, b_lo=-40, a_th=-30, a_sh=15, b_th=30, b_sh=-15),
    "reach": dict(torso=20, a_up=-40, a_lo=-30, b_up=100, b_lo=95, a_th=-35, a_sh=-10, b_th=40, b_sh=20),
    "celebrate": dict(torso=0, a_up=-150, a_lo=-165, b_up=150, b_lo=165, a_th=-10, a_sh=-5, b_th=10, b_sh=5),
    "walk": dict(torso=3, a_up=-20, a_lo=-30, b_up=20, b_lo=35, a_th=-20, a_sh=-5, b_th=15, b_sh=25),
    "point": dict(torso=0, a_up=-90, a_lo=-90, b_up=15, b_lo=10, a_th=-8, a_sh=0, b_th=8, b_sh=0),
    "kick": dict(torso=-15, a_up=-70, a_lo=-100, b_up=80, b_lo=110, a_th=-85, a_sh=-90, b_th=5, b_sh=0),
    "block_jump": dict(torso=0, a_up=-172, a_lo=-175, b_up=172, b_lo=175, a_th=-5, a_sh=15, b_th=5, b_sh=-15),
    "crouch_ready": dict(torso=25, a_up=-35, a_lo=-80, b_up=35, b_lo=80, a_th=-60, a_sh=5, b_th=60, b_sh=-5),
    "lunge": dict(torso=10, a_up=-100, a_lo=-110, b_up=40, b_lo=60, a_th=-55, a_sh=5, b_th=35, b_sh=35),
    "tired": dict(torso=0, a_up=-12, a_lo=12, b_up=12, b_lo=-12, a_th=-30, a_sh=20, b_th=30, b_sh=-20),
    "throw": dict(torso=-10, a_up=-80, a_lo=-60, b_up=140, b_lo=100, a_th=-25, a_sh=5, b_th=25, b_sh=40),
}

CASES = [
    ("rally01", "badminton", [("stand_ready", "a boy holding a badminton racket in ready stance, focused", "Ayo!"),
                              ("lunge", "the boy lunging to return a low shuttlecock", ""),
                              ("jump_spike", "the boy jumping high to smash the shuttlecock", "Sekarang!")]),
    ("volley02", "volleyball", [("serve_toss", "a boy tossing a volleyball up for a jump serve", "Servis!"),
                                ("jump_spike", "the boy spiking the volleyball over the net", ""),
                                ("land_squat", "the boy landing after the spike", "Masuk!")]),
    ("defense03", "volleyball", [("crouch_ready", "a boy crouching in receive position", "Datang!"),
                                 ("bump_receive", "the boy receiving the ball with a forearm pass", ""),
                                 ("reach", "the boy stretching sideways to reach the ball", "Belum selesai!")]),
    ("block04", "volleyball", [("stand_ready", "a boy watching the opponent at the net", ""),
                               ("block_jump", "the boy jumping to block with both arms raised", "Blok!"),
                               ("celebrate", "the boy celebrating with arms raised", "Yes!")]),
    ("training05", "running", [("walk", "a boy walking onto an outdoor track in the morning", "Pagi..."),
                               ("run", "the boy sprinting on the track", ""),
                               ("tired", "the boy bent over, hands on knees, out of breath", "Capek...")]),
    ("coach06", "sports", [("run", "a boy running across the court", ""),
                           ("throw", "the boy throwing a ball to a teammate", "Tangkap!"),
                           ("point", "the boy pointing forward giving instructions", "Ke sana!")]),
    ("football07", "football", [("run", "a boy dribbling a soccer ball while running", ""),
                                ("kick", "the boy kicking the soccer ball hard", "Tendang!"),
                                ("celebrate", "the boy celebrating a goal", "Gol!")]),
    ("comeback08", "badminton", [("tired", "a tired boy catching his breath on the court", "Masih bisa..."),
                                 ("stand_ready", "the boy standing up again, determined", ""),
                                 ("jump_spike", "the boy jumping for a powerful smash", "Ini dia!")]),
    ("rooftop09", "daily", [("walk", "a boy walking on a school rooftop at sunset", ""),
                            ("point", "the boy pointing at the sky", "Lihat itu!"),
                            ("celebrate", "the boy raising both arms happily", "Keren!")]),
    ("match10", "volleyball", [("serve_toss", "a boy preparing to serve in a gym", ""),
                               ("lunge", "the boy stepping forward to reach the ball", "Kejar!"),
                               ("block_jump", "the boy jumping at the net", "")]),
]

PALETTES = [((0.95, 0.45, 0.10), (0.12, 0.12, 0.15)), ((0.15, 0.40, 0.85), (0.95, 0.95, 0.95)),
            ((0.85, 0.15, 0.20), (0.10, 0.10, 0.10)), ((0.20, 0.60, 0.35), (0.20, 0.20, 0.25)),
            ((0.55, 0.30, 0.75), (0.15, 0.15, 0.20))]
SKIN = (0.93, 0.78, 0.66)
LINE = (0.10, 0.10, 0.10)


def _vec(angle_deg, length):
    a = math.radians(angle_deg)
    return math.sin(a) * length, math.cos(a) * length


def skeleton(p):
    L = dict(torso=0.30, neck=0.05, head=0.075, sho=0.09, hip=0.06, up=0.16, lo=0.15, th=0.23, sh=0.22, foot=0.06)
    P = (0.0, 0.0)
    t = math.radians(p["torso"])
    up = (math.sin(t), -math.cos(t))
    perp = (math.cos(t), math.sin(t))
    N = (P[0] + up[0] * L["torso"], P[1] + up[1] * L["torso"])
    k = dict(neck=N, head=(N[0] + up[0] * (L["neck"] + L["head"]), N[1] + up[1] * (L["neck"] + L["head"])))
    k["asho"] = (N[0] - perp[0] * L["sho"], N[1] - perp[1] * L["sho"])
    k["bsho"] = (N[0] + perp[0] * L["sho"], N[1] + perp[1] * L["sho"])
    k["ahip"] = (P[0] - perp[0] * L["hip"], P[1] - perp[1] * L["hip"])
    k["bhip"] = (P[0] + perp[0] * L["hip"], P[1] + perp[1] * L["hip"])
    for s in "ab":
        dx, dy = _vec(p[f"{s}_up"], L["up"])
        k[f"{s}elb"] = (k[f"{s}sho"][0] + dx, k[f"{s}sho"][1] + dy)
        dx, dy = _vec(p[f"{s}_lo"], L["lo"])
        k[f"{s}wri"] = (k[f"{s}elb"][0] + dx, k[f"{s}elb"][1] + dy)
        dx, dy = _vec(p[f"{s}_th"], L["th"])
        k[f"{s}knee"] = (k[f"{s}hip"][0] + dx, k[f"{s}hip"][1] + dy)
        dx, dy = _vec(p[f"{s}_sh"], L["sh"])
        k[f"{s}ankle"] = (k[f"{s}knee"][0] + dx, k[f"{s}knee"][1] + dy)
        side = -1 if s == "a" else 1
        k[f"{s}toe"] = (k[f"{s}ankle"][0] + side * L["foot"], k[f"{s}ankle"][1] + 0.01)
    return k, L["head"]


def fit(k, head_r, W, H, margin=0.08):
    xs = [v[0] for v in k.values()] + [k["head"][0] - head_r, k["head"][0] + head_r]
    ys = [v[1] for v in k.values()] + [k["head"][1] - head_r, k["head"][1] + head_r]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    s = min(W * (1 - 2 * margin) / bw, H * (1 - 2 * margin) / bh)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return {n: (W / 2 + (x - cx) * s, H / 2 + (y - cy) * s) for n, (x, y) in k.items()}, head_r * s, s


def _limb(ctx, a, b, w, color):
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for col, lw in ((LINE, w + 5), (color, w)):
        ctx.set_source_rgb(*col)
        ctx.set_line_width(lw)
        ctx.move_to(*a)
        ctx.line_to(*b)
        ctx.stroke()


def _poly(ctx, pts, color):
    ctx.move_to(*pts[0])
    for q in pts[1:]:
        ctx.line_to(*q)
    ctx.close_path()
    ctx.set_source_rgb(*color)
    ctx.fill_preserve()
    ctx.set_source_rgb(*LINE)
    ctx.set_line_width(4)
    ctx.stroke()


def _head(ctx, c, r, hair):
    x, y = c
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(0.85, 1.0)
    ctx.arc(0, 0, r, 0, 2 * math.pi)
    ctx.restore()
    ctx.set_source_rgb(*SKIN)
    ctx.fill_preserve()
    ctx.set_source_rgb(*LINE)
    ctx.set_line_width(4)
    ctx.stroke()
    ctx.set_source_rgb(*hair)
    ctx.arc(x, y - r * 0.3, r * 0.95, math.pi * 1.05, math.pi * 1.95)
    ctx.close_path()
    ctx.fill()
    ctx.set_source_rgb(0.08, 0.08, 0.1)
    for dx in (-0.3, 0.3):
        ctx.arc(x + dx * r, y, r * 0.09, 0, 2 * math.pi)
        ctx.fill()
    ctx.set_line_width(3)
    ctx.move_to(x - r * 0.2, y + r * 0.48)
    ctx.line_to(x + r * 0.2, y + r * 0.48)
    ctx.stroke()


SS = 3


def _rgb(c):
    return tuple(int(round(v * 255)) for v in c)


def _canvas(W, H):
    t = np.linspace(0, 1, H * SS)[:, None, None]
    top, bot = np.array([0.88, 0.90, 0.93]), np.array([0.76, 0.74, 0.70])
    a = ((top * (1 - t) + bot * t) * 255).astype(np.uint8)
    img = Image.fromarray(np.repeat(a, W * SS, axis=1))
    return img, ImageDraw.Draw(img)


def _p(q):
    return (q[0] * SS, q[1] * SS)


def _pil_limb(d, a, b, w, color):
    for col, lw in ((LINE, w + 5), (color, w)):
        r = lw * SS / 2
        d.line([_p(a), _p(b)], fill=_rgb(col), width=max(1, int(round(lw * SS))))
        for q in (a, b):
            x, y = _p(q)
            d.ellipse([x - r, y - r, x + r, y + r], fill=_rgb(col))


def _pil_poly(d, pts, color):
    d.polygon([_p(q) for q in pts], fill=_rgb(color), outline=_rgb(LINE), width=4 * SS)


def _pil_head(d, c, r, hair):
    x, y = _p(c)
    r = r * SS
    d.ellipse([x - 0.85 * r, y - r, x + 0.85 * r, y + r], fill=_rgb(SKIN), outline=_rgb(LINE), width=4 * SS)
    cy = y - 0.3 * r
    rr = 0.95 * r
    d.chord([x - rr, cy - rr, x + rr, cy + rr], start=189, end=351, fill=_rgb(hair))
    for dx in (-0.3, 0.3):
        er = 0.09 * r
        d.ellipse([x + dx * r - er, y - er, x + dx * r + er, y + er], fill=_rgb((0.08, 0.08, 0.1)))
    d.line([(x - 0.2 * r, y + 0.48 * r), (x + 0.2 * r, y + 0.48 * r)], fill=_rgb((0.08, 0.08, 0.1)), width=3 * SS)


def _finish(img, W, H, path):
    out = img.resize((W, H), Image.LANCZOS)
    if path:
        out.save(path)
    return out


def _render_pil(pose_name, W, H, palette=0, path=None):
    k, hr = skeleton(POSES[pose_name])
    k, hr, s = fit(k, hr, W, H, margin=0.12)
    hr = 0.065 * s
    shirt, shorts = PALETTES[palette % len(PALETTES)]
    img, d = _canvas(W, H)
    wl, wa = 0.0575 * s, 0.0375 * s
    for side in ("b", "a"):
        _pil_limb(d, k[f"{side}hip"], k[f"{side}knee"], wl, SKIN)
        _pil_limb(d, k[f"{side}knee"], k[f"{side}ankle"], wl * 0.85, SKIN)
        _pil_limb(d, k[f"{side}ankle"], k[f"{side}toe"], wl * 0.7, (0.95, 0.95, 0.95))
    _pil_poly(d, [k["asho"], k["bsho"], k["bhip"], k["ahip"]], shirt)
    mid = lambda a, b, t: (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    _pil_poly(d, [k["ahip"], k["bhip"], mid(k["bhip"], k["bknee"], 0.4), mid(k["ahip"], k["aknee"], 0.4)], shorts)
    _pil_limb(d, k["neck"], mid(k["asho"], k["bsho"], 0.5), wa * 0.9, SKIN)
    for side in ("a", "b"):
        _pil_limb(d, k[f"{side}sho"], k[f"{side}elb"], wa, SKIN)
        _pil_limb(d, k[f"{side}elb"], k[f"{side}wri"], wa * 0.85, SKIN)
    _pil_head(d, k["head"], hr, (0.08, 0.08, 0.10))
    return _finish(img, W, H, path)


def _render_face_pil(W, H, palette=0, path=None):
    shirt, _ = PALETTES[palette % len(PALETTES)]
    img, d = _canvas(W, H)
    r = min(W, H) * 0.30
    cx, cy = W / 2, H * 0.46
    _pil_poly(d, [(cx - r * 1.9, H), (cx - r * 1.6, cy + r * 1.55), (cx - r * 0.5, cy + r * 1.25),
                  (cx + r * 0.5, cy + r * 1.25), (cx + r * 1.6, cy + r * 1.55), (cx + r * 1.9, H)], shirt)
    _pil_limb(d, (cx, cy + r * 0.8), (cx, cy + r * 1.35), r * 0.55, SKIN)
    for sx in (-1, 1):
        x, y = _p((cx + sx * r * 0.86, cy + r * 0.05))
        er = r * 0.16 * SS
        d.ellipse([x - er, y - er, x + er, y + er], fill=_rgb(SKIN), outline=_rgb(LINE), width=3 * SS)
    _pil_head(d, (cx, cy), r, (0.08, 0.08, 0.10))
    return _finish(img, W, H, path)


def use_cairo():
    return cairo is not None and os.environ.get("GENMANGA_RENDERER", "").lower() != "pil"


def render(pose_name, W, H, palette=0, path=None):
    if not use_cairo():
        return _render_pil(pose_name, W, H, palette, path)
    k, hr = skeleton(POSES[pose_name])
    k, hr, s = fit(k, hr, W, H, margin=0.12)
    hr = 0.065 * s
    shirt, shorts = PALETTES[palette % len(PALETTES)]
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    ctx = cairo.Context(surf)
    g = cairo.LinearGradient(0, 0, 0, H)
    g.add_color_stop_rgb(0, 0.88, 0.90, 0.93)
    g.add_color_stop_rgb(1, 0.76, 0.74, 0.70)
    ctx.set_source(g)
    ctx.paint()
    wl, wa = 0.0575 * s, 0.0375 * s
    for side in ("b", "a"):
        _limb(ctx, k[f"{side}hip"], k[f"{side}knee"], wl, SKIN)
        _limb(ctx, k[f"{side}knee"], k[f"{side}ankle"], wl * 0.85, SKIN)
        _limb(ctx, k[f"{side}ankle"], k[f"{side}toe"], wl * 0.7, (0.95, 0.95, 0.95))
    _poly(ctx, [k["asho"], k["bsho"], k["bhip"], k["ahip"]], shirt)
    mid = lambda a, b, t: (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    _poly(ctx, [k["ahip"], k["bhip"], mid(k["bhip"], k["bknee"], 0.4), mid(k["ahip"], k["aknee"], 0.4)], shorts)
    _limb(ctx, k["neck"], mid(k["asho"], k["bsho"], 0.5), wa * 0.9, SKIN)
    for side in ("a", "b"):
        _limb(ctx, k[f"{side}sho"], k[f"{side}elb"], wa, SKIN)
        _limb(ctx, k[f"{side}elb"], k[f"{side}wri"], wa * 0.85, SKIN)
    _head(ctx, k["head"], hr, (0.08, 0.08, 0.10))
    if path:
        surf.write_to_png(path)
    return surf


def render_face(W, H, palette=0, path=None):
    if not use_cairo():
        return _render_face_pil(W, H, palette, path)
    shirt, _ = PALETTES[palette % len(PALETTES)]
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    ctx = cairo.Context(surf)
    g = cairo.LinearGradient(0, 0, 0, H)
    g.add_color_stop_rgb(0, 0.88, 0.90, 0.93)
    g.add_color_stop_rgb(1, 0.76, 0.74, 0.70)
    ctx.set_source(g)
    ctx.paint()
    r = min(W, H) * 0.30
    cx, cy = W / 2, H * 0.46
    _poly(ctx, [(cx - r * 1.9, H), (cx - r * 1.6, cy + r * 1.55), (cx - r * 0.5, cy + r * 1.25),
                (cx + r * 0.5, cy + r * 1.25), (cx + r * 1.6, cy + r * 1.55), (cx + r * 1.9, H)], shirt)
    _limb(ctx, (cx, cy + r * 0.8), (cx, cy + r * 1.35), r * 0.55, SKIN)
    for sx in (-1, 1):
        ctx.set_source_rgb(*SKIN)
        ctx.arc(cx + sx * r * 0.86, cy + r * 0.05, r * 0.16, 0, 2 * math.pi)
        ctx.fill_preserve()
        ctx.set_source_rgb(*LINE)
        ctx.set_line_width(3)
        ctx.stroke()
    _head(ctx, (cx, cy), r, (0.08, 0.08, 0.10))
    if path:
        surf.write_to_png(path)
    return surf


LIBRARY_ASPECTS = (0.5, 0.71, 1.0, 1.41, 2.0)


def build_library(out_dir, aspects=LIBRARY_ASPECTS, long_side=768):
    os.makedirs(out_dir, exist_ok=True)
    index = []
    for a in aspects:
        W, H = (long_side, int(long_side / a)) if a >= 1 else (int(long_side * a), long_side)
        for name in list(POSES) + ["face"]:
            f = f"{name}_a{a:.2f}.png"
            if name == "face":
                render_face(W, H, path=os.path.join(out_dir, f))
            else:
                render(name, W, H, path=os.path.join(out_dir, f))
            index.append(dict(pose=name, aspect=a, file=f))
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1)
    return index


def panel_sizes(page_w=724, page_h=1024):
    from .generate import LAYOUTS
    return [(max(256, int(b[2] * page_w)), max(256, int(b[3] * page_h))) for b in LAYOUTS[3]]


def build_all(examples_dir, model_complexity=1):
    build(os.path.join(examples_dir, "refs_synthetic"), None)
    build_library(os.path.join(examples_dir, "pose_library"))
    lib = os.path.join(examples_dir, "pose_library")
    res = {r["file"]: r for r in check(lib, model_complexity)}
    idx = json.load(open(os.path.join(lib, "index.json"), encoding="utf-8"))
    for e in idx:
        e["detected"] = bool(res[e["file"]]["detected"])
        e["visible_joints"] = res[e["file"]]["visible"]
    with open(os.path.join(lib, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(idx, fh, indent=1)
    refs = check(os.path.join(examples_dir, "refs_synthetic"), model_complexity)
    return refs, idx


def build(out_dir, cases_json):
    os.makedirs(out_dir, exist_ok=True)
    sizes = [(w * 2, h * 2) for w, h in panel_sizes()]
    out = []
    for ci, (cid, _, panels) in enumerate(CASES):
        items = []
        for pi, ((pose, desc, dialog), (W, H)) in enumerate(zip(panels, sizes)):
            name = f"{cid}_p{pi}_{pose}.png"
            render(pose, W, H, palette=ci, path=os.path.join(out_dir, name))
            base = os.path.dirname(os.path.abspath(cases_json)) if cases_json else os.path.dirname(os.path.abspath(out_dir))
            items.append(dict(description=desc, reference=os.path.relpath(os.path.join(out_dir, name), base),
                              dialogue=dialog, pose=pose))
        out.append(dict(id=cid, panels=items))
    if cases_json:
        with open(cases_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    return out


def check(out_dir, model_complexity=1):
    from PIL import Image
    from .evaluate import PoseScorer
    ps = PoseScorer(model_complexity=model_complexity)
    rows = []
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".png"):
            k = ps.keypoints(Image.open(os.path.join(out_dir, f)).convert("RGB"))
            rows.append(dict(file=f, detected=k is not None, visible=int((k[1] > 0.5).sum()) if k else 0))
    return rows
