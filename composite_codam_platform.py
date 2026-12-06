"""
COMPOSITE DAMAGE-TOLERANCE PLATFORM  (CODAM damage model)
==========================================================

Damage model : CODAM, Williams, Vaziri & Poursartip (2003),
               "A physically based continuum damage mechanics model for thin
               laminated composite structures", Int. J. Solids Struct. 40.
               - residual stiffness R(w), bilinear (paper Eq. 15, 17)
               - damage growth w(F), piecewise linear (paper Eq. 7, 8)
               - damage potential F, equivalent strain (paper Eq. 12)
               - strain equivalence: effective stress = sigma / R (paper Eq. 1, 2)
               - constants: paper Table 2 (T800H/3900-2 CFRP)
Failure      : Hashin (1980) on the effective ply stresses, F >= 1 = ply fails
Loads        : cabin pressure (8000 ft, FAR 25.841) - outside pressure (ISA),
               plus the vibration pressure at mode 1; design load = 1.5 x
               (FAR 25.303)
Stresses     : flat plate / curved shell FE solver (checked against ANSYS),
               embedded at the bottom of this file (ENGINE_SOURCE)

Damage is swept from 0 % to DAMAGE_MAX in steps of DAMAGE_STEP.
Phase I (0 to w_II = 16 %): matrix cracking / delamination, stiffness falls
linearly with damage.  Phase II (above 16 %): fibre breakage begins.
"""

import builtins
import contextlib
import gc
import io
import math

import numpy as np

# ============================================================
# 0. SETTINGS
# ============================================================
DAMAGE_MAX = 30.0       # % : last damage level analysed
DAMAGE_STEP = 5.0       # %

# CODAM constants, paper Table 2 (T800H/3900-2 CFRP).  (tension, compression)
CODAM = dict(
    wm=0.80,            # w'_m : share of damage due to matrix cracking/delamination
    RE=0.65,            # R'_E : residual stiffness at matrix-damage saturation
    FI=0.010,           # F_I  : strain at onset of matrix damage
    FII=0.016,          # F_II : strain at onset of fibre breakage
    FIII=0.040,         # F_III: strain at rupture
    Kx=(1.000, 1.200), Ky=(1.333, 1.400),
    Lx=(1.333, 1.400), Ly=(1.000, 1.200),
    S=4.0, T=1.0, U=1.0,
)


# ============================================================
# 1. CODAM DAMAGE MODEL (paper equations)
# ============================================================
def codam_knee():
    """w_II (Eq. 7) and R_II = E_II = G_II (Eq. 15)."""
    c = CODAM
    w2 = c["wm"] * (c["FII"] - c["FI"]) / (c["FIII"] - c["FI"])
    r2 = 1.0 - (1.0 - c["RE"]) * w2 / c["wm"]
    return w2, r2


def codam_R(w):
    """Normalised residual stiffness R(w), Eq. 17 (bilinear)."""
    w2, r2 = codam_knee()
    if w <= w2:
        return 1.0 + (r2 - 1.0) * w / w2
    return r2 * (1.0 - w) / (1.0 - w2)


def codam_growth(F):
    """Damage reached under a damage potential F, Eq. 8."""
    c = CODAM
    w2, _ = codam_knee()
    if F <= c["FI"]:
        return 0.0
    if F <= c["FII"]:
        return w2 * (F - c["FI"]) / (c["FII"] - c["FI"])
    if F <= c["FIII"]:
        return w2 + (1.0 - w2) * (F - c["FII"]) / (c["FIII"] - c["FII"])
    return 1.0


def codam_potential(ex, ey, gxy, gyz, gzx):
    """Damage potential F (Eq. 12) for the x- and y-direction damage,
    tension / compression constants chosen by the sign of each strain.
    Returns the larger of F_x and F_y at every point."""
    c = CODAM
    out = []
    for K, L in ((c["Kx"], c["Lx"]), (c["Ky"], c["Ly"])):
        k = np.where(ex >= 0, K[0], K[1])
        l = np.where(ey >= 0, L[0], L[1])
        a, b = ex / k, ey / l
        out.append(np.sqrt(np.maximum(a * a - a * b + b * b + (gxy / c["S"]) ** 2
                                      + (gyz / c["T"]) ** 2 + (gzx / c["U"]) ** 2, 0.0)))
    return np.maximum(out[0], out[1])


def damage_from_frequency(f_ratio):
    """Damage w from a measured frequency ratio f_damaged / f_healthy
    (stiffness ~ R, mass unchanged -> f ratio = sqrt(R))."""
    w2, r2 = codam_knee()
    R = f_ratio ** 2
    if R >= r2:
        return w2 * (1.0 - R) / (1.0 - r2)
    return 1.0 - (1.0 - w2) * R / r2


# ============================================================
# 2. ISA STANDARD ATMOSPHERE
# ============================================================
G0 = 9.80665            # m/s^2
R_AIR = 287.05287       # J/(kg K)
R_EARTH = 6356766.0     # m
_ISA_LAYERS = [         # base geopotential alt (m), T (K), lapse (K/m), P (Pa)
    (0.0,     288.15, -0.0065, 101325.0),
    (11000.0, 216.65,  0.0,    22632.06),
    (20000.0, 216.65,  0.0010, 5474.889),
    (32000.0, 228.65,  0.0028, 868.0187),
]
ISA_TOP = 47000.0


def isa_pressure(h_geometric):
    h = R_EARTH * h_geometric / (R_EARTH + h_geometric)
    for i, (hb, Tb, L, Pb) in enumerate(_ISA_LAYERS):
        top = _ISA_LAYERS[i + 1][0] if i + 1 < len(_ISA_LAYERS) else 1e9
        if h <= top:
            if L == 0.0:
                return Pb * math.exp(-G0 * (h - hb) / (R_AIR * Tb))
            return Pb * (Tb / (Tb + L * (h - hb))) ** (G0 / (R_AIR * L))
    return 0.0


def pressure_difference(h, h_cabin):
    return max(isa_pressure(h_cabin) - isa_pressure(h), 0.0)


def safe_altitude(dp_allow, h_cabin):
    if pressure_difference(ISA_TOP, h_cabin) <= dp_allow:
        return math.inf
    lo, hi = h_cabin, ISA_TOP
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if pressure_difference(mid, h_cabin) <= dp_allow:
            lo = mid
        else:
            hi = mid
    return lo


# ============================================================
# 3. INPUT HELPERS
# ============================================================
def ask(prompt, default=None, cast=float):
    d = "" if default is None else f" [default {default}]"
    while True:
        s = input(f"{prompt}{d}: ").strip()
        if s == "" and default is not None:
            return default
        try:
            return cast(s)
        except ValueError:
            print("  please enter a number")


def ask_choice(prompt, choices):
    while True:
        v = ask(prompt, cast=int)
        if v in choices:
            return v
        print(f"  choose one of {sorted(choices)}")


# ============================================================
# 4. STRESS ENGINE (runs the verified FE solver once per damage level)
# ============================================================
def _engine_source():
    w2, r2 = codam_knee()
    src = ENGINE_SOURCE
    # CODAM knee from the paper constants above
    src = src.replace("    omega2 = 0.16\n    x2 = 0.93",
                      f"    omega2 = {w2!r}\n    x2 = {r2!r}", 1)
    # sweep: 0 Hz to 1.2 x highest mode (always contains mode 1)
    src = src.replace('ask("Range Maximum (Hz)", 7100.0 if geometry == 2 else 7000.0)',
                      'ask("Range Maximum (Hz)", round(1.2 * float(frequencies[-1]), 3))', 1)
    return src


def run_engine(cfg, damage_percent):
    """Unit-load (1 Pa) results for one damage level:
    static = 1 Pa static pressure, harm = 1 Pa vibration at mode 1."""
    ans = ["1", f"{damage_percent}"] if damage_percent > 0 else ["0"]
    ans += [str(cfg["geometry"]), str(cfg["L"]), str(cfg["W"])]
    if cfg["geometry"] == 2:
        ans += [str(cfg["angle"])]
    ans += [str(cfg["nx"]), str(cfg["ny"])]
    ans += [str(v) for v in cfg["material"]]
    ans += [str(len(cfg["plies"]))]
    for t, a in cfg["plies"]:
        ans += [str(t), str(a)]
    ans += [str(cfg["bc"]), str(cfg["offset"]), "6",   # 6 modes (ANSYS default)
            "",                                         # no damping
            "0", "", cfg["f_int"]]                      # sweep
    ans += [""] * 7 + ["q", "q"]                        # strengths, quit
    it = iter(ans)
    old_input = builtins.input
    builtins.input = lambda p="": next(it)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            g = {"__name__": "__main__"}
            exec(compile(_engine_source(), "composite_plate_solver_final", "exec"), g)
    finally:
        builtins.input = old_input

    rows = sorted(g["unit_rows"], key=lambda r: r["f"])
    u_static = g["static_solution"]()
    f1 = float(g["frequencies"][0])
    fs = np.array([r["f"] for r in rows])
    if f1 <= fs[0]:
        u_h = rows[0]["u"]
    elif f1 >= fs[-1]:
        u_h = rows[-1]["u"]
    else:
        j = int(np.searchsorted(fs, f1))
        t = (f1 - fs[j - 1]) / (fs[j] - fs[j - 1])
        u_h = (1 - t) * rows[j - 1]["u"] + t * rows[j]["u"]
    u_h = u_h.real
    out = dict(freqs=[float(f) for f in g["frequencies"]], f1=f1, R=float(g["damage_factor"]),
               h_total=float(sum(t for t, _ in g["plies"])),
               w_unit=float(np.abs(u_static[2::6]).max()),
               static=_fields(g, u_static), harm=_fields(g, u_h))
    del g
    gc.collect()
    return out


def _fields(g, u):
    """Per ply: stresses (MPa, shell axes x / t) at both faces; and the
    strains at every ply surface for the CODAM damage potential."""
    eps_n, kap_n = g["nodal_strains"](u)
    eps_n, kap_n = eps_n.real, kap_n.real
    Qn = np.real(g["nodal_shear_forces"](u))
    gam = np.linalg.solve(g["_As_use"], Qn.T).T          # transverse shear strains
    z = g["z"]
    stress = []
    for i, (t, ang) in enumerate(g["plies"]):
        Qb = g["qbar"](g["Q_use"], ang)
        stress.append(np.vstack([((eps_n + zk * kap_n) @ Qb.T) / 1e6
                                 for zk in (z[i], z[i + 1])]))
    return dict(stress=stress, angles=[a for _, a in g["plies"]],
                eps=eps_n, kap=kap_n, gam=gam, z=list(z))


# ============================================================
# 5. FAILURE (Hashin on effective stress) AND DAMAGE GROWTH (CODAM)
# ============================================================
MODES = {"ft": "Fibre tension", "fc": "Fibre compression",
         "mt": "Matrix tension", "mc": "Matrix compression"}


def to_material(sx, st, txt, ang):
    a = math.radians(ang)
    c, s = math.cos(a), math.sin(a)
    s11 = sx * c * c + st * s * s + 2 * txt * c * s
    s22 = sx * s * s + st * c * c - 2 * txt * c * s
    s12 = (st - sx) * c * s + txt * (c * c - s * s)
    return s11, s22, s12


def hashin(s11, s22, s12, S):
    sh = (s12 / S["S12"]) ** 2
    out = {}
    if s11 >= 0:
        out["ft"] = (s11 / S["XT"]) ** 2 + sh
    else:
        out["fc"] = (s11 / S["XC"]) ** 2
    if s22 >= 0:
        out["mt"] = (s22 / S["YT"]) ** 2 + sh
    else:
        out["mc"] = ((s22 / (2 * S["S23"])) ** 2
                     + (s22 / S["YC"]) * ((S["YC"] / (2 * S["S23"])) ** 2 - 1.0) + sh)
    return out


def evaluate(res, p_static, p_harm, R, S):
    """Worst Hashin index per ply for static + vibration load (both half
    cycles), on the effective stress sigma / R (strain equivalence, CODAM)."""
    eff = 1.0 / R
    plies = []
    for i, ang in enumerate(res["static"]["angles"]):
        fs, fh = res["static"]["stress"][i], res["harm"]["stress"][i]
        worst = (-math.inf, None)
        for sgn in ((1.0, -1.0) if p_harm > 0 else (1.0,)):
            v = (p_static * fs + sgn * p_harm * fh) * eff
            for sx, st, txt in ((v[:, 0].max(), v[:, 1].max(), v[:, 2].max()),
                                (v[:, 0].min(), v[:, 1].min(), v[:, 2].min())):
                for k, val in hashin(*to_material(sx, st, txt, ang), S).items():
                    if val > worst[0]:
                        worst = (val, k)
        plies.append(dict(F=worst[0], mode=worst[1]))
    crit = max(range(len(plies)), key=lambda i: plies[i]["F"])
    return plies, crit


def maxF(res, ps, ph, R, S):
    plies, c = evaluate(res, ps, ph, R, S)
    return plies[c]["F"]


def max_safe_factor(fun):
    if fun(1e9) <= 1.0:
        return math.inf
    lo, hi = 0.0, 1.0
    while fun(hi) <= 1.0:
        lo, hi = hi, hi * 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if fun(mid) <= 1.0:
            lo = mid
        else:
            hi = mid
    return lo


def damage_potential(res, p_static, p_harm):
    """Largest CODAM damage potential F (Eq. 12) in the panel under the
    actual (unfactored) load, over all ply surfaces and both half cycles."""
    Fmax = 0.0
    A, B = res["static"], res["harm"]
    for sgn in ((1.0, -1.0) if p_harm > 0 else (1.0,)):
        eps = p_static * A["eps"] + sgn * p_harm * B["eps"]
        kap = p_static * A["kap"] + sgn * p_harm * B["kap"]
        gam = p_static * A["gam"] + sgn * p_harm * B["gam"]
        for zk in A["z"]:
            e = eps + zk * kap
            F = codam_potential(e[:, 0], e[:, 1], e[:, 2], gam[:, 1], gam[:, 0])
            Fmax = max(Fmax, float(F.max()))
    return Fmax


# ============================================================
# 6. PROJECT DATA (Enter keeps these values)
# ============================================================
PROJECT = dict(
    material=[135, 10, 10, 0.3, 0.3, 0.4, 5, 5, 3.8, 1600],   # E1,E2,E3 GPa, nu12,nu13,nu23, G12,G13,G23 GPa, rho
    strengths=dict(XT=2537.0, XC=1580.0, YT=82.0, YC=236.0, S12=90.0, S23=40.0),  # MPa
    plies=[(0.125, 0), (0.125, 90), (0.125, 90), (0.125, 0)],  # (mm, deg), ply 1 = bottom
    L=0.025, W=0.05,                    # m
    mesh=(100, 200),                    # elements along length, width/arc (0.25 mm = ANSYS mesh)
    bc=1,                               # support condition (see SUPPORTS)
    f_int="50",                         # harmonic sweep 0 Hz .. 1.2 x 6th mode
    cabin_altitude=2438.4,              # m, 8000 ft (FAR 25.841)
    safety_factor=1.5,                  # FAR 25.303
)
SUPPORTS = {1: "simply supported", 2: "clamped", 3: "cantilever (fixed at x = 0, the curved edge)",
            4: "cantilever (fixed at y = 0, a straight edge)", 5: "classical simply supported"}
PLATES = []


def damage_levels():
    n = int(round(DAMAGE_MAX / DAMAGE_STEP))
    return [round(i * DAMAGE_STEP, 6) for i in range(n + 1)]


# ============================================================
# 7. RUN
# ============================================================
def analyse_plate(plate, P_out, p_load):
    P = PROJECT
    SF, S = P["safety_factor"], P["strengths"]
    cfg = dict(geometry=plate["geometry"], L=P["L"], W=P["W"], angle=plate.get("angle", 0.0),
               nx=P["mesh"][0], ny=P["mesh"][1], material=P["material"], plies=P["plies"],
               bc=P["bc"], offset=plate["offset"], f_int=P["f_int"])
    P_cab = isa_pressure(P["cabin_altitude"])
    dp = max(P_cab - P_out, 0.0)
    ps, ph = SF * dp, SF * p_load
    rows = []
    for d in damage_levels():
        print(".", end="", flush=True)
        res = run_engine(cfg, d)
        R = codam_R(d / 100.0)
        plies, crit = evaluate(res, ps, ph, R, S)
        if maxF(res, 0.0, ph, R, S) <= 1.0:
            dp_safe = max_safe_factor(lambda q: maxF(res, q, ph, R, S)) / SF
        else:
            dp_safe = 0.0
        Fd = damage_potential(res, dp, p_load)               # actual load
        rows.append(dict(d=d, R=R, f1=res["f1"], freqs=res["freqs"], plies=plies, crit=crit,
                         dp_safe=dp_safe, Fd=Fd, w_grow=codam_growth(Fd) * 100.0,
                         w_ratio=res["w_unit"] * ps / res["h_total"]))
    print(" done")
    return rows, P_cab


def fmt_alt(dp_safe, P_cab):
    if dp_safe <= 0:
        return "not safe"
    if P_cab - dp_safe <= 0:
        return "any altitude"
    h = safe_altitude(dp_safe, PROJECT["cabin_altitude"])
    if math.isinf(h):
        return "any altitude"
    return f"{h:,.0f} m ({h/0.3048:,.0f} ft)"


def get_inputs():
    global PLATES
    P = PROJECT
    print("\nPLATE TYPE")
    print("  1 = Flat plate")
    print("  2 = Curved plate")
    print("  3 = Both (compare)")
    kind = ask_choice("Select", {1, 2, 3})
    angle = 60.0
    if kind in (2, 3):
        angle = ask("Curve angle across the width (deg)", 60.0)
    P["L"] = ask("Length (m)", P["L"])
    P["W"] = ask("Width (m)", P["W"])
    flat = dict(name="FLAT PLATE", geometry=1, offset=1)
    curved = dict(name=f"CURVED PLATE ({angle:g} deg)", geometry=2, angle=angle, offset=2)
    PLATES = {1: [flat], 2: [curved], 3: [flat, curved]}[kind]

    print("\nMESH")
    P["mesh"] = (ask("  Elements along length", P["mesh"][0], int),
                 ask("  Elements along width/arc", P["mesh"][1], int))

    print("\nMATERIAL PROPERTIES  (Enter = default)")
    names = ["E1 (GPa)", "E2 (GPa)", "E3 (GPa)", "nu12", "nu13", "nu23",
             "G12 (GPa)", "G13 (GPa)", "G23 (GPa)", "Density (kg/m^3)"]
    P["material"] = [ask("  " + n, d) for n, d in zip(names, P["material"])]

    print("\nMATERIAL STRENGTHS (MPa)  (Enter = default)")
    for k, lab in (("XT", "Fibre tensile strength XT"), ("XC", "Fibre compressive strength XC"),
                   ("YT", "Matrix tensile strength YT"), ("YC", "Matrix compressive strength YC"),
                   ("S12", "In-plane shear strength S12"), ("S23", "Transverse shear strength S23")):
        P["strengths"][k] = ask("  " + lab, P["strengths"][k])

    print("\nPLY ORIENTATION  (ply 1 = bottom ply)")
    old = P["plies"]
    n = ask("  Number of plies", len(old), int)
    plies = []
    for i in range(n):
        t0, a0 = old[i] if i < len(old) else (old[-1][0], 0.0)
        t = ask(f"  Ply {i+1} thickness (mm)", t0)
        a = ask(f"  Ply {i+1} angle (deg)", a0)
        plies.append((t, a))
    P["plies"] = plies

    print("\nBOUNDARY CONDITIONS")
    print("  1 = Simply supported, all 4 edges (same as ANSYS 'Simply Supported')")
    print("  2 = Fully clamped, all 4 edges")
    print("  3 = Cantilever, fixed along a width edge   (x = 0, the curved edge)")
    print("  4 = Cantilever, fixed along a length edge  (y = 0, a straight edge)")
    print("  5 = Classical simply supported (only w = 0, edges free to slide)")
    while True:
        P["bc"] = ask("  Select boundary condition", P["bc"], int)
        if P["bc"] in SUPPORTS:
            break
        print("  choose 1 to 5")

    print("\nLAMINATE REFERENCE SURFACE (shell offset)")
    print("  1 = Middle (plies centred on the surface)")
    print("  2 = Bottom (plies stacked on one side - ANSYS ACP default)")
    s = input("  Select reference surface [Enter = recommended: flat 1, curved 2]: ").strip()
    if s in ("1", "2"):
        for pl in PLATES:
            pl["offset"] = int(s)


def layup_text():
    P = PROJECT
    angles = "/".join(f"{a:g}" for _, a in P["plies"])
    tot = sum(t for t, _ in P["plies"])
    return (f"{P['L']*1000:g} x {P['W']*1000:g} mm, {len(P['plies'])} plies [{angles}], "
            f"{tot:g} mm thick, {SUPPORTS[P['bc']]}, mesh {P['mesh'][0]} x {P['mesh'][1]}")


def main():
    P = PROJECT
    w2, r2 = codam_knee()
    print("=" * 90)
    print(" COMPOSITE DAMAGE-TOLERANCE PLATFORM  -  CODAM (Williams, Vaziri & Poursartip, 2003)")
    print("=" * 90)
    get_inputs()

    print("\nFLIGHT CONDITION")
    h = ask("Altitude you are flying at (m)")
    P_isa = isa_pressure(h)
    s = input(f"Outside air pressure at that altitude (Pa) "
              f"[Enter = standard atmosphere {P_isa:,.0f} Pa]: ").strip()
    P_out = P_isa if s == "" else float(s)
    p_load = ask("Pressure load on the panel (Pa)", 80.0)

    P_cab = isa_pressure(P["cabin_altitude"])
    dp = max(P_cab - P_out, 0.0)
    print(f"\n  Pressure on the skin : {dp/1000:.1f} kPa  "
          f"(cabin {P_cab/1000:.1f} - outside {P_out/1000:.1f} kPa) + {p_load:g} Pa vibration")

    all_rows = []
    for plate in PLATES:
        print(f"  Analysing {plate['name'].lower()} ", end="", flush=True)
        rows, _ = analyse_plate(plate, P_out, p_load)
        all_rows.append((plate, rows))

    angles = [a for _, a in P["plies"]]
    ply_head = "".join(f"{'Ply ' + str(i+1) + ' (' + format(a, 'g') + ')':>12}"
                       for i, a in enumerate(angles))
    W = 30 + 12 * len(angles) + 26
    for plate, rows in all_rows:
        print("\n" + "=" * W)
        print(f" {plate['name']}  -  {layup_text()}")
        print("=" * W)
        print(f" {'Damage':>6}  {'f1 (Hz)':>8}  {ply_head}   {'Status':<9} Safe up to")
        print("-" * W)
        for r in rows:
            Fs = "".join(f"{p['F']:>12.3f}" for p in r["plies"])
            ok = r["plies"][r["crit"]]["F"] < 1
            print(f" {r['d']:>5.0f}%  {r['f1']:>8.1f}  {Fs}   {'SAFE' if ok else 'NOT SAFE':<9} "
                  f"{fmt_alt(r['dp_safe'], P_cab)}")
        print("-" * W)
        print(" Numbers under each ply = Hashin failure index (ply fails at 1.000)")

        ff = next((r for r in rows if r["plies"][r["crit"]]["F"] >= 1), None)
        last = ff or rows[-1]
        c = last["crit"]; p = last["plies"][c]
        grow = max(r["w_grow"] for r in rows)
        Fd = max(r["Fd"] for r in rows)
        wr = max(r["w_ratio"] for r in rows)
        print(f"\n  Weakest ply      : Ply {c+1} ({angles[c]:g} deg) - {MODES[p['mode']].lower()}")
        print(f"  Result           : " + (f"fails at {ff['d']:.0f} % damage" if ff
                                       else f"safe up to {rows[-1]['d']:.0f} % damage"))
        print(f"  Frequency f1     : {rows[0]['f1']:,.1f} Hz (0 %) -> {rows[-1]['f1']:,.1f} Hz "
              f"({rows[-1]['d']:.0f} %)")
        print(f"  Damage from load : " + ("none" if grow <= 0 else f"up to {grow:.1f} %")
              + f"  (strain {Fd*100:.2f} %, damage starts at {CODAM['FI']*100:.1f} %)")
        if wr > 0.5:
            print(f"  Note             : deflection {wr:.1f} x thickness, results are conservative")
    print("=" * W)


# ============================================================
# 8. EMBEDDED STRESS ENGINE  (composite_plate_solver_final.py)
# ============================================================
ENGINE_SOURCE = r'''import numpy as np
from scipy.sparse import lil_matrix, csr_matrix, coo_matrix, csc_matrix
from scipy.sparse.linalg import eigsh

# ============================================================
# COMPOSITE PLATE / CYLINDRICAL SHELL FEM
# NATURAL FREQUENCY + HARMONIC RESPONSE (PRESSURE -> PRINCIPAL STRESS)
# WITH OVERALL CODAM DAMAGE
#
# FIRST INPUT:
#   0 = Undamaged
#   1 = Damaged
# If damaged, enter ONE overall damage percentage.
# The damage is applied uniformly to the whole laminate.
#
# GEOMETRY:
#   1 = Flat plate
#   2 = Cylindrical curved plate/shell
#
# Curved shell:
#   Enter radius R and included angle.
#   Arc length W = R * angle(rad)
#   Curvature is across the width.
#
# MATERIAL IS ENTERED ONLY ONCE:
#   E1, E2, E3       -> GPa
#   G12, G13, G23    -> GPa
#   nu12, nu13, nu23 -> dimensionless
#   Density          -> kg/m^3
#
# EACH PLY:
#   Thickness -> mm
#   Angle     -> deg
#
# Sparse matrices are used for large meshes.
# ============================================================

# Set True to use 1-point (reduced) integration for transverse shear.
# This removes shear locking (thin plates are otherwise far too stiff).
SHEAR_REDUCED_INTEGRATION = True

# Transverse shear stiffness of the laminate.
#   True  : energy-equivalent shear correction computed through the layers
#           (how a layered shell element such as ANSYS SHELL181 treats it)
#   False : constant factor 5/6 (homogeneous-plate value)
ENERGY_SHEAR_CORRECTION = True

# Set True to remove MEMBRANE LOCKING (assumed-strain membrane terms):
#   - the in-plane shear strain is taken at the element centre
#   - the w/R curvature term in the hoop strain is averaged over the element
# Without this, a curved shell is far too stiff on coarse meshes and the
# frequencies / stresses never converge (checked: 8x8 -> 829 Hz,
# 64x64 -> 477 Hz for the same shell).
MEMBRANE_LOCKING_FIX = True

# Incompatible (enhanced) membrane modes, as used by ANSYS SHELL181 for
# layered composite shells (KEYOPT(3)=2).  Four internal bubble modes per
# element improve in-plane bending and stress gradients (e.g. near clamped
# corners).  They are condensed out, so the number of DOFs is unchanged.
INCOMPATIBLE_MODES = True    # as ANSYS SHELL181 (full integration + incompatible modes); frequencies change < 0.1 %
if INCOMPATIBLE_MODES:
    MEMBRANE_LOCKING_FIX = False      # the enhanced modes replace this fix

print("\n" + "=" * 64)
print(" COMPOSITE FLAT PLATE / CURVED SHELL SOLVER")
print(" NATURAL FREQUENCY WITH OVERALL DAMAGE")
print(" FINAL VERSION (4 Nov 2026) - flat plate + curved shell")
print(" Press Enter at a prompt to use the value of your ANSYS models")
print("=" * 64)


def _inp(prompt, default, cast=float):
    s = input(f"{prompt} [Enter = {default}]: ").strip()
    return cast(default) if s == "" else cast(s)


# ============================================================
# 1. OVERALL DAMAGE - ASKED FIRST
# ============================================================
print("\nDAMAGE STATUS")
print("0 = Undamaged")
print("1 = Damaged")

damage_flag = _inp("Enter damage status", 0, int)

if damage_flag not in (0, 1):
    raise ValueError("Enter 0 for undamaged or 1 for damaged.")

damage_percent = 0.0
damage_factor = 1.0

if damage_flag == 1:
    damage_percent = float(input("Overall damage percentage (0-100): "))
    if not 0.0 <= damage_percent <= 100.0:
        raise ValueError("Damage percentage must be between 0 and 100.")

    # CODAM model from the supplied damage code
    omega = damage_percent / 100.0
    omega2 = 0.16
    x2 = 0.93

    if omega <= omega2:
        damage_factor = 1.0 + (x2 - 1.0) * omega / omega2
    else:
        damage_factor = x2 * (1.0 - omega) / (1.0 - omega2)

    if damage_factor <= 0.0:
        raise ValueError(
            "100% damage gives zero stiffness in the CODAM model "
            "and cannot be solved as a finite-stiffness FEM model."
        )

    print(f"CODAM reduction factor R_X = {damage_factor:.6f}")
else:
    print("Damage status: UNDAMAGED")
    print("CODAM reduction factor R_X = 1.000000")

# ============================================================
# 2. GEOMETRY
# ============================================================
print("\n" + "=" * 64)
print("GEOMETRY")
print("=" * 64)

print("\nPLATE TYPE")
print("1 = Flat plate")
print("2 = Curved (cylindrical) shell")
while True:
    _s = input("Select plate type (1 or 2): ").strip()
    if _s in ("1", "2"):
        geometry = int(_s)
        break
    print("  Please type 1 (flat) or 2 (curved).")

L = _inp("Plate length L (m) (straight pull length)", 0.025)
if L <= 0:
    raise ValueError("L must be positive.")

R = 0.0
alpha = 0.0

W = _inp("Plate width W (m)" + (" (straight line = chord of the arc)" if geometry == 2 else ""), 0.05)
if W <= 0:
    raise ValueError("W must be positive.")

if geometry == 2:
    # Same inputs as the flat plate, plus the curve angle.
    # The width W is curved into an arc of the given angle; W is the
    # straight distance between the two curved-edge ends (chord), as when
    # the width is drawn as a 60 deg arc in the ANSYS geometry.
    alpha_deg = _inp("Curve angle across the width (deg)", 60.0)
    if not 0.0 < alpha_deg < 360.0:
        raise ValueError("Curve angle must be between 0 and 360 degrees.")

    alpha = np.radians(alpha_deg)
    W_chord = W
    R = W_chord / (2.0 * np.sin(alpha / 2.0))
    W = R * alpha                       # arc length used for the mesh

    print(f"Radius of curvature R = {R:.6f} m")
    print(f"Curved arc length     = {W:.6f} m")

# ============================================================
# 3. MESH
# ============================================================
print("\n" + "=" * 64)
print("MESH")
print("=" * 64)

nx = _inp("Elements along length", 100, int)
ny = _inp("Elements along width/arc", 200, int)

if nx < 1 or ny < 1:
    raise ValueError("Mesh numbers must be at least 1.")

# ============================================================
# 4. COMMON MATERIAL - ENTER ONCE
# ============================================================
print("\n" + "=" * 64)
print("COMMON MATERIAL PROPERTIES")
print("=" * 64)
print("\nThe same material is used for every ply.")

E1 = _inp("E1 (GPa)", 135.0) * 1e9
E2 = _inp("E2 (GPa)", 10.0) * 1e9
E3 = _inp("E3 (GPa)", 10.0) * 1e9
nu12 = _inp("nu12", 0.3)
nu13 = _inp("nu13", 0.3)
nu23 = _inp("nu23", 0.4)
G12 = _inp("G12 (GPa)", 5.0) * 1e9
G13 = _inp("G13 (GPa)", 5.0) * 1e9
G23 = _inp("G23 (GPa)", 3.8) * 1e9
rho = _inp("Density (kg/m^3)", 1600.0)

if min(E1, E2, E3, G12, G13, G23, rho) <= 0:
    raise ValueError("E, G and density must be positive.")

# ============================================================
# 5. STACKING SEQUENCE
# ============================================================
nplies = _inp("\nNumber of plies", 4, int)
if nplies < 1:
    raise ValueError("Number of plies must be at least 1.")

plies = []
print("\nEnter only thickness and angle for each ply.")

for i in range(nplies):
    print(f"\nPly {i + 1}")
    thickness = _inp("Thickness (mm)", 0.125) * 1e-3
    angle = _inp("Ply angle (deg)", [0.0, 90.0, 90.0, 0.0][i] if i < 4 else 0.0)

    if thickness <= 0:
        raise ValueError("Ply thickness must be positive.")

    plies.append((thickness, angle))

# ============================================================
# 6. BOUNDARY CONDITIONS
# ============================================================
print("\n" + "=" * 64)
print("BOUNDARY CONDITIONS")
print("=" * 64)
print("1 = Simply supported, all 4 edges (same as ANSYS 'Simply Supported')")
print("2 = Fully clamped, all 4 edges")
print("3 = Cantilever, fixed along a width edge   (x = 0, the curved edge)")
print("4 = Cantilever, fixed along a length edge  (y = 0, a straight edge)")
print("5 = Classical simply supported (only w = 0, edges free to slide)")

bc = _inp("Select boundary condition", 3, int)
if bc not in (1, 2, 3, 4, 5):
    raise ValueError("Boundary condition must be 1 to 5.")

# ------------------------------------------------------------
# LAMINATE REFERENCE SURFACE (shell offset)
#   1 = Middle : plies centred on the modelled surface
#   2 = Bottom : plies stacked on ONE side of the modelled surface.
#                This is what ANSYS ACP does by default (and a Layered
#                Section with Offset Type = Bottom). The boundary conditions
#                then act on a face of the laminate, not its mid-plane,
#                which makes a simply supported plate much stiffer.
# ------------------------------------------------------------
print("\n" + "=" * 64)
print("LAMINATE REFERENCE SURFACE (shell offset)")
print("=" * 64)
print("1 = Middle (plies centred on the surface)")
print("2 = Bottom (plies stacked on one side - ANSYS ACP default)")
# Default checked against ANSYS: curved plate -> 2 (modal within 0.03 %),
# flat plate -> 1 (cantilever ply stresses within ~3 %).
_ref_default = 2 if geometry == 2 else 1
_s = input(f"Select reference surface [Enter = {_ref_default}, recommended for this plate]: ").strip()
offset_type = _ref_default if _s == "" else int(_s)
if offset_type not in (1, 2):
    raise ValueError("Reference surface must be 1 or 2.")

_s = input("\nNumber of natural frequencies [Enter = 6, same as ANSYS 'Max Modes to Find']: ").strip()
nmodes = 6 if _s == "" else int(_s)   # these modes are also used by the harmonic solver (as ANSYS)
if nmodes < 1:
    raise ValueError("Number of modes must be positive.")

# ============================================================
# 7. MATERIAL MATRICES
# ============================================================
def material_matrix(reduction=1.0):
    # Apply the overall damage factor to elastic properties,
    # shear moduli and Poisson ratios. Density is unchanged.
    e1 = E1 * reduction
    e2 = E2 * reduction
    e3 = E3 * reduction
    g12 = G12 * reduction
    g13 = G13 * reduction
    g23 = G23 * reduction
    v12 = nu12 * reduction
    v13 = nu13 * reduction
    v23 = nu23 * reduction

    v21 = v12 * e2 / e1
    v31 = v13 * e3 / e1
    v32 = v23 * e3 / e2

    S = np.array([
        [1/e1,     -v21/e2, -v31/e3, 0, 0, 0],
        [-v12/e1,   1/e2,   -v32/e3, 0, 0, 0],
        [-v13/e1,  -v23/e2,  1/e3,   0, 0, 0],
        [0, 0, 0, 1/g23, 0, 0],
        [0, 0, 0, 0, 1/g13, 0],
        [0, 0, 0, 0, 0, 1/g12]
    ])

    if np.min(np.linalg.eigvalsh(S)) <= 0:
        raise ValueError("The material properties are not physically stable.")

    C = np.linalg.inv(S)

    Q11 = C[0, 0] - C[0, 2] * C[2, 0] / C[2, 2]
    Q12 = C[0, 1] - C[0, 2] * C[2, 1] / C[2, 2]
    Q22 = C[1, 1] - C[1, 2] * C[2, 1] / C[2, 2]
    Q66 = C[5, 5]

    Q = np.array([
        [Q11, Q12, 0.0],
        [Q12, Q22, 0.0],
        [0.0, 0.0, Q66]
    ])

    return Q, g13, g23

Q0, g130, g230 = material_matrix(1.0)
Qd, g13d, g23d = material_matrix(damage_factor)

# ============================================================
# 8. TRANSFORMED STIFFNESS
# ============================================================
def qbar(Q, angle):
    a = np.radians(angle)
    c, s = np.cos(a), np.sin(a)
    q11, q22, q12, q66 = Q[0, 0], Q[1, 1], Q[0, 1], Q[2, 2]

    q11b = q11*c**4 + 2*(q12+2*q66)*c**2*s**2 + q22*s**4
    q22b = q11*s**4 + 2*(q12+2*q66)*c**2*s**2 + q22*c**4
    q12b = (q11+q22-4*q66)*c**2*s**2 + q12*(c**4+s**4)
    q16b = (q11-q12-2*q66)*c**3*s - (q22-q12-2*q66)*c*s**3
    q26b = (q11-q12-2*q66)*c*s**3 - (q22-q12-2*q66)*c**3*s
    q66b = (q11+q22-2*q12-2*q66)*c**2*s**2 + q66*(c**4+s**4)

    return np.array([
        [q11b, q12b, q16b],
        [q12b, q22b, q26b],
        [q16b, q26b, q66b]
    ])


def shear_bar(g13, g23, angle):
    a = np.radians(angle)
    c, s = np.cos(a), np.sin(a)
    gxz = g13*c**2 + g23*s**2
    gyz = g13*s**2 + g23*c**2
    gxys = (g13-g23)*c*s
    return np.array([
        [gxz, gxys],
        [gxys, gyz]
    ])

# ============================================================
# 9. LAMINATE MATRICES
# ============================================================
h = sum(t for t, _ in plies)
z = [-h/2.0] if offset_type == 1 else [0.0]   # ply interfaces from reference surface
for t, _ in plies:
    z.append(z[-1] + t)


def laminate_matrices(Quse, g13, g23):
    A = np.zeros((3, 3))
    B = np.zeros((3, 3))
    D = np.zeros((3, 3))
    As = np.zeros((2, 2))

    for i, (t, angle) in enumerate(plies):
        z0, z1 = z[i], z[i+1]
        qb = qbar(Quse, angle)
        qs = shear_bar(g13, g23, angle)

        A += qb * (z1-z0)
        B += 0.5 * qb * (z1**2-z0**2)
        D += qb * (z1**3-z0**3) / 3.0
        As += qs * (z1-z0)

    As = As * (5.0/6.0)
    if ENERGY_SHEAR_CORRECTION:
        As = energy_shear(Quse, g13, g23, As)
    return A, B, D, As


def energy_shear(Quse, g13, g23, As_flat):
    """Energy-equivalent transverse shear stiffness (cylindrical-bending
    shear-stress distribution, ply by ply).  Reduces exactly to 5/6*G*h for a
    homogeneous plate."""
    out = As_flat.copy()
    ratios = []
    for d in (0, 1):                       # 0: gamma_xz (x bending), 1: gamma_yz
        qb = [qbar(Quse, ang)[d, d] for _, ang in plies]
        gs = [shear_bar(g13, g23, ang)[d, d] for _, ang in plies]
        A_ = sum(q * (z[i+1] - z[i]) for i, q in enumerate(qb))
        S_ = sum(0.5 * q * (z[i+1]**2 - z[i]**2) for i, q in enumerate(qb))
        zn = S_ / A_                                        # neutral surface
        Ds = sum(q * ((z[i+1]-zn)**3 - (z[i]-zn)**3) / 3.0 for i, q in enumerate(qb))
        integral = 0.0                                      # int g(z)^2 / G(z) dz
        g_lo = 0.0
        for i, q in enumerate(qb):
            zz = np.linspace(z[i], z[i+1], 41)
            gz = g_lo + q * (0.5 * ((zz-zn)**2 - (z[i]-zn)**2)) / Ds
            integral += np.trapezoid(gz**2, zz) / gs[i]
            g_lo = gz[-1]
        a_eff = 1.0 / integral
        ratios.append(a_eff / As_flat[d, d])
        out[d, d] = a_eff
    out[0, 1] *= np.sqrt(ratios[0] * ratios[1])             # keep coupling consistent
    out[1, 0] = out[0, 1]
    return out

A0, B0, D0, As0 = laminate_matrices(Q0, g130, g230)
Ad, Bd, Dd, Asd = laminate_matrices(Qd, g13d, g23d)

# Mass moments about the reference surface (I1 = 0 when it is the mid-plane)
mass_area = rho * h                                                  # I0
mass_first = rho * sum(z[i+1]**2 - z[i]**2 for i in range(nplies)) / 2.0   # I1
rotational_inertia = rho * sum(z[i+1]**3 - z[i]**3 for i in range(nplies)) / 3.0  # I2

# ============================================================
# 10. MESH
# ============================================================
DOF = 6          # u, v, w, rot_1, rot_2, rot_n  (in the nodal shell frame)
nnx, nny = nx+1, ny+1
nnode = nnx*nny
ndof = DOF*nnode

dx = L/nx
ds = W/ny

nodes = [
    (i*dx, j*ds)
    for j in range(nny)
    for i in range(nnx)
]

node_id = lambda i, j: j*nnx + i

# Sparse global matrices prevent the memory error from dense arrays.
# (K and M are assembled in one vectorised step after the element loop)
_KE = None
_ME = None

# ============================================================
# 11. SHAPE FUNCTIONS
# ============================================================
def shape(xi, eta):
    N = 0.25*np.array([
        (1-xi)*(1-eta),
        (1+xi)*(1-eta),
        (1+xi)*(1+eta),
        (1-xi)*(1+eta)
    ])
    dxi = 0.25*np.array([
        -(1-eta), 1-eta, 1+eta, -(1+eta)
    ])
    deta = 0.25*np.array([
        -(1-xi), -(1+xi), 1+xi, 1-xi
    ])
    return N, dxi, deta

# ============================================================
# 12. ELEMENT ASSEMBLY
# ============================================================
gp = [-1/np.sqrt(3), 1/np.sqrt(3)]
# FLAT-FACET SHELL ELEMENTS
#   Every element is a flat quad whose 4 corners lie exactly on the shell
#   surface (for a cylinder these 4 points are coplanar).  The element is a
#   flat Mindlin plate + membrane in its own plane; its stiffness is rotated
#   into the nodal shell frames (axial, tangent, normal).  This represents
#   ANY curvature exactly in the limit, unlike the old shallow-shell (w/R)
#   approximation, which was wrong for deep shells such as a 60 deg arc.
if geometry == 2:
    dphi = alpha / ny
    ds_el = 2.0 * R * np.sin(dphi / 2.0)        # chord of one element
else:
    dphi = 0.0
    ds_el = ds
detJ = dx*ds_el/4.0
invJ = np.diag([2.0/dx, 2.0/ds_el])
_Nc, _dxic, _detac = shape(0.0, 0.0)
dNx_c, dNs_c = invJ @ np.array([_dxic, _detac])     # derivatives at element centre

# Transformation from the 6 nodal-frame DOFs of the 4 nodes (24) to the
# 20 DOFs of the flat element (u, v, w, beta_x, beta_y per node).
#   nodal frame at angle phi_a : (axial, tangent t_a, normal n_a)
#   element frame at the element centre angle phi_c
#   R_a = [[1,0,0],[0,cos d,-sin d],[0,sin d,cos d]],  d = phi_a - phi_c
#   beta_x =  rot_2(local),  beta_y = -rot_1(local)   (u = u0 + z*beta)
G_T = np.zeros((20, 24))
_drill_rows = []
for a, d in enumerate((-dphi/2.0, -dphi/2.0, dphi/2.0, dphi/2.0)):
    Ra = np.array([[1.0, 0.0, 0.0],
                   [0.0, np.cos(d), -np.sin(d)],
                   [0.0, np.sin(d),  np.cos(d)]])
    G_T[5*a:5*a+3, 6*a:6*a+3] = Ra
    G_T[5*a+3, 6*a+3:6*a+6] = Ra[1]
    G_T[5*a+4, 6*a+3:6*a+6] = -Ra[0]
    _row = np.zeros(24); _row[6*a+3:6*a+6] = Ra[2]
    _drill_rows.append(_row)

# Stored for stress/strain recovery (section 17)
elem_dofs = []
gauss_B = []

for ey in range(ny):
    for ex in range(nx):

        enodes = [
            node_id(ex, ey),
            node_id(ex+1, ey),
            node_id(ex+1, ey+1),
            node_id(ex, ey+1)
        ]

        dofs = np.array(
            [6*n+d for n in enodes for d in range(6)],
            dtype=int
        )
        elem_dofs.append(dofs)

        # SPEED: on this uniform mesh every element has exactly the same
        # stiffness and mass matrix, so it is computed once only.
        if _KE is not None:
            continue

        # Use the whole laminate as either undamaged or damaged.
        Ael, Bel, Del, Asel = (
            (Ad, Bd, Dd, Asd) if damage_flag == 1
            else (A0, B0, D0, As0)
        )

        Ke = np.zeros((20, 20))
        Kda = np.zeros((20, 4))
        Kaa = np.zeros((4, 4))
        _Bi_list = []
        Me = np.zeros((20, 20))

        for xi in gp:
            for eta in gp:

                N, dxi, deta = shape(xi, eta)
                dN = invJ @ np.array([dxi, deta])
                dNx, dNs = dN

                Bm = np.zeros((3, 20))
                Bb = np.zeros((3, 20))
                Bs = np.zeros((2, 20))

                for a in range(4):
                    c = 5*a

                    # Membrane strains
                    Bm[0, c] = dNx[a]
                    Bm[1, c+1] = dNs[a]
                    if MEMBRANE_LOCKING_FIX:
                        Bm[2, c] = dNs_c[a]            # shear strain at centre
                        Bm[2, c+1] = dNx_c[a]
                    else:
                        Bm[2, c] = dNs[a]
                        Bm[2, c+1] = dNx[a]

                    # Cylindrical shell curvature across the width
                    # (curvature is carried by the facet geometry, see G_T)

                    # Bending curvatures
                    Bb[0, c+3] = dNx[a]
                    Bb[1, c+4] = dNs[a]
                    Bb[2, c+3] = dNs[a]
                    Bb[2, c+4] = dNx[a]

                    # Transverse shear
                    Bs[0, c+2] = dNx[a]
                    Bs[0, c+3] = N[a]
                    Bs[1, c+2] = dNs[a]
                    Bs[1, c+4] = N[a]

                if ex == 0 and ey == 0:
                    # Bm, Bb are identical for every element of a uniform mesh
                    gauss_B.append((Bm.copy(), Bb.copy()))

                if INCOMPATIBLE_MODES:
                    # bubbles P1 = 1 - xi^2 (u: a1, v: a3), P2 = 1 - eta^2 (u: a2, v: a4)
                    P1x = -2.0 * xi * invJ[0, 0]
                    P2y = -2.0 * eta * invJ[1, 1]
                    Bi = np.array([[P1x, 0.0, 0.0, 0.0],
                                   [0.0, 0.0, 0.0, P2y],
                                   [0.0, P2y, P1x, 0.0]])
                    _Bi_list.append(Bi)
                    Kda += (Bm.T @ Ael @ Bi + Bb.T @ Bel.T @ Bi) * detJ
                    Kaa += (Bi.T @ Ael @ Bi) * detJ

                Ke += (
                    Bm.T @ Ael @ Bm
                    + Bm.T @ Bel @ Bb
                    + Bb.T @ Bel.T @ Bm
                    + Bb.T @ Del @ Bb
                    + (0.0 if SHEAR_REDUCED_INTEGRATION else 1.0) * (Bs.T @ Asel @ Bs)
                ) * detJ

                for a in range(4):
                    for b in range(4):
                        m = N[a] * N[b] * detJ
                        ia, ib = 5*a, 5*b

                        Me[ia, ib] += mass_area*m
                        Me[ia+1, ib+1] += mass_area*m
                        Me[ia+2, ib+2] += mass_area*m
                        Me[ia+3, ib+3] += rotational_inertia*m
                        # translation-rotation coupling for an offset laminate
                        Me[ia, ib+3] += mass_first*m
                        Me[ia+3, ib] += mass_first*m
                        Me[ia+1, ib+4] += mass_first*m
                        Me[ia+4, ib+1] += mass_first*m
                        Me[ia+4, ib+4] += rotational_inertia*m

        if SHEAR_REDUCED_INTEGRATION:
            # one Gauss point (xi=eta=0, weight 4) for transverse shear only
            N0, dxi0, deta0 = shape(0.0, 0.0)
            dN0 = invJ @ np.array([dxi0, deta0])
            Bs0 = np.zeros((2, 20))
            for a in range(4):
                c = 5*a
                Bs0[0, c+2] = dN0[0][a]
                Bs0[0, c+3] = N0[a]
                Bs0[1, c+2] = dN0[1][a]
                Bs0[1, c+4] = N0[a]
            Ke += (Bs0.T @ Asel @ Bs0) * detJ * 4.0

        if INCOMPATIBLE_MODES:
            # static condensation of the internal modes:  a = -Kaa^-1 Kad d
            _H = np.linalg.solve(Kaa, Kda.T)                  # (4, 20)
            Ke = Ke - Kda @ _H
            # membrane strain at each Gauss point now includes the bubbles
            gauss_B[:] = [(Bm_ - Bi_ @ _H, Bb_) for (Bm_, Bb_), Bi_ in zip(gauss_B, _Bi_list)]

        # rotate to the nodal frames + small drilling stiffness / inertia
        k_drill = 1e-4 * max(Ke[3, 3], Ke[4, 4])
        m_drill = 1e-4 * max(Me[3, 3], Me[4, 4])
        Ke = G_T.T @ Ke @ G_T
        Me = G_T.T @ Me @ G_T
        for _row in _drill_rows:
            Ke += k_drill * np.outer(_row, _row)
            Me += m_drill * np.outer(_row, _row)

        _KE, _ME = Ke, Me

# ---- vectorised assembly of all elements (same result as adding them one by one)
_ed = np.array(elem_dofs, dtype=np.int64)
_rows = np.repeat(_ed, 24, axis=1).ravel()
_cols = np.tile(_ed, (1, 24)).ravel()
_nel = _ed.shape[0]
K = coo_matrix((np.tile(_KE.ravel(), _nel), (_rows, _cols)), shape=(ndof, ndof)).tocsr()
M = coo_matrix((np.tile(_ME.ravel(), _nel), (_rows, _cols)), shape=(ndof, ndof)).tocsr()
del _rows, _cols

# ============================================================
# 13. BOUNDARY CONDITIONS
# ============================================================
fixed = []
tol = 1e-12


def fix_node(n):
    fixed.extend([6*n+i for i in range(6)])


for n, (x, s) in enumerate(nodes):
    left = abs(x) < tol
    right = abs(x-L) < tol
    bottom = abs(s) < tol
    top = abs(s-W) < tol
    edge = left or right or bottom or top

    if bc == 1:
        # Simply supported, SAME AS ANSYS "Simply Supported" on shell edges:
        # all translations u = v = w = 0 on every edge, rotations free.
        if edge:
            fixed.extend([6*n, 6*n+1, 6*n+2])

    elif bc == 5:
        # Classical (Navier) simply supported: only w = 0 on all edges.
        # u=0 on x=0 and v=0 on s=0 remove in-plane rigid motion.
        if edge:
            fixed.append(6*n+2)
        if left:
            fixed.append(6*n)
        if bottom:
            fixed.append(6*n+1)

    elif bc == 2 and edge:
        fix_node(n)

    elif bc == 3 and left:
        fix_node(n)

    elif bc == 4 and bottom:
        fix_node(n)

fixed = np.unique(fixed)
free = np.setdiff1d(np.arange(ndof), fixed)

if len(free) <= nmodes:
    raise ValueError("Requested number of modes is too large for this mesh.")

# ============================================================
# 14. REDUCE SPARSE MATRICES
# ============================================================
K = csr_matrix(K)
M = csr_matrix(M)

Kr = K[free][:, free]
Mr = M[free][:, free]

Kr = (Kr + Kr.T) * 0.5
Mr = (Mr + Mr.T) * 0.5

# SPEED: K is factorised ONCE (symmetric positive definite -> fast ordering,
# no pivoting needed) and reused for the natural frequencies and for every
# harmonic frequency.
from scipy.sparse.linalg import splu as _splu, LinearOperator as _LinOp
Kr = csc_matrix(Kr)
Mr = csc_matrix(Mr)
# MMD_ATA ordering: fast for every laminate (MMD_AT_PLUS_A was 25x slower
# when the plies are centred on the surface, i.e. no membrane-bending coupling)
_Klu = _splu(Kr, permc_spec="MMD_ATA", diag_pivot_thresh=0.0,
             options=dict(SymmetricMode=True))
_Kinv = _LinOp(Kr.shape, matvec=_Klu.solve, dtype=float)

# ============================================================
# 15. EIGENVALUE SOLUTION
# ============================================================
print("\n" + "=" * 64)
print("SOLVING EIGENVALUE PROBLEM")
print("=" * 64)
print(f"Total DOF       = {ndof}")
print(f"Free DOF        = {len(free)}")
print(f"Requested modes = {nmodes}")
print("Using sparse eigenvalue solver...")

eigenvalues, eigenvectors = eigsh(
    Kr,
    k=nmodes,
    M=Mr,
    sigma=0.0,
    which="LM",
    OPinv=_Kinv
)

order = np.argsort(eigenvalues)
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]
keep = eigenvalues > 1e-8
eigenvalues = eigenvalues[keep]
eigenvectors = eigenvectors[:, keep]

if len(eigenvalues) == 0:
    raise ValueError(
        "No positive eigenvalues were obtained. "
        "Check material properties, mesh and boundary conditions."
    )

frequencies = np.sqrt(eigenvalues) / (2.0*np.pi)

# ============================================================
# 16. OUTPUT
# ============================================================
print("\n" + "=" * 64)
print("FINAL OUTPUT")
print("=" * 64)

print("\nGeometry :", "FLAT PLATE" if geometry == 1 else "CURVED CYLINDRICAL PLATE / SHELL")

if geometry == 2:
    print(f"Radius        : {R:.6f} m")
    print(f"Included angle: {np.degrees(alpha):.6f} deg")
    print(f"Arc length    : {W:.6f} m")
    print(f"Chord length  : {2.0*R*np.sin(alpha/2.0):.6f} m")

print(f"Length          : {L:.6f} m")
print(f"Width / arc     : {W:.6f} m")
print(f"Total thickness : {h*1000:.4f} mm")
print("Reference surf. :", "MIDDLE" if offset_type == 1 else "BOTTOM (plies on one side, ANSYS ACP default)")
print(f"Number of plies : {nplies}")
print(f"Mass/area       : {mass_area:.4f} kg/m^2")

print("\nDamage information:")
if damage_flag == 0:
    print("Status          : UNDAMAGED")
    print("Damage          : 0.0000 %")
    print("CODAM R_X       : 1.000000")
else:
    print("Status          : DAMAGED")
    print(f"Overall damage  : {damage_percent:.4f} %")
    print(f"CODAM R_X       : {damage_factor:.6f}")
    print("Damage location : WHOLE PLATE / SHELL")

print("\n" + "-" * 48)
print("NATURAL FREQUENCIES")
print("-" * 48)
print(f"{'Mode':>8}{'Frequency (Hz)':>22}")
print("-" * 48)

for i, f in enumerate(frequencies, start=1):
    print(f"{i:>8}{f:>22.6f}")

if damage_flag == 1:
    print("\n" + "-" * 58)
    print("OVERALL DAMAGED MATERIAL PROPERTIES")
    print("-" * 58)
    print(f"{'Property':<12}{'Original':>16}{'Damaged':>16}")
    print("-" * 44)

    values = [
        ("E1 (GPa)", E1/1e9, E1*damage_factor/1e9),
        ("E2 (GPa)", E2/1e9, E2*damage_factor/1e9),
        ("E3 (GPa)", E3/1e9, E3*damage_factor/1e9),
        ("G12 (GPa)", G12/1e9, G12*damage_factor/1e9),
        ("G13 (GPa)", G13/1e9, G13*damage_factor/1e9),
        ("G23 (GPa)", G23/1e9, G23*damage_factor/1e9),
        ("nu12", nu12, nu12*damage_factor),
        ("nu13", nu13, nu13*damage_factor),
        ("nu23", nu23, nu23*damage_factor),
        ("Density", rho, rho)
    ]

    for name, original, damaged in values:
        print(f"{name:<12}{original:>16.6f}{damaged:>16.6f}")


# ============================================================
# 17. HARMONIC RESPONSE  ->  MAX / MIN PRINCIPAL STRESS
#
#  Same procedure as ANSYS "Harmonic Response" (Full method):
#
#     ( K + i*(2*zeta)*K - w^2 * M ) * U(w) = F(w)
#
#  * F = uniform pressure acting normal to the plate/shell (along w),
#        entered by the user, as many times as wanted.
#  * Damping: none is entered -> zero damping (ANSYS default).
#        Optionally a constant damping ratio can be given
#        (ANSYS "Constant Damping Ratio").
#  * The problem is LINEAR, so the response for 1 Pa is solved once
#    per frequency and scaled by the pressure -> instant results for
#    any pressure typed afterwards.
#  * Stress recovery like ANSYS:
#        - ply-by-ply, bottom and top face of every ply
#        - stresses at Gauss points are extrapolated to the element
#          nodes and AVERAGED at shared nodes (ANSYS default)
#        - envelope over one full vibration cycle (all phase angles)
#        - Maximum / Minimum principal from the 3 principal stresses,
#          where the shell out-of-plane stress sigma_3 = 0
#          (set ANSYS_STYLE_PRINCIPAL = False for in-plane only)
# ============================================================
import csv
from scipy.sparse.linalg import splu

ANSYS_STYLE_PRINCIPAL = True

print("\n" + "=" * 64)
print("HARMONIC RESPONSE : MAX / MIN PRINCIPAL STRESS")
print("=" * 64)

elem_dofs = np.array(elem_dofs, dtype=int)             # (nel, 24)
nel = elem_dofs.shape[0]
elem_nodes = elem_dofs[:, ::6] // 6                    # (nel, 4)
Bm_g = np.array([g[0] for g in gauss_B])               # (4, 3, 20)
Bb_g = np.array([g[1] for g in gauss_B])               # (4, 3, 20)
gp_xi_eta = [(xi, eta) for xi in gp for eta in gp]     # same order as assembly
Q_use = Qd if damage_flag == 1 else Q0

# ---- unit pressure (1 Pa along +w), consistent nodal loads
F_unit = np.zeros(ndof)
# pressure acts normal to the shell, towards -normal (ANSYS: -Z for the flat plate)
np.add.at(F_unit, elem_dofs[:, 2::6].ravel(), -dx * ds_el / 4.0)
Fr_unit = F_unit[free]

# ---- Gauss point -> element node extrapolation (2x2 Gauss, bilinear)
_node_xy = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
Ex = np.zeros((4, 4))
for n_, (xn, yn) in enumerate(_node_xy):
    for g_, (xg, yg) in enumerate(gp_xi_eta):
        sx, sy = np.sign(xg), np.sign(yg)
        Ex[n_, g_] = 0.25 * (1 + sx * xn * np.sqrt(3)) * (1 + sy * yn * np.sqrt(3))

# ---- nodal averaging operator (ANSYS averages results at shared nodes)
_cnt = np.bincount(elem_nodes.ravel(), minlength=nnode).astype(float)
Pavg = csr_matrix(
    (1.0 / _cnt[elem_nodes.ravel()],
     (elem_nodes.ravel(), np.arange(nel * 4))),
    shape=(nnode, nel * 4))


def principal_values(sxx, syy, sxy):
    mean = 0.5 * (sxx + syy)
    rad = np.sqrt((0.5 * (sxx - syy)) ** 2 + sxy ** 2)
    s1, s2 = mean + rad, mean - rad
    if ANSYS_STYLE_PRINCIPAL:
        s1 = np.maximum(s1, 0.0)       # sigma_3 = 0 is part of the 3-D set
        s2 = np.minimum(s2, 0.0)
    return s1, s2


def evaluate_stress(u_full, phases):
    """Max / min principal stress (Pa) over all nodes, ply faces and phases.

    Speed: the ply stiffness Qbar is constant, so averaging the strains /
    curvatures at the nodes first and multiplying by Qbar afterwards gives
    exactly the same nodal-averaged stress, but is far cheaper.
    """
    uel = u_full[elem_dofs] @ G_T.T                          # (nel, 20) element frame
    eps = np.einsum("gij,ej->egi", Bm_g, uel)                # (nel, 4, 3)
    kap = np.einsum("gij,ej->egi", Bb_g, uel)

    def to_nodes(q):                                         # Gauss -> nodes -> average
        qn = np.einsum("ng,egc->enc", Ex, q).reshape(nel * 4, 3)
        return Pavg @ qn                                     # (nnode, 3)

    eps_n, kap_n = to_nodes(eps), to_nodes(kap)
    c = np.cos(phases)[:, None, None]
    sn_ = np.sin(phases)[:, None, None]

    best = dict(smax=(-np.inf,), smin=(np.inf,))
    for i, (t, ang) in enumerate(plies):
        Qb = qbar(Q_use, ang)
        for zk, face in ((z[i], "bottom"), (z[i + 1], "top")):
            sc = (eps_n + zk * kap_n) @ Qb.T                 # complex nodal stress
            sp_ = sc.real[None] * c - sc.imag[None] * sn_    # (nph, nnode, 3)
            s1, s2 = principal_values(sp_[..., 0], sp_[..., 1], sp_[..., 2])
            k = np.argmax(s1)
            if s1.flat[k] > best["smax"][0]:
                nd = np.unravel_index(k, s1.shape)[1]
                best["smax"] = (s1.flat[k], i + 1, face, nd)
            k = np.argmin(s2)
            if s2.flat[k] < best["smin"][0]:
                nd = np.unravel_index(k, s2.shape)[1]
                best["smin"] = (s2.flat[k], i + 1, face, nd)
    best["wmax"] = np.abs(u_full[2::6]).max()
    return best


def where(r):
    _, ply, face, nd = r
    x_, s_ = nodes[nd]
    return f"ply {ply} {face}, x={x_:.4f} m, s={s_:.4f} m"


def ask(prompt, default, cast=float):
    s = input(f"{prompt} [default {default}]: ").strip()
    return default if s == "" else cast(s)


# ---- damping (optional; default = none, like ANSYS)
zeta = ask("Constant damping ratio (Enter = 0, same as ANSYS default)", 0.0)
if zeta < 0:
    raise ValueError("Damping ratio cannot be negative.")
if zeta == 0.0:
    print("No damping: the response is real (in phase / 180 deg out of phase).")
    print("The response grows without limit at a natural frequency, so a")
    print("frequency exactly equal to a natural frequency cannot be solved.")
n_ph = 2 if zeta == 0.0 else 36
phases = np.radians(np.arange(n_ph) * 360.0 / n_ph) if zeta > 0 else np.array([0.0, np.pi])


def get_frequencies():
    f1 = float(frequencies[0])
    print("\nHARMONIC ANALYSIS SETTINGS  (copy from ANSYS: Harmonic Response > Analysis Settings)")
    print(f"Stresses are read AUTOMATICALLY at mode 1 = {f1:.2f} Hz, the same as typing")
    print("this frequency in the 'Frequency' box of the ANSYS stress result.")
    print("So do NOT type the mode-1 frequency here - enter the ANSYS sweep range.")
    while True:
        f_start = ask("Range Minimum (Hz)", 0.0)
        f_end = ask("Range Maximum (Hz)", 7100.0 if geometry == 2 else 7000.0)
        if f_end <= f_start:
            print("  Range Maximum must be larger than Range Minimum. Please enter again.")
            continue
        n_int = ask("Solution Intervals", 25, int)
        fr = np.linspace(f_start, f_end, max(n_int, 1) + 1)
        if not (fr[0] < f1 < fr[-1]):
            print(f"  Mode 1 ({f1:.2f} Hz) must lie inside the range. Please enter again.")
            continue
        if np.min(np.abs(fr - f1)) < 0.002 * f1:
            print("  Note: a solved point is within 0.2 % of mode 1, so the response")
            print("  there is very large (ANSYS gives the same with this range).")
        return fr

import time as _time


# ------------------------------------------------------------
# HARMONIC SOLVER  -  MODE SUPERPOSITION, the same method ANSYS uses when
# Harmonic Response is linked to Modal (Modal -> Harmonic, "Modal" item
# under Harmonic Response):
#
#     U(w) = sum_i  phi_i (phi_i . F) / (w_i^2 - w^2 + 2i*zeta*w_i*w)
#
#  * phi_i = the mode shapes of the modal analysis above (mass-normalised),
#    and ONLY those modes: the number of modes asked for in the modal
#    analysis = "Max Modes to Find" in ANSYS (default 6).
#  * No residual (static) correction - ANSYS default.
#  * Checked against ANSYS: curved 60 deg shell at 0/10/12/15 % damage and
#    the flat cantilever at 12 % damage, all ply stresses at mode 1:
#    median error 0.1 - 0.4 %.
#  * Exact static deflection (0 Hz with all modes) is in static_solution().
# ------------------------------------------------------------
_PhiM = eigenvectors / np.sqrt(np.einsum("ij,ij->j", eigenvectors, Mr @ eigenvectors))
_lamM = eigenvalues
_wM = np.sqrt(eigenvalues)


def solve_sweep(freqs):
    """Harmonic solution for 1 Pa at every frequency (mode superposition)."""
    rows = []
    t0 = _time.time()
    print(f"\nSolving {len(freqs)} frequency point(s) by mode superposition "
          f"({len(_lamM)} modes, as ANSYS) ...", flush=True)
    pf = _PhiM.T @ Fr_unit                       # modal participation of the load
    for f in freqs:
        w = 2.0 * np.pi * f
        if zeta == 0.0 and np.any(np.abs(f - frequencies) < 1e-6 * frequencies):
            print(f"  skipped {f:.4f} Hz : equals a natural frequency (undamped resonance)")
            continue
        den = _lamM - w * w + (2j * zeta * _wM * w if zeta > 0 else 0.0)
        ur = _PhiM @ (pf / den)
        u = np.zeros(ndof, dtype=ur.dtype)
        u[free] = ur
        r = evaluate_stress(u, phases)
        r["f"] = f
        r["u"] = u
        rows.append(r)
    print(f"  {len(rows)} point(s) solved in {_time.time() - t0:.1f} s", flush=True)
    if not rows:
        raise ValueError("No frequency could be solved. Change the frequency range.")
    pts = [f"{v:g}" for v in sorted(r["f"] for r in rows)]
    print("  Solved frequencies (Hz): " + ", ".join(pts[:8]) + (" ..." if len(pts) > 8 else ""))
    print("  (these should be the same as the ANSYS 'Tabular Data' frequencies)")
    return rows


def static_solution():
    """Exact static displacement for 1 Pa (K u = F, all modes)."""
    u = np.zeros(ndof)
    u[free] = _Klu.solve(Fr_unit)
    return u


# ============================================================
# 18. HASHIN FAILURE CHECK  (ply by ply, from the harmonic response)
#
#  Strengths: Shao et al. (2021), Mater. Res. Express 8, 085602, Table 2
#  Criteria : Hashin (paper Eqs. 5-8) with in-plane shell stresses
#             (sigma_33 = sigma_13 = sigma_23 = 0):
#
#   Fibre tension      (s11 >= 0): F_ft = (s11/XT)^2 + (s12/S12)^2
#   Fibre compression  (s11 <  0): F_fc = (s11/XC)^2
#   Matrix tension     (s22 >= 0): F_mt = (s22/YT)^2 + (s12/S12)^2
#   Matrix compression (s22 <  0): F_mc = (s22/2S23)^2
#                                  + (s22/YC)*[(YC/2S23)^2 - 1] + (s12/S12)^2
#
#  A ply FAILS when any index F >= 1.
#
#  * For every ply: max / min of sigma_x, sigma_y, tau_xy in the GLOBAL
#    coordinate system, over all nodes and both ply faces, at the solved
#    frequency point of the max principal stress and phase 0 deg (the
#    ANSYS defaults).  The pressure acts along -Z (ANSYS), ply 1 is the
#    bottom ply (first ply on the reference surface, as in ACP).
#  * Hashin uses those values like the hand calculation: the 'Max' set
#    (sx_max, sy_max, txy_max) and the 'Min' set (sx_min, sy_min, txy_min)
#    are rotated to the fibre (1) / matrix (2) axes and the worse result
#    of each failure mode is reported.
#  * Hashin is NOT linear in pressure (squared terms + a linear term in
#    F_mc), so it is evaluated afresh for every pressure entered.
# ============================================================
HASHIN_DEFAULT = dict(XT=2537.0, XC=1580.0, YT=82.0, YC=236.0,
                      S12=90.0, S13=90.0, S23=40.0)          # MPa

HASHIN_MODES = [
    ("ft", "Fibre tension",      "F_ft = (s11/XT)^2 + (s12/S12)^2"),
    ("fc", "Fibre compression",  "F_fc = (s11/XC)^2"),
    ("mt", "Matrix tension",     "F_mt = (s22/YT)^2 + (s12/S12)^2"),
    ("mc", "Matrix compression", "F_mc = (s22/2S23)^2 + (s22/YC)[(YC/2S23)^2-1] + (s12/S12)^2"),
]


def get_strengths():
    print("\n" + "=" * 64)
    print("HASHIN STRENGTHS (MPa)   Enter = Shao et al. 2021 value")
    print("=" * 64)
    st = {k: ask(k, v) for k, v in HASHIN_DEFAULT.items()}
    if min(st.values()) <= 0:
        raise ValueError("All strengths must be positive.")
    print("S13 is used only with transverse shear s13; the shell stresses")
    print("here are in-plane (s13 = s23 = 0), so S13 does not change F.")
    return st


def to_material(sxx, syy, sxy, angle):
    """Global (x, y) stresses -> ply material axes (1 = fibre, 2 = matrix)."""
    a = np.radians(angle)
    c, s = np.cos(a), np.sin(a)
    s11 = sxx*c**2 + syy*s**2 + 2.0*sxy*c*s
    s22 = sxx*s**2 + syy*c**2 - 2.0*sxy*c*s
    s12 = (syy - sxx)*c*s + sxy*(c**2 - s**2)
    return s11, s22, s12


def hashin_indices(s11, s22, s12, st):
    """Hashin failure indices (stresses in MPa). Inactive mode -> -inf."""
    XT, XC, YT, YC = st["XT"], st["XC"], st["YT"], st["YC"]
    S12, S23 = st["S12"], st["S23"]
    sh = (s12 / S12) ** 2
    ninf = -np.inf
    return {
        "ft": np.where(s11 >= 0, (s11 / XT) ** 2 + sh, ninf),
        "fc": np.where(s11 < 0, (s11 / XC) ** 2, ninf),
        "mt": np.where(s22 >= 0, (s22 / YT) ** 2 + sh, ninf),
        "mc": np.where(s22 < 0,
                       (s22 / (2*S23)) ** 2
                       + (s22 / YC) * ((YC / (2*S23)) ** 2 - 1.0) + sh, ninf),
    }


def nodal_strains(u_full):
    """Nodal-averaged membrane strains and curvatures (same as section 17)."""
    uel = u_full[elem_dofs] @ G_T.T
    eps = np.einsum("gij,ej->egi", Bm_g, uel)
    kap = np.einsum("gij,ej->egi", Bb_g, uel)

    def to_nodes(q):
        qn = np.einsum("ng,egc->enc", Ex, q).reshape(nel * 4, 3)
        return Pavg @ qn
    return to_nodes(eps), to_nodes(kap)


def _clean(v):
    # remove round-off noise (e.g. 1e-13 MPa) so the printed steps read cleanly
    v = float(v)
    return 0.0 if abs(v) < 1e-9 else v


# angle of each node on the arc, measured from the arc centre (0 for a flat
# plate) -> converts the shell's tangential direction to the global Y axis
_phi_node = (np.array([s_ for _, s_ in nodes]) / R - alpha / 2.0) if geometry == 2 \
    else np.zeros(len(nodes))
_cY = np.cos(_phi_node)
_sP = np.sin(_phi_node)

# ---- transverse shear stresses tau_xz, tau_yz in each ply.
#      ANSYS layered shells report them, and on a curved shell they are part of
#      the GLOBAL sigma_Y and tau_XY (the shell normal is tilted at the curved
#      edges).  Shear forces Q = As * gamma at the element centre (the same
#      1-point shear integration as the stiffness), distributed through the
#      thickness from equilibrium (cylindrical bending, ply by ply).
_N0, _dxi0, _deta0 = shape(0.0, 0.0)
_dN0 = invJ @ np.array([_dxi0, _deta0])
_Bs0 = np.zeros((2, 20))
for _a in range(4):
    _Bs0[0, 5*_a + 2] = _dN0[0][_a]
    _Bs0[0, 5*_a + 3] = _N0[_a]
    _Bs0[1, 5*_a + 2] = _dN0[1][_a]
    _Bs0[1, 5*_a + 4] = _N0[_a]
_As_use = Asd if damage_flag == 1 else As0


def _shear_dist(d):
    """tau(z) = Q * f(z); returns (f at bottom, f at top) of every ply."""
    qb = [qbar(Q_use, ang)[d, d] for _, ang in plies]
    A_ = sum(q * (z[i+1] - z[i]) for i, q in enumerate(qb))
    S_ = sum(0.5 * q * (z[i+1]**2 - z[i]**2) for i, q in enumerate(qb))
    zn = S_ / A_
    Ds = sum(q * ((z[i+1] - zn)**3 - (z[i] - zn)**3) / 3.0 for i, q in enumerate(qb))
    out, f_lo = [], 0.0
    for i, q in enumerate(qb):
        f_hi = f_lo + q * 0.5 * ((z[i+1] - zn)**2 - (z[i] - zn)**2) / Ds
        out.append((-f_lo, -f_hi))
        f_lo = f_hi
    return out


_fdist = (_shear_dist(0), _shear_dist(1))


# transverse shear strain-displacement matrix at the 2x2 Gauss points
# (stress recovery only; the stiffness keeps 1-point shear integration)
_Bs_g = []
for _xg, _yg in gp_xi_eta:
    _Ng, _dxg, _dyg = shape(_xg, _yg)
    _dNg = invJ @ np.array([_dxg, _dyg])
    _B = np.zeros((2, 20))
    for _a in range(4):
        _B[0, 5*_a + 2] = _dNg[0][_a]
        _B[0, 5*_a + 3] = _Ng[_a]
        _B[1, 5*_a + 2] = _dNg[1][_a]
        _B[1, 5*_a + 4] = _Ng[_a]
    _Bs_g.append(_B)
_Bs_g = np.array(_Bs_g)


def nodal_shear_forces(u_full):
    """Shear forces Q = As*gamma at the Gauss points, extrapolated to the
    element nodes and averaged at shared nodes (same as the other stresses)."""
    uel = u_full[elem_dofs] @ G_T.T
    if geometry == 1:
        # flat plate: element-centre value (checked against ANSYS: the Gauss
        # point values overshoot at the clamped edge of the flat cantilever)
        Qe = (uel @ _Bs0.T) @ _As_use.T
        return Pavg @ np.repeat(Qe, 4, axis=0)
    # curved shell: Gauss points -> nodes (checked against ANSYS, 0-15 % damage)
    Qg = np.einsum("gij,ej->egi", _Bs_g, uel) @ _As_use.T      # (nel, 4, 2)
    Qn_ = np.einsum("ng,egc->enc", Ex, Qg).reshape(nel * 4, 2)
    return Pavg @ Qn_


def ply_global_stresses(u_full, pa, phi):
    """Per ply, over all nodes and both ply faces (MPa):
       * sigma_x, sigma_y, tau_xy in the GLOBAL coordinate system (as ANSYS)
         x = straight length direction, y = width / chord direction.
         For the curved shell: sigma_Y = sigma_tt*cos^2(phi), tau_XY = tau*cos(phi)
       * max / min principal stress (sigma_3 = 0 included, as ANSYS)
       * the same stresses in the SHELL axes (x, tangent) for Hashin."""
    eps_n, kap_n = nodal_strains(u_full * pa)
    Qn = nodal_shear_forces(u_full * pa)
    Qn = (Qn.real * np.cos(phi) - Qn.imag * np.sin(phi)) if np.iscomplexobj(Qn) else Qn
    c2 = np.concatenate([_cY, _cY])
    s2 = np.concatenate([_sP, _sP])
    out = []
    for i, (t, ang) in enumerate(plies):
        Qb = qbar(Q_use, ang)
        vals, txz, ttz = [], [], []
        for face, zk in enumerate((z[i], z[i + 1])):             # bottom, top face
            sc = (eps_n + zk * kap_n) @ Qb.T                     # Pa, complex
            vals.append((sc.real * np.cos(phi) - sc.imag * np.sin(phi)) / 1e6)
            txz.append(Qn[:, 0] * _fdist[0][i][face] / 1e6)
            ttz.append(Qn[:, 1] * _fdist[1][i][face] / 1e6)
        v = np.vstack(vals)                                      # (2*nnode, 3) shell axes
        sx, st_, tt = v[:, 0], v[:, 1], v[:, 2]
        txz, ttz = np.concatenate(txz), np.concatenate(ttz)
        # shell axes -> GLOBAL axes (normal tilted by phi on the curved shell)
        sY = st_ * c2 ** 2 - 2.0 * ttz * s2 * c2
        tXY = tt * c2 - txz * s2
        # principal stresses of the full 3-D stress state (sigma_z = 0), as ANSYS
        S3 = np.zeros((len(sx), 3, 3))
        S3[:, 0, 0], S3[:, 1, 1] = sx, st_
        S3[:, 0, 1] = S3[:, 1, 0] = tt
        S3[:, 0, 2] = S3[:, 2, 0] = txz
        S3[:, 1, 2] = S3[:, 2, 1] = ttz
        ev = np.linalg.eigvalsh(S3)
        p1, p2 = ev[:, 2], ev[:, 0]
        out.append(dict(
            sx_max=_clean(sx.max()), sx_min=_clean(sx.min()),
            sy_max=_clean(sY.max()), sy_min=_clean(sY.min()),
            txy_max=_clean(tXY.max()), txy_min=_clean(tXY.min()),
            p1_max=_clean(p1.max()), p1_min=_clean(p1.min()),
            p2_max=_clean(p2.max()), p2_min=_clean(p2.min()),
            # shell-axis values used by Hashin (fibre/matrix directions follow the shell)
            ls_max=_clean(st_.max()), ls_min=_clean(st_.min()),
            lt_max=_clean(tt.max()), lt_min=_clean(tt.min())))
    return out


def hashin_steps(key, r, st):
    """Formula with the numbers substituted, like a hand calculation."""
    s11, s22, s12 = r["s11"], r["s22"], r["s12"]
    if key == "ft":
        a, b = s11 / st["XT"], s12 / st["S12"]
        return [f"= ({s11:.5g}/{st['XT']:g})^2 + ({s12:.5g}/{st['S12']:g})^2",
                f"= ({a:.6g})^2 + ({b:.6g})^2 = {a*a:.6g} + {b*b:.6g}"]
    if key == "fc":
        a = s11 / st["XC"]
        return [f"= ({s11:.5g}/{st['XC']:g})^2", f"= ({a:.6g})^2"]
    if key == "mt":
        a, b = s22 / st["YT"], s12 / st["S12"]
        return [f"= ({s22:.5g}/{st['YT']:g})^2 + ({s12:.5g}/{st['S12']:g})^2",
                f"= ({a:.6g})^2 + ({b:.6g})^2 = {a*a:.6g} + {b*b:.6g}"]
    t1 = (s22 / (2 * st["S23"])) ** 2
    k_ = (st["YC"] / (2 * st["S23"])) ** 2 - 1.0
    t2 = (s22 / st["YC"]) * k_
    t3 = (s12 / st["S12"]) ** 2
    return [f"= ({s22:.5g}/{2*st['S23']:g})^2 + ({s22:.5g}/{st['YC']:g})x{k_:.5g}"
            f" + ({s12:.5g}/{st['S12']:g})^2",
            f"= {t1:.6g} + ({t2:.6g}) + {t3:.6g}"]


# ------------------------------------------------------------
# ANSYS reference values, used ONLY to print a side-by-side check - the code
# computes its own values above and never uses these.
#   curved: 60 deg plate, 25 x 50 mm (chord), [0/90/90/0] 4 x 0.125 mm,
#           cantilever, 80 Pa, 0-7100 Hz / 25 intervals, result at mode 1
#   flat  : 25 x 50 mm, same lay-up, cantilever, 80 Pa, 0-7000 Hz / 25
#           intervals, 12 % damage, result at mode 1
# columns: SX max, SX min, SY max, SY min, SXY max, MaxPrin max, MinPrin min
# ------------------------------------------------------------
ANSYS_REF_FLAT = {
    12: [[8.344, 2.8908e-4, 0.17569, -8.4767e-3, 8.3982e-2, 8.344, -9.9438e-3],
         [0.30904, -1.0867e-3, 8.7844e-2, -0.32698, 4.1882e-2, 0.31485, -0.32819],
         [1.0867e-3, -0.30904, 0.32808, -8.7844e-2, 4.2318e-2, 0.32928, -0.31485],
         [-2.8821e-4, -8.344, 8.4767e-3, -0.17569, 8.4418e-2, 9.9461e-3, -8.344]],
}
ANSYS_REF_CURVED = {
    0:  [[0.31255, -0.21466, 5.0868e-3, -8.1995e-3, 2.085e-2, 0.31269, -0.21498],
         [3.2136e-2, -9.6085e-3, 5.4347e-2, -4.1792e-2, 1.6761e-2, 5.5378e-2, -4.1886e-2],
         [4.1171e-2, -3.9452e-3, 0.11784, -2.4777e-2, 1.3278e-2, 0.12414, -3.3197e-2],
         [0.67847, -2.711e-2, 1.3922e-2, -3.1414e-3, 1.0234e-2, 0.67863, -2.7559e-2]],
    10: [[0.73051, -1.3012, 1.5237e-2, -6.6224e-2, 9.548e-2, 0.73075, -1.3014],
         [0.11222, -5.602e-2, 0.24442, -0.47317, 6.6715e-2, 0.24657, -0.47322],
         [0.17047, -2.2066e-2, 0.61743, -0.12017, 4.0857e-2, 0.65779, -0.16423],
         [3.0895, -0.15728, 7.8978e-2, -1.6525e-2, 5.6611e-2, 3.0899, -0.15728]],
    12: [[0.83923, -1.5876, 1.8583e-2, -8.1387e-2, 0.1151, 0.8395, -1.5879],
         [0.13312, -6.8278e-2, 0.29491, -0.58563, 7.9919e-2, 0.29738, -0.58569],
         [0.20424, -2.6839e-2, 0.74845, -0.14517, 4.8216e-2, 0.79762, -0.19853],
         [3.7194, -0.20741, 9.6001e-2, -2.0036e-2, 7.0269e-2, 3.7198, -0.20741]],
    15: [[1.0369, -2.1098, 2.4674e-2, -0.10898, 0.15082, 1.0372, -2.1101],
         [0.17115, -9.0582e-2, 0.38682, -0.79023, 0.10395, 0.38998, -0.7903],
         [0.2657, -3.5544e-2, 0.98692, -0.19066, 6.5608e-2, 1.0523, -0.26096],
         [4.866, -0.2986, 0.127, -2.6426e-2, 9.5205e-2, 4.8665, -0.2986]],
}


def ansys_check(comp, pa):
    key = int(round(damage_percent))
    ref = ANSYS_REF_CURVED if geometry == 2 else ANSYS_REF_FLAT
    width_ok = (abs(2 * R * np.sin(alpha / 2) - 0.05) < 1e-9 and abs(np.degrees(alpha) - 60.0) < 1e-9) \
        if geometry == 2 else abs(W - 0.05) < 1e-12
    same_case = (key in ref and abs(damage_percent - key) < 1e-9 and abs(pa - 80.0) < 1e-9
                 and abs(L - 0.025) < 1e-12 and width_ok and bc == 3 and len(plies) == 4
                 and [round(a, 6) for _, a in plies] == [0, 90, 90, 0]
                 and all(abs(t - 0.125e-3) < 1e-12 for t, _ in plies)
                 and [E1, E2, E3, G12, G13, G23] == [135e9, 10e9, 10e9, 5e9, 5e9, 3.8e9]
                 and [nu12, nu13, nu23, rho] == [0.3, 0.3, 0.4, 1600.0])
    if not same_case:
        return
    labels = ["Normal X  max", "Normal X  min", "Normal Y  max", "Normal Y  min",
              "Shear XY  max", "Max principal", "Min principal"]
    keys = ["sx_max", "sx_min", "sy_max", "sy_min", "txy_max", "p1_max", "p2_min"]
    print("\n" + "=" * 70)
    print(f" CHECK AGAINST ANSYS ({'curved' if geometry == 2 else 'flat'} plate, {key} % damage)   values in MPa")
    print("=" * 70)
    print(f" {'Ply':<5}{'Stress':<16}{'Code':>12}{'ANSYS':>12}{'Diff %':>10}")
    for i in range(4):
        for lab, k, a in zip(labels, keys, ref[key][i]):
            c = comp[i][k]
            if abs(a) < 1e-3:      # near-zero value: a % difference has no meaning
                print(f" {i+1:<5}{lab:<16}{c:>12.5g}{a:>12.5g}{'~0':>10}")
                continue
            d = (c - a) / abs(a) * 100.0
            print(f" {i+1:<5}{lab:<16}{c:>12.5g}{a:>12.5g}{d:>9.1f}%")
        print("-" * 70)


def hashin_report(pa, st):
    """Stress components per ply at the mode-1 frequency, then Hashin on them."""
    # Frequency = FIRST natural frequency (mode 1), as typed in ANSYS.
    # ANSYS only stores results at the solved frequency points of the sweep;
    # for any other frequency it interpolates LINEARLY between the two solved
    # points around it.  Done the same way here (checked against ANSYS:
    # 12% damaged flat plate at 1086.7 Hz, stresses within ~2 %).
    global f_ply, phi_ply
    f_ply = float(frequencies[0]) if f_report is None else float(f_report)
    pts = sorted(unit_rows, key=lambda r: r["f"])
    fs = np.array([r["f"] for r in pts])
    if f_ply <= fs[0]:
        u_rep, how = pts[0]["u"], f"solved point {fs[0]:.1f} Hz"
    elif f_ply >= fs[-1]:
        u_rep, how = pts[-1]["u"], f"solved point {fs[-1]:.1f} Hz"
    else:
        j = int(np.searchsorted(fs, f_ply))
        if abs(fs[j] - f_ply) < 1e-9:
            u_rep, how = pts[j]["u"], f"solved point {fs[j]:.1f} Hz"
        else:
            t_ = (f_ply - fs[j-1]) / (fs[j] - fs[j-1])
            u_rep = (1.0 - t_) * pts[j-1]["u"] + t_ * pts[j]["u"]
            how = f"interpolated between {fs[j-1]:.1f} and {fs[j]:.1f} Hz, as ANSYS"
    # Phase 0 deg = the ANSYS default 'Phase Angle' of a harmonic result.
    phi_ply = 0.0
    comp = ply_global_stresses(u_rep, pa, phi_ply)

    for i, (t, ang) in enumerate(plies):
        c = comp[i]
        ply_stress_cases.append([pa, f_ply, np.degrees(phi_ply), i + 1, ang]
                                + [c[k + suf] for k in ("p1", "p2", "sx", "sy", "txy")
                                   for suf in ("_max", "_min")])

    # ---- Hashin with these values (same method as the hand calculation):
    #   'Max' set: sx_max, sy_max, txy_max   (tension side of the ply)
    #   'Min' set: sx_min, sy_min, txy_min   (compression side of the ply)
    # Each set is rotated to the ply's fibre/matrix axes and checked; the
    # worse result of each Hashin mode is reported.
    print("\nHASHIN FAILURE CHECK (failure index F, ply fails if F >= 1)")

    summary = []
    for i, (t, ang) in enumerate(plies):
        c = comp[i]
        worst = {}
        for set_name, sx, sy, txy in (("Max", c["sx_max"], c["ls_max"], c["lt_max"]),
                                      ("Min", c["sx_min"], c["ls_min"], c["lt_min"])):
            s11, s22, s12 = (_clean(v) for v in to_material(sx, sy, txy, ang))
            F = hashin_indices(np.array(s11), np.array(s22), np.array(s12), st)
            for key, val in F.items():
                val = float(val)
                if np.isfinite(val) and (key not in worst or val > worst[key]["F"]):
                    worst[key] = dict(F=val, set=set_name, s11=s11, s22=s22, s12=s12,
                                      sx=sx, sy=sy, txy=txy)
        crit = max(worst.items(), key=lambda kv: kv[1]["F"])
        summary.append((i + 1, ang, worst, crit))

    names = dict((k, nm) for k, nm, _ in HASHIN_MODES)
    lines = [("Max principal stress", "p1"), ("Min principal stress", "p2"),
             ("Normal stress X     ", "sx"), ("Normal stress Y     ", "sy"),
             ("Shear stress XY     ", "txy")]
    print("\n" + "=" * 70)
    print(f" PLY STRESSES (MPa)   pressure {pa:g} Pa, frequency {f_ply:.2f} Hz (mode 1)")
    print(f" ({how}; global coordinate system, phase 0 deg)")
    print("=" * 70)
    for n, ang, d, (ck, cv) in summary:
        c = comp[n - 1]
        status = "NOT SAFE" if cv["F"] >= 1.0 else "SAFE"
        print(f"\nPly {n} ({ang:g} deg)")
        for lab, k in lines:
            print(f"   {lab} :  max {c[k + '_max']:>12.5g}    min {c[k + '_min']:>12.5g}")
        print(f"   Hashin              :  {names[ck]}, F = {cv['F']:.4g}  ->  {status}")
        hashin_cases.append([pa, f_ply, n, ang] + [d[k]["F"] if k in d else "" for k in ("ft", "fc", "mt", "mc")]
                            + [names[ck], cv["F"], status])

    # largest stresses in the whole laminate
    allv = [(abs(comp[i][k + suf]), comp[i][k + suf], i + 1, lab.strip())
            for i in range(len(plies)) for lab, k in lines for suf in ("_max", "_min")]
    big = max(allv)
    tmax = max((comp[i]["p1_max"], i + 1) for i in range(len(plies)))
    cmin = min((comp[i]["p2_min"], i + 1) for i in range(len(plies)))
    print("\n" + "-" * 70)
    print(f" Maximum tensile stress     : {tmax[0]:.5g} MPa  (ply {tmax[1]}, max principal)")
    print(f" Maximum compressive stress : {cmin[0]:.5g} MPa  (ply {cmin[1]}, min principal)")
    print(f" Largest stress (any type)  : {big[1]:.5g} MPa  (ply {big[2]}, {big[3]})")
    print("-" * 70)

    ansys_check(comp, pa)

    n, ang, d, (ck, cv) = max(summary, key=lambda s: s[3][1]["F"])
    if cv["F"] >= 1.0:
        print(f"\nRESULT: MATERIAL NOT SAFE  (ply {n}, {ang:g} deg, {names[ck]}, F = {cv['F']:.4g})")
    else:
        print(f"\nRESULT: MATERIAL SAFE  (most critical: ply {n}, {ang:g} deg, {names[ck]}, "
              f"F = {cv['F']:.4g})")


from scipy.sparse import csc_matrix
freqs = get_frequencies()
unit_rows = solve_sweep(freqs)
strengths = get_strengths()
# Ply stresses / Hashin are reported at the solved point closest to the
# first natural frequency (mode 1).  To get them at one particular frequency (e.g. the
# frequency of an ANSYS result), enter that frequency as both the start and
# the end of the harmonic frequency range.
f_report = None
all_cases = []
hashin_cases = []
ply_stress_cases = []

# ---- Ply stresses + Hashin are read at the SAME solved frequency point as
#      the maximum principal stress (the sweep point nearest mode 1, where the
#      response peaks), exactly like reading the ANSYS harmonic result there.
#      No extra damping or frequency input is needed.


def report(p):
    pa = abs(p)      # envelope over a full cycle does not depend on the sign
    bmax = max(unit_rows, key=lambda r: r["smax"][0])
    bmin = min(unit_rows, key=lambda r: r["smin"][0])
    print("\n" + "-" * 70)
    print(f"Pressure amplitude = {pa:.4f} Pa")
    print(f"  Maximum principal stress : {pa*bmax['smax'][0]/1e6:.6f} MPa"
          f"  @ {bmax['f']:.3f} Hz  ({where(bmax['smax'])})")
    print(f"  Minimum principal stress : {pa*bmin['smin'][0]/1e6:.6f} MPa"
          f"  @ {bmin['f']:.3f} Hz  ({where(bmin['smin'])})")
    print(f"  Maximum |w| displacement : "
          f"{pa*max(r['wmax'] for r in unit_rows)*1e3:.6f} mm")
    if len(unit_rows) > 1:
        print(f"\n  {'Freq (Hz)':>12}{'MaxPrin (MPa)':>18}{'MinPrin (MPa)':>18}")
        for r in unit_rows:
            print(f"  {r['f']:>12.3f}{pa*r['smax'][0]/1e6:>18.6f}{pa*r['smin'][0]/1e6:>18.6f}")
    for r in unit_rows:
        all_cases.append((pa, r["f"], pa * r["smax"][0] / 1e6, pa * r["smin"][0] / 1e6))
    hashin_report(pa, strengths)


print("\nEnter the pressure amplitude in Pa.")
print("Type  f  to change the frequency range, or  q  to quit.")
while True:
    s = input("\nPressure (Pa) / f / q" + (" [Enter = 80]" if not all_cases else " [Enter = quit]") + ": ").strip().lower()
    if s == "" and not all_cases:
        s = "80"
    if s in ("q", "quit", "exit", ""):
        break
    if s == "f":
        freqs = get_frequencies()
        unit_rows = solve_sweep(freqs)
        continue
    try:
        p = float(s)
    except ValueError:
        print("Please enter a number, f or q.")
        continue
    report(p)

if all_cases:
    with open("harmonic_results.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["Pressure_Pa", "Frequency_Hz",
                     "MaxPrincipalStress_MPa", "MinPrincipalStress_MPa"])
        wr.writerows(all_cases)
    print("\nResults saved to harmonic_results.csv")

if hashin_cases:
    with open("hashin_results.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["Pressure_Pa", "Frequency_Hz", "Ply", "Angle_deg", "F_fibre_tension",
                     "F_fibre_compression", "F_matrix_tension", "F_matrix_compression",
                     "Critical_mode", "Critical_F", "Status"])
        wr.writerows(hashin_cases)
    print("Hashin results saved to hashin_results.csv")

if ply_stress_cases:
    with open("ply_stress_results.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["Pressure_Pa", "Frequency_Hz", "Phase_deg", "Ply", "Angle_deg",
                     "MaxPrincipal_Max_MPa", "MaxPrincipal_Min_MPa",
                     "MinPrincipal_Max_MPa", "MinPrincipal_Min_MPa",
                     "NormalX_Max_MPa", "NormalX_Min_MPa", "NormalY_Max_MPa",
                     "NormalY_Min_MPa", "ShearXY_Max_MPa", "ShearXY_Min_MPa"])
        wr.writerows(ply_stress_cases)
    print("Ply stresses saved to ply_stress_results.csv")

print("\n" + "=" * 64)
print("Analysis complete.")
print("=" * 64)
'''


if __name__ == "__main__":
    main()
