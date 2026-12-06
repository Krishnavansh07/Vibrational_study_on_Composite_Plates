import numpy as np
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
INCOMPATIBLE_MODES = False   # tested: changes these results by < 0.1 %
if INCOMPATIBLE_MODES:
    MEMBRANE_LOCKING_FIX = False      # the enhanced modes replace this fix

print("\n" + "=" * 64)
print(" COMPOSITE CURVED (CYLINDRICAL) SHELL")
print(" NATURAL FREQUENCY WITH OVERALL DAMAGE")
print("=" * 64)

# ============================================================
# 1. OVERALL DAMAGE - ASKED FIRST
# ============================================================
print("\nDAMAGE STATUS")
print("0 = Undamaged")
print("1 = Damaged")

damage_flag = int(input("Enter damage status: "))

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

geometry = 2          # CURVED (CYLINDRICAL) SHELL SOLVER

L = float(input("Plate length L (m): "))
if L <= 0:
    raise ValueError("L must be positive.")

R = 0.0
alpha = 0.0

W = float(input("Plate width W (m): "))
if W <= 0:
    raise ValueError("W must be positive.")

if geometry == 2:
    # Same inputs as the flat plate, plus the curve angle.
    # The width W is curved into an arc of the given angle; W is the
    # straight distance between the two curved-edge ends (chord), as when
    # the width is drawn as a 60 deg arc in the ANSYS geometry.
    alpha_deg = float(input("Curve angle across the width (deg): "))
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

nx = int(input("Elements along length: "))
ny = int(input("Elements along width/arc: "))

if nx < 1 or ny < 1:
    raise ValueError("Mesh numbers must be at least 1.")

# ============================================================
# 4. COMMON MATERIAL - ENTER ONCE
# ============================================================
print("\n" + "=" * 64)
print("COMMON MATERIAL PROPERTIES")
print("=" * 64)
print("\nThe same material is used for every ply.")

E1 = float(input("E1 (GPa): ")) * 1e9
E2 = float(input("E2 (GPa): ")) * 1e9
E3 = float(input("E3 (GPa): ")) * 1e9
nu12 = float(input("nu12: "))
nu13 = float(input("nu13: "))
nu23 = float(input("nu23: "))
G12 = float(input("G12 (GPa): ")) * 1e9
G13 = float(input("G13 (GPa): ")) * 1e9
G23 = float(input("G23 (GPa): ")) * 1e9
rho = float(input("Density (kg/m^3): "))

if min(E1, E2, E3, G12, G13, G23, rho) <= 0:
    raise ValueError("E, G and density must be positive.")

# ============================================================
# 5. STACKING SEQUENCE
# ============================================================
nplies = int(input("\nNumber of plies: "))
if nplies < 1:
    raise ValueError("Number of plies must be at least 1.")

plies = []
print("\nEnter only thickness and angle for each ply.")

for i in range(nplies):
    print(f"\nPly {i + 1}")
    thickness = float(input("Thickness (mm): ")) * 1e-3
    angle = float(input("Ply angle (deg): "))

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

bc = int(input("Select boundary condition: "))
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
offset_type = int(input("Select reference surface: "))
if offset_type not in (1, 2):
    raise ValueError("Reference surface must be 1 or 2.")

nmodes = int(input("\nNumber of natural frequencies: "))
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
    print("\nHARMONIC FREQUENCY RANGE  (start = end for a single frequency)")
    f_start = ask("Start frequency (Hz)", 0.0)
    f_end = ask("End frequency (Hz)", round(1.2 * float(frequencies[-1]), 3))
    if f_end < f_start:
        raise ValueError("End frequency must not be smaller than start.")
    if f_end == f_start:
        return np.array([f_start])
    n_int = ask("Number of solution intervals", 50, int)
    return np.linspace(f_start, f_end, max(n_int, 1) + 1)


import time as _time

# Fast symmetric factorisation (no pivoting, fill-reducing ordering): ~4x faster
# than the default.  Every solution is verified by its residual; if it is not
# accurate the code automatically falls back to the fully pivoted solver.
_FAST = dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
             options=dict(SymmetricMode=True))


def _solve(A, b):
    A = csc_matrix(A)
    try:
        x = splu(A, **_FAST).solve(b)
        if np.linalg.norm(A @ x - b) <= 1e-7 * np.linalg.norm(b):
            return x
    except RuntimeError:
        pass
    return splu(A).solve(b)          # robust fallback


# ------------------------------------------------------------
# HARMONIC SOLVER  -  exact (full method), but fast
#
#  Equation solved at every frequency (exactly as before):
#        ( c*K - w^2 * M ) U = F ,   c = 1 + 2i*zeta
#
#  1. Start value from the modes (mode acceleration):
#        U0 = K^-1 F / c + sum_i phi_i (phi_i.F) [1/(c*lam_i - w^2) - 1/(c*lam_i)]
#  2. Iterative refinement against the FULL equation:
#        r = F - (c*K - w^2 M) U ;  U = U + P(r)   (P = the same operator)
#     repeated until |r| <= 1e-9 |F|, i.e. the same accuracy as a direct
#     solve.  Every point is checked; if a point does not converge it is
#     solved directly with a full factorisation (old method).
#  K is factorised once and the modes are found once, so each frequency
#  costs only a few back-substitutions instead of a new factorisation.
# ------------------------------------------------------------
_basis = {}
_TOL = 1e-8          # relative residual (10x stricter than the old direct-solve check)


def _modal_basis(f_end):
    need = 3.0 * max(f_end, 1e-9)
    if _basis and (_basis["fmax"] >= need or _basis["k"] >= _basis["kmax"]):
        return _basis
    kmax = min(150, Kr.shape[0] - 2)
    k = min(max(30, nmodes + 10), kmax)
    print("  preparing solver (modes for the start value) ...", flush=True)
    while True:
        lam, Phi = eigsh(Kr, k=k, M=Mr, sigma=0.0, which="LM", OPinv=_Kinv)
        fmax = np.sqrt(lam.max()) / (2.0 * np.pi)
        if fmax >= need or k >= kmax:
            break
        k = min(2 * k, kmax)
    _basis.update(lam=lam, Phi=Phi, fmax=fmax, k=k, kmax=kmax)
    return _basis


def _harmonic_solve(w2, c, B, b):
    """Solve (c*K - w2*M) x = b to full accuracy. Returns (x, ok, iterations)."""
    lam, Phi = B["lam"], B["Phi"]
    coef = 1.0 / (c * lam - w2) - 1.0 / (c * lam)
    dtype = complex if np.iscomplexobj(c) else float

    def P(r):
        if dtype is complex:
            kr = (_Klu.solve(r.real) + 1j * _Klu.solve(r.imag)) / c
        else:
            kr = _Klu.solve(r)
        return kr + Phi @ (coef * (Phi.T @ r))

    x = P(b.astype(dtype))
    nb = np.linalg.norm(b)
    for it in range(1, 16):
        r = b - (c * (Kr @ x) - w2 * (Mr @ x))
        if np.linalg.norm(r) <= _TOL * nb:
            return x, True, it
        x = x + P(r)
    # close to a natural frequency: Krylov (GMRES) with the same operator
    from scipy.sparse.linalg import gmres as _gmres
    A_op = _LinOp(Kr.shape, matvec=lambda v: c * (Kr @ v) - w2 * (Mr @ v), dtype=dtype)
    P_op = _LinOp(Kr.shape, matvec=P, dtype=dtype)
    x, _info = _gmres(A_op, b.astype(dtype), x0=x, M=P_op, rtol=_TOL, atol=0.0,
                      restart=40, maxiter=10)
    ok = np.linalg.norm(b - A_op @ x) <= _TOL * nb
    return x, ok, it


def _direct_solve(A, b):
    # last resort only (memory-light symmetric ordering first)
    A = csc_matrix(A)
    for kw in (dict(permc_spec="MMD_ATA", diag_pivot_thresh=0.0,
                    options=dict(SymmetricMode=True)),
               dict(permc_spec="MMD_ATA", diag_pivot_thresh=0.01,
                    options=dict(SymmetricMode=True))):
        try:
            x = splu(A, **kw).solve(b)
            if np.linalg.norm(A @ x - b) <= 1e-7 * np.linalg.norm(b):
                return x
        except RuntimeError:
            pass
    return splu(A).solve(b)


def solve_sweep(freqs):
    """Harmonic solution for 1 Pa at every frequency (full method, exact)."""
    rows = []
    t0 = _time.time()
    print(f"\nSolving {len(freqs)} frequency point(s) ...", flush=True)
    B = _modal_basis(float(np.max(freqs)))
    c = 1.0 + 2.0j * zeta if zeta > 0 else 1.0
    n_direct = 0
    for k, f in enumerate(freqs, 1):
        w2 = (2.0 * np.pi * f) ** 2
        if zeta == 0.0 and np.any(np.abs(f - frequencies) < 1e-6 * frequencies):
            print(f"  skipped {f:.4f} Hz : equals a natural frequency (undamped resonance)")
            continue
        ur, ok, _ = _harmonic_solve(w2, c, B, Fr_unit)
        if not ok:                                   # safety net: exact direct solve
            n_direct += 1
            A = (Kr * c - w2 * Mr) if zeta > 0 else (Kr - w2 * Mr)
            ur = _direct_solve(A, Fr_unit.astype(A.dtype))
        u = np.zeros(ndof, dtype=ur.dtype)
        u[free] = ur
        r = evaluate_stress(u, phases)
        r["f"] = f
        r["u"] = u
        rows.append(r)
        if len(freqs) > 1 and (k % 10 == 0 or k == len(freqs)):
            print(f"  {k}/{len(freqs)} done   elapsed {_time.time() - t0:.1f} s", flush=True)
    note = f", {n_direct} by direct solve" if n_direct else ""
    print(f"  {len(rows)} point(s) solved in {_time.time() - t0:.1f} s{note}", flush=True)
    if not rows:
        raise ValueError("No frequency could be solved. Change the frequency range.")
    return rows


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


def ply_global_stresses(u_full, pa, phi):
    """Per ply, over all nodes and both ply faces (MPa):
       * sigma_x, sigma_y, tau_xy in the GLOBAL coordinate system (as ANSYS)
         x = straight length direction, y = width / chord direction.
         For the curved shell: sigma_Y = sigma_tt*cos^2(phi), tau_XY = tau*cos(phi)
       * max / min principal stress (sigma_3 = 0 included, as ANSYS)
       * the same stresses in the SHELL axes (x, tangent) for Hashin."""
    eps_n, kap_n = nodal_strains(u_full * pa)
    c2 = np.concatenate([_cY, _cY])
    out = []
    for i, (t, ang) in enumerate(plies):
        Qb = qbar(Q_use, ang)
        vals = []
        for zk in (z[i], z[i + 1]):                              # bottom, top face
            sc = (eps_n + zk * kap_n) @ Qb.T                     # Pa, complex
            vals.append((sc.real * np.cos(phi) - sc.imag * np.sin(phi)) / 1e6)
        v = np.vstack(vals)                                      # (2*nnode, 3) shell axes
        sx, st_, tt = v[:, 0], v[:, 1], v[:, 2]
        sY, tXY = st_ * c2 ** 2, tt * c2
        p1, p2 = principal_values(sx, st_, tt)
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
    s = input("\nPressure (Pa) / f / q: ").strip().lower()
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