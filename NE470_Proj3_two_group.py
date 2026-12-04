"""
NE 470 Project #3

Two-speed (fast + thermal), 1-D diffusion in a multiplying medium, solved by
finite differences. Handles any number of regions (core, reflector, fuel,
rod, water), each with its own two-group properties.

  Fast:     -D1 * ∇²Φ1 + Σ_R1 * Φ1 = (1/k) * [ νΣf1 * Φ1 + νΣf2 * Φ2 ]
  Thermal:  -D2 * ∇²Φ2 + Σ_a2 * Φ2 = Σ_s12 * Φ1

  ∇²Φ = (1/r^n) d/dr ( r^n dΦ/dr )
    n = 0 slab
    n = 1 cylinder
    n = 2 sphere

  Σ_R1  = fast removal (fast absorption + fast-to-thermal downscatter)
  Σ_s12 = downscatter, fast group -> thermal group
 
What the program does, in order:
  Part A (Steps 1-8):  bare homogeneous core (typical PWR). k-eff, flux,
                        analytical and numerical critical radius.
  Part B (Step 9-10):  same core at the bare critical radius with a water
                        reflector added on top, then the reflector savings,
                        the optimal reflector thickness, and fluxes
                        normalized to 3400 MWth.
  Part C (Steps 11-12): Group 2 heterogeneous core, cylindrical,
                        Rod / Fuel 1 / Water / Fuel 2 / Water, 100 MWth.

Inputs you can change: everything in Step 0.

"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eig, lu_factor, lu_solve
from scipy.special import jn_zeros


# =============================================================================
# STEP 0. INPUTS
# =============================================================================
N = 16      # number of nodes for the bare core, including the center node and the edge node
R = 100     # outer (extrapolated) radius of the bare core, cm
n = 1       # geometry: 0 = slab, 1 = cylinder, 2 = sphere (Project 3 is cylindrical, n = 1)

# -----------------------------------------------------------------------------
# Two-group material properties, from Table 7-2 / Table 1 in the Project 3 prompt.
# Every material is a dictionary with the same keys so any region can use any material.
# -----------------------------------------------------------------------------
# Σf is not given for Fuel 1 and Fuel 2, only νΣf. Σf is only needed to turn
# fission rate into power, so it is estimated as Σf = νΣf / ν.
nu_fuel1 = 2.43   # ASSUMED neutrons per fission, uranium fuel
nu_fuel2 = 2.88   # ASSUMED neutrons per fission, MOX (mostly Pu-239 fission)

PWR = dict(name="Typical PWR",
           D1=1.2627, D2=0.3543,
           Sigma_R1=0.02619,      # = Σa1 + Σs12 = 0.01207 + 0.01412
           Sigma_s12=0.01412,
           Sigma_a2=0.1210,
           nuSigma_f1=0.008476, nuSigma_f2=0.18514,
           Sigma_f1=0.003320, Sigma_f2=0.07537)

WATER = dict(name="Water",
             D1=1.13, D2=0.16,
             Sigma_R1=0.0494,     # table gives ΣR1 = Σ12 = 0.0494 (Σa1 = 0.0004 is inside it)
             Sigma_s12=0.0494,
             Sigma_a2=0.0197,
             nuSigma_f1=0.0, nuSigma_f2=0.0,
             Sigma_f1=0.0, Sigma_f2=0.0)

FUEL1 = dict(name="Fuel 1 (10 w/o U)",
             D1=1.4899, D2=0.323,
             Sigma_R1=0.029,
             Sigma_s12=0.0178,
             Sigma_a2=0.129,
             nuSigma_f1=0.0127, nuSigma_f2=0.220,
             Sigma_f1=0.0127 / nu_fuel1, Sigma_f2=0.220 / nu_fuel1)

FUEL2 = dict(name="Fuel 2 (MOX)",
             D1=1.468, D2=0.296,
             Sigma_R1=0.0285,
             Sigma_s12=0.0178,
             Sigma_a2=0.1637,
             nuSigma_f1=0.00930, nuSigma_f2=0.261,
             Sigma_f1=0.00930 / nu_fuel2, Sigma_f2=0.261 / nu_fuel2)

# !!! PLACEHOLDER: the prompt does not give properties for "Rod". These are a
# strong thermal absorber in water (control rod) as a stand-in.
# REPLACE with the real rod data before reporting Group 2 results.
ROD = dict(name="Rod (PLACEHOLDER)",
           D1=1.13, D2=0.16,
           Sigma_R1=0.060,
           Sigma_s12=0.040,
           Sigma_a2=0.500,
           nuSigma_f1=0.0, nuSigma_f2=0.0,
           Sigma_f1=0.0, Sigma_f2=0.0)

# Shorthand for the bare-core material (used in the printouts and analytical checks)
core = PWR
D1, D2 = core["D1"], core["D2"]
Sigma_R1, Sigma_s12, Sigma_a2 = core["Sigma_R1"], core["Sigma_s12"], core["Sigma_a2"]
nuSigma_f1, nuSigma_f2 = core["nuSigma_f1"], core["nuSigma_f2"]

# -----------------------------------------------------------------------------
# Reflector settings (Part B)
# -----------------------------------------------------------------------------
reflector_thickness = 20.0                     # water added on top of the bare critical core, cm
reflector_sweep = np.arange(0.0, 42.5, 2.5)    # reflector thicknesses tried for the savings curve, cm
core_segments = 40                             # node spacings across the core in Parts B and C
reflector_spacing = 0.5                        # node spacing in water, cm (water L2 ≈ 2.8 cm, so keep it small)

# -----------------------------------------------------------------------------
# Power normalization
# -----------------------------------------------------------------------------
P_base = 3400.0e6         # base homogeneous core thermal power, W
P_group2 = 100.0e6        # Group 2 thermal power, W
H = 366.0                 # ASSUMED active core height, cm (typical PWR); a 1-D cylinder needs one
E_fission = 200.0 * 1.602e-13   # recoverable energy per fission, J (200 MeV)

# -----------------------------------------------------------------------------
# Group 2 heterogeneous layout (Part C), cylindrical, from the center out.
# Fuel 1 and Fuel 2 widths are found by a criticality search (Step 11),
# so the 'None' entries are filled in later.
# -----------------------------------------------------------------------------
group2_materials = [ROD, FUEL1, WATER, FUEL2, WATER]
group2_names = ["Region 1: Rod", "Region 2: Fuel 1", "Region 3: Water",
                "Region 4: Fuel 2", "Region 5: Water"]
group2_rod_radius = 5.0       # cm (ASSUMED starting point)
group2_water_gap = 10.0       # interior water region thickness, cm (ASSUMED starting point)
group2_reflector = None       # None = use the optimal reflector thickness from Step 10

# Power-iteration settings
k_tolerance    = 1.0e-8   # stop when k changes by less than this (relative)
flux_tolerance = 1.0e-6   # ...and the flux shape changes by less than this
max_iterations = 10000

# Figures are saved in the same folder as this .py file, no matter which
# folder the program is run from.
output_folder = os.path.dirname(os.path.abspath(__file__))
figure_count = 0


def save_figure(name):
    """Save the current figure into the output folder with a running number."""
    global figure_count
    figure_count += 1
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f"fig{figure_count:02d}_{name}.png"), dpi=150)


# =============================================================================
# STEP 1. Node set up
#   Nodes i = 0, 1, ..., N-1. Node 0 is the center (r = 0), node N-1 is the
#   outer edge (φ = 0).
#   Each REGION (core, reflector, rod, ...) gets its own number of node
#   spacings, so region boundaries always land exactly ON a node.
#   Every segment between two neighboring nodes is one material.
#   A node on a region boundary ("interface node") owns a half-cell of each
#   material, one on each side.
# =============================================================================
def build_nodes(region_widths, region_segments):
    """Returns node positions r (cm) and the region index of every segment."""
    r = [0.0]
    seg_region = []
    for region, (width, segments) in enumerate(zip(region_widths, region_segments)):
        if width <= 0 or segments == 0:
            continue
        h = width / segments
        for j in range(segments):
            r.append(r[-1] + h)
            seg_region.append(region)
    return np.array(r), np.array(seg_region)


def reflector_segments(thickness):
    """Number of node spacings across a water layer of the given thickness."""
    if thickness <= 0:
        return 0
    return max(2, int(np.ceil(thickness / reflector_spacing)))


# =============================================================================
# STEP 2. FINITE-DIFFERENCE EQUATIONS AND a, b, c coeff VALUES
#
#   Same derivation as the Project 3 hand notes: multiply by r^n and integrate
#   over each node's cell, from r_(i-½) to r_(i+½). Each group, each node:
#
#     -[J_(i+½) - J_(i-½)] + (Σ_L V_L + Σ_R V_R) φ_i = (source)_i
#
#     J_(i+½) = r_(i+½)^n D_R (φ_(i+1) - φ_i) / h_R     (right face, right material)
#     J_(i-½) = r_(i-½)^n D_L (φ_i - φ_(i-1)) / h_L     (left face, left material)
#     V_L = ∫ r^n dr from r_(i-½) to r_i               (left half-cell)
#     V_R = ∫ r^n dr from r_i to r_(i+½)               (right half-cell)
#
#   L and R mean the material of the segment to the left and right of node i.
#   Inside a region both sides are the same material and this is exactly the
#   Project 2 / hand-derived equation. At a region boundary the two halves use
#   their own D and Σ, which is what makes the flux AND the current continuous
#   across the interface (the continuity conditions in the prompt).
#
#   Group by φ:
#     a_i = -r_(i-½)^n D_L / h_L
#     c_i = -r_(i+½)^n D_R / h_R
#     b_i = -(a_i + c_i) + Σ_L V_L + Σ_R V_R
#   Σ = ΣR1 for the fast group, Σa2 for the thermal group.
#   (Dividing a, b, c by V_i = V_L + V_R gives the Project 2 form.)
#
#   Center node, i = 0: symmetry, J = 0 at r = 0, so no left face and no a_0.
#     V_0 = (h/2)^(n+1)/(n+1), which gives c_0/V_0 = -2(n+1)D/h² as in Project 2.
#   Outer node, i = N-1: φ = 0 is known, so node N-2 drops its c term.
# =============================================================================
def shell_volume(r_in, r_out, n):
    """∫ r^n dr from r_in to r_out (the 2π / 4π factor is left out)."""
    return (r_out**(n + 1) - r_in**(n + 1)) / (n + 1)


def build_system(r, seg_region, region_materials, n):
    """Steps 2-3: the a, b, c coefficients of every node, placed into the matrices.
    Returns a dictionary with A1, A2, F1, F2, S12 and the arrays used for power."""
    M = len(r) - 1                     # unknowns: nodes 0 ... N-2 (node N-1 has φ = 0)
    A1 = np.zeros((M, M))              # fast loss matrix: leakage + removal
    A2 = np.zeros((M, M))              # thermal loss matrix: leakage + absorption
    F1 = np.zeros((M, M))              # fast fission production, νΣf1 V
    F2 = np.zeros((M, M))              # thermal fission production, νΣf2 V
    S12 = np.zeros((M, M))             # downscatter into the thermal group, Σs12 V
    fission1 = np.zeros(M)             # Σf1 V (for power)
    fission2 = np.zeros(M)             # Σf2 V (for power)
    volume = np.zeros(M)               # V_i = V_L + V_R

    for i in range(M):
        # right half-cell (always exists)
        mat_R = region_materials[seg_region[i]]
        h_R = r[i + 1] - r[i]
        r_plus = r[i] + h_R / 2                      # r_(i+½)
        V_R = shell_volume(r[i], r_plus, n)

        # left half-cell (not at the center node)
        if i > 0:
            mat_L = region_materials[seg_region[i - 1]]
            h_L = r[i] - r[i - 1]
            r_minus = r[i] - h_L / 2                 # r_(i-½)
            V_L = shell_volume(r_minus, r[i], n)
        else:
            mat_L, h_L, r_minus, V_L = None, None, None, 0.0

        for A, D_key, loss_key in [(A1, "D1", "Sigma_R1"), (A2, "D2", "Sigma_a2")]:
            c_i = -r_plus**n * mat_R[D_key] / h_R
            a_i = -r_minus**n * mat_L[D_key] / h_L if i > 0 else 0.0
            loss = mat_R[loss_key] * V_R + (mat_L[loss_key] * V_L if i > 0 else 0.0)

            A[i, i] = -(a_i + c_i) + loss
            if i > 0:
                A[i, i - 1] = a_i
            if i < M - 1:
                A[i, i + 1] = c_i      # at i = N-2, c multiplies φ_(N-1) = 0 and drops out

        def weighted(key):
            return mat_R[key] * V_R + (mat_L[key] * V_L if i > 0 else 0.0)

        F1[i, i] = weighted("nuSigma_f1")
        F2[i, i] = weighted("nuSigma_f2")
        S12[i, i] = weighted("Sigma_s12")
        fission1[i] = weighted("Sigma_f1")
        fission2[i] = weighted("Sigma_f2")
        volume[i] = V_L + V_R

    return dict(A1=A1, A2=A2, F1=F1, F2=F2, S12=S12,
                fission1=fission1, fission2=fission2, volume=volume)


# =============================================================================
# STEP 3. THE MATRICES
#   Stacked as one system, φ = [φ1, φ2]:
#     [ A1    0  ] [φ1]         [ F1  F2 ] [φ1]
#     [ -S12  A2 ] [φ2] = (1/k) [ 0   0  ] [φ2]
#   (built in build_system above)
#
# STEP 4. SOLVE BY POWER ITERATION (same method as the class MATLAB example)
#   Start: φ1 = φ2 = [1, 1, ..., 1], k = 1, S = F1 φ1 + F2 φ2
#   Each pass (one "neutron generation"):
#     φ1_new = A1^-1 * (1/k_old) * S_old     (fast flux from the old fission source)
#     φ2_new = A2^-1 * S12 * φ1_new          (thermal flux from downscatter)
#     S_new  = F1 φ1_new + F2 φ2_new          (new fission source)
#     k_new  = k_old * sum(S_new) / sum(S_old)
#     flxdiff = RMS change in flux, both groups together
#   Stop when flxdiff and the change in k are both below the tolerances in Step 0.
#   The whole fission source stays on the right side, so A1 and A2 never change.
# =============================================================================
def power_iteration(A1, A2, F1, F2, S12, keep_history=False):
    """Returns k-eff, fast flux, thermal flux, number of iterations, final flxdiff, and
    (if keep_history) the fluxes and k from every iteration."""
    lu1 = lu_factor(A1)                # factor once, reuse every iteration
    lu2 = lu_factor(A2)
    flux1 = np.ones(A1.shape[0])       # initial guess, fast flux at each unknown node
    flux2 = np.ones(A2.shape[0])       # initial guess, thermal flux at each unknown node
    k = 1.0                            # initial guess for k-eff
    S = F1 @ flux1 + F2 @ flux2        # initial fission source
    history1 = [flux1.copy()]
    history2 = [flux2.copy()]
    k_history = [k]

    for iteration in range(1, max_iterations + 1):
        oldflux1, oldflux2, oldk, oldS = flux1.copy(), flux2.copy(), k, S.copy()

        flux1 = lu_solve(lu1, oldS / oldk)     # fast:    A1 φ1 = (1/k) S
        flux2 = lu_solve(lu2, S12 @ flux1)     # thermal: A2 φ2 = Σs12 φ1
        S = F1 @ flux1 + F2 @ flux2
        k = oldk * np.sum(S) / np.sum(oldS)

        flxdiff = np.sqrt(np.sum((flux1 - oldflux1) ** 2)
                          + np.sum((flux2 - oldflux2) ** 2))   # RMS difference
        k_change = abs(k - oldk) / k

        if keep_history:
            history1.append(flux1.copy())
            history2.append(flux2.copy())
            k_history.append(k)
        if flxdiff < flux_tolerance and k_change < k_tolerance:
            break

    return k, flux1, flux2, iteration, flxdiff, history1, history2, k_history


def run_case(region_widths, region_segments, region_materials, n, keep_history=False):
    """Steps 1-4 for any set of regions. Returns everything in one dictionary."""
    r, seg_region = build_nodes(region_widths, region_segments)
    system = build_system(r, seg_region, region_materials, n)
    k, flux1, flux2, its, fd, h1, h2, kh = power_iteration(
        system["A1"], system["A2"], system["F1"], system["F2"], system["S12"], keep_history)
    case = dict(r=r, seg_region=seg_region, k=k, flux1=flux1, flux2=flux2,
                iterations=its, flxdiff=fd, history1=h1, history2=h2, k_history=kh,
                widths=region_widths, materials=region_materials)
    case.update(system)
    return case


def bisection(k_of_x, x_low, x_high, label, tolerance=0.001, verbose=True):
    """Find x where k_of_x(x) = 1. k must grow with x.
    - start with x too small (k < 1) and x too large (k > 1)
    - try the halfway point; if k < 1 move the lower bound up, else move the upper bound down
    - repeat until the bounds are within the tolerance."""
    if k_of_x(x_high) < 1.0:
        print(f"  k-eff < 1 even at {label} = {x_high} cm; no critical size in this range.")
        return None, []
    trials = []
    if verbose:
        print(f"{'trial':>6} {label + ' (cm)':>16} {'k-eff':>14}  result")
    trial = 0
    while x_high - x_low > tolerance:
        trial += 1
        x_mid = (x_low + x_high) / 2
        k_mid = k_of_x(x_mid)
        trials.append((x_mid, k_mid))
        if k_mid < 1.0:
            x_low = x_mid
            result = "subcritical, make it bigger"
        else:
            x_high = x_mid
            result = "supercritical, make it smaller"
        if verbose:
            print(f"{trial:>6} {x_mid:>16.4f} {k_mid:>14.8f}  {result}")
    return (x_low + x_high) / 2, trials


# =============================================================================
# STEP 9 (used in Parts B and C). POWER NORMALIZATION
#   P = E_fission × (total fission rate)
#   total fission rate = geometry factor × Σ_i (Σf1 V φ1 + Σf2 V φ2)_i
#   geometry factor turns the ∫ r^n dr volumes into real volumes:
#     cylinder 2π H,  sphere 4π,  slab 2 (per cm² of face, both halves)
#   Scale both fluxes by the same constant C so that P = the rated power.
# =============================================================================
def geometry_factor(n):
    return {0: 2.0, 1: 2.0 * np.pi * H, 2: 4.0 * np.pi}[n]


def normalize_to_power(case, power_watts, n):
    """Returns fast and thermal flux in n/(cm²·s), with φ = 0 added at the outer edge,
    and the power density at each node in W/cm³."""
    fission_rate = geometry_factor(n) * np.sum(case["fission1"] * case["flux1"]
                                               + case["fission2"] * case["flux2"])
    C = power_watts / (E_fission * fission_rate)
    flux1 = np.append(C * case["flux1"], 0.0)
    flux2 = np.append(C * case["flux2"], 0.0)
    power_density = np.append(E_fission * (case["fission1"] * C * case["flux1"]
                                           + case["fission2"] * C * case["flux2"])
                              / case["volume"], 0.0)
    return flux1, flux2, power_density


def shade_regions(ax, widths, names, materials):
    """Shade each region on a radius plot and label it."""
    colors = {"Water": "#d6eaf8", "Rod": "#d5d8dc"}
    edge = 0.0
    for width, name, mat in zip(widths, names, materials):
        if width <= 0:
            continue
        key = mat["name"].split(" ")[0]
        ax.axvspan(edge, edge + width, color=colors.get(key, "#fdebd0"), alpha=0.6, lw=0)
        ax.text(edge + width / 2, 1.01, name, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, rotation=0)
        edge += width


# =============================================================================
# =============================================================================
# PART A. BARE HOMOGENEOUS CORE (typical PWR)
# =============================================================================
# =============================================================================
bare = run_case([R], [N - 1], [core], n, keep_history=True)
r = bare["r"]
Delta = R / (N - 1)
M = N - 1

print("=" * 72)
print(f"PART A. BARE HOMOGENEOUS CORE ({core['name']})")
print(f"Geometry n = {n}   Nodes N = {N}   Radius R = {R:.4f} cm")
print(f"Node spacing Δ = {Delta:.4f} cm")
print(f"Fast:    D1 = {D1:.4f} cm,  ΣR1 = {Sigma_R1:.4f},  νΣf1 = {nuSigma_f1}")
print(f"Thermal: D2 = {D2:.4f} cm,  Σa2 = {Sigma_a2},  νΣf2 = {nuSigma_f2}")
print(f"Downscatter: Σs12 = {Sigma_s12}")
print("=" * 72)

# Print every node's coefficients for both groups (divided by V_i = the Project 2 form)
for group, A in [("FAST", bare["A1"]), ("THERMAL", bare["A2"])]:
    print(f"\nSTEP 2: Finite-difference coefficients at each node, {group} group (per unit volume)")
    print(f"{'i':>3} {'r_i (cm)':>10} {'node':>8} {'a_i':>12} {'b_i':>12} {'c_i':>12}")
    for i in range(N):
        source = "center" if i == 0 else ("edge" if i == N - 1 else "interior")
        if i == N - 1:
            print(f"{i:>3} {r[i]:>10.3f} {source:>8} {'φ = 0 (known, no equation)':>38}")
            continue
        V = bare["volume"][i]
        a_i = A[i, i - 1] / V if i > 0 else 0.0
        c_i = A[i, i + 1] / V if i < M - 1 else 0.0
        print(f"{i:>3} {r[i]:>10.3f} {source:>8} {a_i:>12.6f} {A[i, i] / V:>12.6f} {c_i:>12.6f}")

print("\nMatrix A1, fast (first 4 x 4 corner, divided by V_i):")
print(np.array2string(bare["A1"][:4, :4] / bare["volume"][:4, None], precision=6, suppress_small=True))
print("\nMatrix A2, thermal (first 4 x 4 corner, divided by V_i):")
print(np.array2string(bare["A2"][:4, :4] / bare["volume"][:4, None], precision=6, suppress_small=True))

# STEP 4 results
k_eff, iterations, flxdiff = bare["k"], bare["iterations"], bare["flxdiff"]
k_history = bare["k_history"]
print("\nSTEP 4: Power iteration")
print(f"{'iteration':>10} {'k-eff':>14}")
for m in [1, 2, 3, 4, 5]:
    print(f"{m:>10} {k_history[m]:>14.8f}")
print(f"{'...':>10}")
print(f"{iterations:>10} {k_history[iterations]:>14.8f}")
print(f"  iterations = {iterations}")
print(f"  flxdiff    = {flxdiff:.4e}")
print(f"  k-eff      = {k_eff:.8f}")


# =============================================================================
# STEP 5. CHECK WITH THE EIGENVALUE APPROACH (as in the Fall 2026 MATLAB file)
# eig(A, B) solves A v = λ B v, so λ = 1/k.
# B has empty thermal rows, so half of the λ values are infinite; skip those.
# The fundamental mode is the SMALLEST finite λ (largest k).
# =============================================================================
Z = np.zeros((M, M))
A_big = np.block([[bare["A1"], Z], [-bare["S12"], bare["A2"]]])
B_big = np.block([[bare["F1"], bare["F2"]], [Z, Z]])
eigenvalues, eigenvectors = eig(A_big, B_big)
lam = np.real(eigenvalues[np.isfinite(eigenvalues)])
k_value = 1.0 / np.min(lam[lam > 0])

print("\nSTEP 5: Eigenvalue check")
print(f"  k-eff (eig)   = {k_value:.8f}")
print(f"  k_difference  = {(k_eff - k_value) * 1e5:.4f} pcm")


# =============================================================================
# STEP 6. PLOTS, BARE CORE
#   Iterative un-normalized fast and thermal flux (against node number),
#   normalized flux (both groups sum to 1), and k-eff at every iteration.
# =============================================================================
node_numbers = np.arange(1, M + 1)    # 1 ... N-1, like MATLAB's node numbering

for group, history in [("Fast", bare["history1"]), ("Thermal", bare["history2"])]:
    plt.figure(figsize=(7, 4.5))
    colors = plt.cm.viridis(np.linspace(0, 1, len(history)))
    for m, f in enumerate(history):
        plt.plot(node_numbers, f, color=colors[m], linewidth=0.8)
    plt.xlabel("Node Number")
    plt.ylabel("Flux")
    plt.title(f"Iterative Un-normalized {group} Flux")
    plt.text(0.55, 0.85, f"iterations = {iterations}", transform=plt.gca().transAxes)
    plt.text(0.55, 0.78, f"flxdiff = {flxdiff:.4e}", transform=plt.gca().transAxes)
    save_figure(f"bare_iterative_{group.lower()}_flux")

normflux1 = np.append(bare["flux1"], 0.0)      # add φ1_(N-1) = 0 at r = R
normflux2 = np.append(bare["flux2"], 0.0)      # add φ2_(N-1) = 0 at r = R
total = np.sum(normflux1) + np.sum(normflux2)
normflux1, normflux2 = normflux1 / total, normflux2 / total

plt.figure(figsize=(7, 4.5))
plt.plot(r, normflux1, ":+", markersize=9, label="Fast, φ1")
plt.plot(r, normflux2, ":x", markersize=7, label="Thermal, φ2")
plt.xlabel("Radius, r (cm)")
plt.ylabel("Flux")
plt.title("Normalized Flux, Bare Core")
plt.text(R / 4, max(np.max(normflux1), np.max(normflux2)) / 2, f"k-eff = {k_eff:.4f}")
plt.legend()
save_figure("bare_normalized_flux")

plt.figure(figsize=(7, 4.5))
plt.plot(range(len(k_history)), k_history, "-", linewidth=1.2)
plt.axhline(k_eff, color="gray", linestyle=":", linewidth=1)
plt.xlabel("Iteration")
plt.ylabel("k-eff")
plt.title("k-eff at Each Power Iteration, Bare Core")
plt.text(0.55, 0.2, f"final k-eff = {k_eff:.8f}", transform=plt.gca().transAxes)
save_figure("bare_k_vs_iteration")


# =============================================================================
# STEP 7. CRITICAL DIMENSION, BARE CORE
#
# 7a. Analytical (bare, homogeneous, two-group):
#   k(B²) = νΣf1 / (ΣR1 + D1 B²) + νΣf2 Σs12 / [ (ΣR1 + D1 B²)(Σa2 + D2 B²) ]
#   Critical (k = 1) gives a quadratic in x = Bm²:
#     D1 D2 x² + (D1 Σa2 + D2 ΣR1 - νΣf1 D2) x + (ΣR1 Σa2 - νΣf1 Σa2 - νΣf2 Σs12) = 0
#   Bm² = the positive root. Bg = j/R, with j the first zero of the flux shape:
#     slab π/2,  cylinder 2.405 (first zero of J0),  sphere π
#   Critical when Bg² = Bm², so R_c = j / Bm
#
# 7b. Numerical criticality search (bisection on R, same N).
# =============================================================================
j_first_zero = {0: np.pi / 2, 1: jn_zeros(0, 1)[0], 2: np.pi}[n]


def k_analytical(R_value):
    """Two-group bare homogeneous k-eff for radius R_value (see 7a)."""
    Bg2 = (j_first_zero / R_value)**2
    return (nuSigma_f1 / (Sigma_R1 + D1 * Bg2)
            + nuSigma_f2 * Sigma_s12 / ((Sigma_R1 + D1 * Bg2) * (Sigma_a2 + D2 * Bg2)))


k_inf = (nuSigma_f1 + nuSigma_f2 * Sigma_s12 / Sigma_a2) / Sigma_R1
qa = D1 * D2
qb = D1 * Sigma_a2 + D2 * Sigma_R1 - nuSigma_f1 * D2
qc = Sigma_R1 * Sigma_a2 - nuSigma_f1 * Sigma_a2 - nuSigma_f2 * Sigma_s12
Bm2 = (-qb + np.sqrt(qb**2 - 4 * qa * qc)) / (2 * qa)
R_c_analytic = j_first_zero / np.sqrt(Bm2)

print("\nSTEP 7a: Analytical critical radius (bare, two-group)")
print(f"  k-infinity          = {k_inf:.6f}")
print(f"  k (analytical, R = {R} cm) = {k_analytical(R):.8f}"
      f"   (program - analytical = {(k_eff - k_analytical(R)) * 1e5:.2f} pcm)")
print(f"  Bm²                 = {Bm2:.6e} 1/cm²")
print(f"  R_c = {j_first_zero:.4f} / Bm = {R_c_analytic:.4f} cm")


def keff_for_radius(R_trial, N_trial=N):
    """Steps 1-4 for a bare core of a different radius. Returns k-eff."""
    return run_case([R_trial], [N_trial - 1], [core], n)["k"]


print(f"\nSTEP 7b: Criticality search, bare core, N = {N}")
R_c_numerical, _ = bisection(keff_for_radius, 10.0, 1000.0, "R")
k_at_R_c_analytic = keff_for_radius(R_c_analytic)

print("\nCritical dimension results, bare core")
print(f"  Numerical critical radius (N = {N}) = {R_c_numerical:.4f} cm")
print(f"  Analytical critical radius        = {R_c_analytic:.4f} cm")
print(f"  Difference                        = {R_c_numerical - R_c_analytic:.4f} cm")
print(f"  k-eff from the program at analytical R_c = {k_at_R_c_analytic:.8f}"
      f"  ({(k_at_R_c_analytic - 1) * 1e5:.2f} pcm from 1)")

# Plot: k-eff against radius, numerical points over the analytical curve
R_grid = np.linspace(0.5 * R_c_analytic, 2.5 * R_c_analytic, 15)
k_grid_numerical = [keff_for_radius(Rg) for Rg in R_grid]
R_fine = np.linspace(R_grid[0], R_grid[-1], 300)

plt.figure(figsize=(7, 4.5))
plt.plot(R_fine, [k_analytical(Rf) for Rf in R_fine], "-", color="gray", label="Analytical")
plt.plot(R_grid, k_grid_numerical, "o", markersize=5, label=f"Numerical, N = {N}")
plt.axhline(1.0, color="k", linestyle=":", linewidth=1)
plt.axvline(R_c_analytic, color="k", linestyle=":", linewidth=1)
plt.text(R_c_analytic * 1.03, 0.92 * min(k_grid_numerical) + 0.08,
         f"R_c = {R_c_analytic:.2f} cm", fontsize=9)
plt.xlabel("Radius, R (cm)")
plt.ylabel("k-eff")
plt.title("k-eff vs Radius, Bare Core")
plt.legend()
save_figure("bare_k_vs_radius")


# =============================================================================
# STEP 8. k-eff AT THE ANALYTICAL CRITICAL RADIUS FOR SEVERAL N
# If the finite-difference equations are right, k-eff should approach 1
# as N grows (smaller node spacing Δ).
# =============================================================================
print(f"\nSTEP 8: k-eff at R_c = {R_c_analytic:.4f} cm for several N")
print(f"{'N':>6} {'Δ (cm)':>10} {'k-eff':>14} {'k-eff - 1 (pcm)':>18}")
N_list = [5, 11, 16, 21, 41, 81]
pcm_list = []
for N_test in N_list:
    Delta_t = R_c_analytic / (N_test - 1)
    k_t = keff_for_radius(R_c_analytic, N_test)
    pcm_list.append((k_t - 1) * 1e5)
    print(f"{N_test:>6} {Delta_t:>10.4f} {k_t:>14.8f} {(k_t - 1) * 1e5:>18.3f}")

plt.figure(figsize=(7, 4.5))
plt.loglog([R_c_analytic / (Nt - 1) for Nt in N_list], np.abs(pcm_list), "o-")
plt.xlabel("Node spacing, Δ (cm)")
plt.ylabel("|k-eff - 1| (pcm)")
plt.title("Convergence at the Analytical Critical Radius")
plt.grid(True, which="both", alpha=0.3)
save_figure("bare_convergence_vs_spacing")


# =============================================================================
# =============================================================================
# PART B. REFLECTED HOMOGENEOUS CORE
# =============================================================================
# =============================================================================
# =============================================================================
# STEP 10a. BARE CRITICAL CORE + WATER REFLECTOR ON TOP
#   Core radius = analytical bare critical radius, plus a water layer of
#   thickness reflector_thickness. The reflector sends neutrons back, so
#   k-eff rises above 1. Both fluxes normalized to 3400 MWth.
# =============================================================================
R_core = R_c_analytic
bare_fine = run_case([R_core], [core_segments], [core], n)
reflected = run_case([R_core, reflector_thickness],
                     [core_segments, reflector_segments(reflector_thickness)],
                     [core, WATER], n)

print("\n" + "=" * 72)
print("PART B. REFLECTED HOMOGENEOUS CORE")
print("=" * 72)
print(f"\nSTEP 10a: Bare critical core (R = {R_core:.4f} cm) + {reflector_thickness} cm water")
print(f"  k-eff, bare core (fine nodes)       = {bare_fine['k']:.8f}")
print(f"  k-eff, with reflector               = {reflected['k']:.8f}")
print(f"  reactivity added by the reflector   = "
      f"{(1 / bare_fine['k'] - 1 / reflected['k']) * 1e5:.1f} pcm")

f1_bare, f2_bare, _ = normalize_to_power(bare_fine, P_base, n)
f1_refl, f2_refl, _ = normalize_to_power(reflected, P_base, n)

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(bare_fine["r"], f1_bare, "--", color="tab:blue", linewidth=1, label="Fast, bare")
ax.plot(bare_fine["r"], f2_bare, "--", color="tab:orange", linewidth=1, label="Thermal, bare")
ax.plot(reflected["r"], f1_refl, "-", color="tab:blue", label="Fast, reflected")
ax.plot(reflected["r"], f2_refl, "-", color="tab:orange", label="Thermal, reflected")
shade_regions(ax, [R_core, reflector_thickness], ["Core", "Water"], [core, WATER])
ax.set_xlabel("Radius, r (cm)")
ax.set_ylabel("Flux (n/cm²·s)")
ax.set_title(f"Homogeneous Core at Bare R_c + {reflector_thickness:g} cm Water, 3400 MWth", pad=14)
ax.text(0.03, 0.08, f"k-eff bare = {bare_fine['k']:.4f}\nk-eff reflected = {reflected['k']:.4f}",
        transform=ax.transAxes, fontsize=9)
ax.legend(fontsize=8)
save_figure("reflected_bare_Rc_plus_water_flux")


# =============================================================================
# STEP 10b. REFLECTOR SAVINGS AND OPTIMAL THICKNESS
#   For each reflector thickness ΔR, search for the core radius that makes
#   k-eff = 1 (reflected critical radius).
#     reflector savings δ = R_bare,critical - R_reflected,critical
#   Past a few diffusion lengths of water, more water adds nothing.
#   Optimal thickness = thinnest reflector that gives 99% of the largest savings.
# =============================================================================
print("\nSTEP 10b: Reflector savings (critical core radius for each water thickness)")
print(f"{'ΔR (cm)':>8} {'R_core,crit (cm)':>18} {'savings δ (cm)':>16}")
R_crit_list = []
for dR in reflector_sweep:
    def k_of_core(Rc, dR=dR):
        return run_case([Rc, dR], [core_segments, reflector_segments(dR)], [core, WATER], n)["k"]
    Rc_found, _ = bisection(k_of_core, 1.0, 1.5 * R_c_analytic, "R_core", verbose=False)
    R_crit_list.append(Rc_found)
    print(f"{dR:>8.2f} {Rc_found:>18.4f} {R_crit_list[0] - Rc_found:>16.4f}")

R_crit_list = np.array(R_crit_list)
savings = R_crit_list[0] - R_crit_list
optimal_index = int(np.argmax(savings >= 0.99 * savings.max()))
optimal_thickness = reflector_sweep[optimal_index]
R_core_reflected = R_crit_list[optimal_index]

print(f"\n  Bare critical radius (ΔR = 0, {core_segments} spacings) = {R_crit_list[0]:.4f} cm")
print(f"  Largest reflector savings                  = {savings.max():.4f} cm")
print(f"  Optimal reflector thickness (99% of max)   = {optimal_thickness:.2f} cm")
print(f"  Critical core radius with that reflector   = {R_core_reflected:.4f} cm")
print(f"  Critical core + reflector outer radius     = {R_core_reflected + optimal_thickness:.4f} cm")

fig, ax1 = plt.subplots(figsize=(7, 4.5))
ax1.plot(reflector_sweep, R_crit_list, "o-", color="tab:blue")
ax1.set_xlabel("Reflector thickness, ΔR (cm)")
ax1.set_ylabel("Critical core radius (cm)", color="tab:blue")
ax2 = ax1.twinx()
ax2.plot(reflector_sweep, savings, "s--", color="tab:red", markersize=4)
ax2.set_ylabel("Reflector savings, δ (cm)", color="tab:red")
ax1.axvline(optimal_thickness, color="k", linestyle=":", linewidth=1)
ax1.text(optimal_thickness + 0.5, R_crit_list.min() + 0.6 * (R_crit_list.max() - R_crit_list.min()),
         f"optimal ≈ {optimal_thickness:g} cm", fontsize=9)
plt.title("Reflector Savings vs Water Thickness")
save_figure("reflector_savings")


# =============================================================================
# STEP 10c. CRITICAL REFLECTED CORE (optimal reflector), 3400 MWth
# =============================================================================
critical_reflected = run_case([R_core_reflected, optimal_thickness],
                              [core_segments, reflector_segments(optimal_thickness)],
                              [core, WATER], n)
f1_c, f2_c, q_c = normalize_to_power(critical_reflected, P_base, n)

print(f"\nSTEP 10c: Critical reflected core, R_core = {R_core_reflected:.4f} cm,"
      f" ΔR = {optimal_thickness:g} cm")
print(f"  k-eff                   = {critical_reflected['k']:.8f}")
print(f"  peak fast flux          = {f1_c.max():.4e} n/cm²·s")
print(f"  peak thermal flux       = {f2_c.max():.4e} n/cm²·s")
core_volume = geometry_factor(n) * R_core_reflected**(n + 1) / (n + 1)   # π R² H for a cylinder
print(f"  average power density   = {P_base / core_volume:.1f} W/cm³ in the core")

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(critical_reflected["r"], f1_c, "-", label="Fast, φ1")
ax.plot(critical_reflected["r"], f2_c, "-", label="Thermal, φ2")
shade_regions(ax, [R_core_reflected, optimal_thickness], ["Core", "Water"], [core, WATER])
ax.set_xlabel("Radius, r (cm)")
ax.set_ylabel("Flux (n/cm²·s)")
ax.set_title("Critical Reflected Homogeneous Core, 3400 MWth", pad=14)
ax.text(0.03, 0.08, f"k-eff = {critical_reflected['k']:.5f}", transform=ax.transAxes, fontsize=9)
ax.legend(fontsize=8)
save_figure("critical_reflected_flux")


# =============================================================================
# =============================================================================
# PART C. GROUP 2 HETEROGENEOUS CORE (cylindrical, 100 MWth)
#   Region 1 Rod | Region 2 Fuel 1 | Region 3 Water | Region 4 Fuel 2 | Region 5 Water
# =============================================================================
# =============================================================================
# =============================================================================
# STEP 11. CRITICALITY SEARCH ON FUEL WIDTH
#   Rod radius, interior water gap and outer reflector are held fixed (Step 0).
#   Fuel 1 and Fuel 2 get the same width w; search for the w that gives k = 1.
#   Each region gets its own node spacing (all region boundaries sit on nodes).
# =============================================================================
n_group2 = 1     # Group 2 is cylindrical
reflector_group2 = optimal_thickness if group2_reflector is None else group2_reflector


def group2_layout(w):
    widths = [group2_rod_radius, w, group2_water_gap, w, reflector_group2]
    segments = [max(4, int(np.ceil(group2_rod_radius / reflector_spacing))),
                core_segments,
                reflector_segments(group2_water_gap),
                core_segments,
                reflector_segments(reflector_group2)]
    return widths, segments


def k_group2(w):
    widths, segments = group2_layout(w)
    return run_case(widths, segments, group2_materials, n_group2)["k"]


print("\n" + "=" * 72)
print("PART C. GROUP 2 HETEROGENEOUS CORE, cylindrical, 100 MWth")
print("=" * 72)
print(f"  Rod radius = {group2_rod_radius} cm, water gap = {group2_water_gap} cm,"
      f" reflector = {reflector_group2:g} cm")
print("  NOTE: Rod properties are PLACEHOLDERS (see Step 0).")
print("\nSTEP 11: Criticality search on fuel width w (Fuel 1 = Fuel 2 = w)")
w_crit, _ = bisection(k_group2, 0.5, 200.0, "w")

if w_crit is not None:
    widths, segments = group2_layout(w_crit)
    group2 = run_case(widths, segments, group2_materials, n_group2)
    f1_g2, f2_g2, q_g2 = normalize_to_power(group2, P_group2, n_group2)

    print(f"\n  Critical fuel width w = {w_crit:.4f} cm,  k-eff = {group2['k']:.8f}")
    print(f"\n  {'region':<20} {'material':<20} {'inner r (cm)':>12} {'outer r (cm)':>12}")
    edge = 0.0
    for name, mat, width in zip(group2_names, group2_materials, widths):
        print(f"  {name:<20} {mat['name']:<20} {edge:>12.3f} {edge + width:>12.3f}")
        edge += width
    print(f"  peak fast flux    = {f1_g2.max():.4e} n/cm²·s")
    print(f"  peak thermal flux = {f2_g2.max():.4e} n/cm²·s")
    gap_in = group2_rod_radius + w_crit
    in_gap = (group2["r"] >= gap_in) & (group2["r"] <= gap_in + group2_water_gap)
    print(f"  peak thermal flux in the interior water (Region 3) = {f2_g2[in_gap].max():.4e} n/cm²·s")
    fuel_volume = 0.0
    edge = 0.0
    for mat, width in zip(group2_materials, widths):
        if mat["nuSigma_f2"] > 0:
            fuel_volume += geometry_factor(n_group2) * shell_volume(edge, edge + width, n_group2)
        edge += width
    q_average = P_group2 / fuel_volume
    print(f"  average power density in the fuel = {q_average:.1f} W/cm³")
    print(f"  peak / average power density      = {q_g2.max() / q_average:.3f}")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(group2["r"], f1_g2, "-", label="Fast, φ1")
    ax.plot(group2["r"], f2_g2, "-", label="Thermal, φ2")
    shade_regions(ax, widths, ["Rod", "Fuel 1", "Water", "Fuel 2", "Water"], group2_materials)
    ax.set_xlabel("Radius, r (cm)")
    ax.set_ylabel("Flux (n/cm²·s)")
    ax.set_title("Group 2 Heterogeneous Core (cylindrical), 100 MWth", pad=14)
    ax.text(0.70, 0.85, f"k-eff = {group2['k']:.5f}", transform=ax.transAxes, fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    save_figure("group2_flux")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(group2["r"], q_g2, "-", color="tab:red")
    shade_regions(ax, widths, ["Rod", "Fuel 1", "Water", "Fuel 2", "Water"], group2_materials)
    ax.set_xlabel("Radius, r (cm)")
    ax.set_ylabel("Power density (W/cm³)")
    ax.set_title("Group 2 Power Density, 100 MWth", pad=14)
    save_figure("group2_power_density")

# =============================================================================
# STEP 12. GROUP 2 DESIGN OPTIMIZATION: interior water gap (Region 3)
#   Goal: maximize thermal flux in the interior water (flux trap) while the
#   core stays critical (k = 1) at 100 MWth.
#   Only the water gap width changes; the fuel width is found by the same
#   bisection search as Step 11. Rod = 5 cm, outer water = reflector_group2.
# =============================================================================
gap_original = group2_water_gap
gap_sweep = np.arange(1.0, 15.5, 0.5)


def solve_group2_gap(gap):
    """Critical Group 2 core for one water-gap width. Returns a dictionary of results."""
    global group2_water_gap
    group2_water_gap = gap
    w, _ = bisection(k_group2, 0.5, 200.0, "w", verbose=False)
    if w is None:
        return None
    widths, segments = group2_layout(w)
    case = run_case(widths, segments, group2_materials, n_group2)
    f1, f2, q = normalize_to_power(case, P_group2, n_group2)

    gap_start = group2_rod_radius + w
    in_gap = (case["r"] >= gap_start) & (case["r"] <= gap_start + gap)
    mid = np.argmin(np.abs(case["r"] - (gap_start + gap / 2)))

    fuel_volume, edge = 0.0, 0.0
    for mat, width in zip(group2_materials, widths):
        if mat["nuSigma_f2"] > 0:
            fuel_volume += geometry_factor(n_group2) * shell_volume(edge, edge + width, n_group2)
        edge += width
    q_average = P_group2 / fuel_volume

    return dict(gap=gap, w=w, widths=widths, case=case, f1=f1, f2=f2, q=q,
                peak_water=f2[in_gap].max(), mid_water=f2[mid],
                peak_to_avg=q.max() / q_average)


print("\n" + "=" * 72)
print("STEP 12. GROUP 2 OPTIMIZATION: interior water gap sweep")
print("=" * 72)
print(f"{'gap (cm)':>9} {'fuel w (cm)':>12} {'peak φ2 water':>15} {'mid-gap φ2':>13} {'peak/avg q':>11}")
results = []
for gap in gap_sweep:
    res = solve_group2_gap(gap)
    if res is None:
        print(f"{gap:>9.1f}   no critical fuel width found")
        continue
    results.append(res)
    print(f"{gap:>9.1f} {res['w']:>12.3f} {res['peak_water']:>15.4e} "
          f"{res['mid_water']:>13.4e} {res['peak_to_avg']:>11.3f}")

gaps = np.array([res["gap"] for res in results])
peak_water = np.array([res["peak_water"] for res in results])
mid_water = np.array([res["mid_water"] for res in results])
peak_to_avg = np.array([res["peak_to_avg"] for res in results])

best = results[int(np.argmax(peak_water))]
original = solve_group2_gap(gap_original)
group2_water_gap = gap_original

print(f"\n  Original design: gap = {original['gap']:g} cm, fuel w = {original['w']:.3f} cm, "
      f"peak φ2 water = {original['peak_water']:.4e}, peak/avg = {original['peak_to_avg']:.3f}")
print(f"  Optimized design: gap = {best['gap']:g} cm, fuel w = {best['w']:.3f} cm, "
      f"peak φ2 water = {best['peak_water']:.4e}, peak/avg = {best['peak_to_avg']:.3f}")
print(f"  Change in peak water thermal flux = "
      f"{(best['peak_water'] / original['peak_water'] - 1) * 100:+.1f} %")

# ---- Figure: thermal flux in the interior water vs gap width ----
plt.figure(figsize=(7, 4.5))
plt.plot(gaps, peak_water, "o-", markersize=4, label="Peak in Region 3")
plt.plot(gaps, mid_water, "s--", markersize=3, label="Middle of Region 3")
plt.axvline(gap_original, color="gray", linestyle=":", linewidth=1)
plt.axvline(best["gap"], color="k", linestyle=":", linewidth=1)
plt.text(gap_original + 0.2, 0.97 * peak_water.max(), f"original\n{gap_original:g} cm", fontsize=8)
plt.text(best["gap"] + 0.2, 0.55 * peak_water.max(), f"optimum\n≈ {best['gap']:g} cm", fontsize=8)
plt.xlabel("Interior water gap width (cm)")
plt.ylabel("Thermal flux in Region 3 (n/cm²·s)")
plt.title("Group 2: Interior Water Thermal Flux vs Gap Width, 100 MWth")
plt.legend(fontsize=8)
save_figure("group2_opt_water_flux_vs_gap")

# ---- Figure: power peaking vs gap width ----
plt.figure(figsize=(7, 4.5))
plt.plot(gaps, peak_to_avg, "o-", color="tab:red", markersize=4)
plt.axvline(gap_original, color="gray", linestyle=":", linewidth=1)
plt.axvline(best["gap"], color="k", linestyle=":", linewidth=1)
plt.text(gap_original + 0.2, peak_to_avg.min() + 0.9 * np.ptp(peak_to_avg), f"original\n{gap_original:g} cm", fontsize=8)
plt.text(best["gap"] + 0.2, peak_to_avg.min() + 0.9 * np.ptp(peak_to_avg), f"optimum\n≈ {best['gap']:g} cm", fontsize=8)
plt.xlabel("Interior water gap width (cm)")
plt.ylabel("Peak / average power density in fuel")
plt.title("Group 2: Power Peaking vs Gap Width, 100 MWth")
save_figure("group2_opt_peaking_vs_gap")

# ---- Figure: flux shapes, original vs optimized ----
names5 = ["Rod", "Fuel 1", "Water", "Fuel 2", "Water"]
fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.5), sharex=True, sharey=True)
for ax, res, label in [(axes[0], original, "Original"), (axes[1], best, "Optimized")]:
    ax.plot(res["case"]["r"], res["f1"], "-", label="Fast, φ1")
    ax.plot(res["case"]["r"], res["f2"], "-", label="Thermal, φ2")
    shade_regions(ax, res["widths"], names5, group2_materials)
    ax.set_ylabel("Flux (n/cm²·s)")
    ax.set_title(f"{label}: water gap = {res['gap']:g} cm, fuel width = {res['w']:.2f} cm", pad=14)
    ax.legend(fontsize=8, loc="upper right")
axes[1].set_xlabel("Radius, r (cm)")
save_figure("group2_opt_flux_original_vs_optimized")

# ---- Figure: power density, original vs optimized ----
fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.0), sharex=True, sharey=True)
for ax, res, label in [(axes[0], original, "Original"), (axes[1], best, "Optimized")]:
    ax.plot(res["case"]["r"], res["q"], "-", color="tab:red")
    shade_regions(ax, res["widths"], names5, group2_materials)
    ax.set_ylabel("Power density (W/cm³)")
    ax.set_title(f"{label}: water gap = {res['gap']:g} cm, peak/avg = {res['peak_to_avg']:.2f}", pad=14)
axes[1].set_xlabel("Radius, r (cm)")
save_figure("group2_opt_power_original_vs_optimized")

print(f"\nFigures saved to: {output_folder}")
plt.show()