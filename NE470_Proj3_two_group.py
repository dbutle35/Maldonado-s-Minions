"""
NE 470 Project #3

Two-speed (fast + thermal), 1-D diffusion in a homogeneous multiplying medium,
solved by finite differences.

  Fast:     -D1 * ∇²Φ1 + Σ_R1 * Φ1 = (1/k) * [ νΣf1 * Φ1 + νΣf2 * Φ2 ]
  Thermal:  -D2 * ∇²Φ2 + Σ_a2 * Φ2 = Σ_s12 * Φ1

  ∇²Φ = (1/r^n) d/dr ( r^n dΦ/dr )
    n = 0 slab
    n = 1 cylinder
    n = 2 sphere

  Σ_R1  = fast removal (fast absorption + fast-to-thermal downscatter)
  Σ_s12 = downscatter, fast group -> thermal group

The program builds the matrix system A*Φ = (1/k)*B*Φ from the
finite-difference equations for the fast and thermal groups, then solves it
for k-eff and both flux shapes using power iteration (the method from class).
As a check, it also solves the same system with a built-in eigenvalue solver.

Inputs you can change: N (number of nodes), R (outer radius, cm), n {0,1,2} (geometry).

"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eig
from scipy.special import jn_zeros


# =============================================================================
# STEP 0. INPUTS
# =============================================================================
N = 16      # number of nodes, including the center node and the edge node
R = 100     # outer (extrapolated) radius, cm
n = 1       # geometry: 0 = slab, 1 = cylinder, 2 = sphere (Project 3 is cylindrical, n = 1)

# Two-group homogeneous material properties.
# PLACEHOLDER VALUES (typical PWR-like numbers). REPLACE with the Project 3 /
# Maldonado slide values before using any results.
D1        = 1.40     # fast diffusion coefficient, cm
D2        = 0.40     # thermal diffusion coefficient, cm
Sigma_a1  = 0.010    # fast absorption cross section, 1/cm
Sigma_s12 = 0.018    # downscatter cross section, fast -> thermal, 1/cm
Sigma_a2  = 0.085    # thermal absorption cross section, 1/cm
nuSigma_f1 = 0.006   # ν times fast fission cross section, 1/cm
nuSigma_f2 = 0.110   # ν times thermal fission cross section, 1/cm
Sigma_R1  = Sigma_a1 + Sigma_s12   # fast removal cross section, 1/cm

# Power-iteration settings
k_tolerance    = 1.0e-8   # stop when k changes by less than this (relative)
flux_tolerance = 1.0e-6   # ...and the flux shape changes by less than this
max_iterations = 5000


# =============================================================================
# STEP 1. Node set up
#   Nodes i = 0, 1, ..., N-1 at r_i = i * Δ.
#   Node 0 is the center (r = 0), node N-1 is the outer edge (r = R).
#   Half-nodes (cell faces) sit halfway between nodes: r_i±1/2 = r_i ± Δ/2.
#   Both groups use the same nodes.
# =============================================================================
Delta = R / (N - 1)                          # node spacing
r = np.array([i * Delta for i in range(N)])  # node positions from 0 to R

print("=" * 72)
print(f"Geometry n = {n}   Nodes N = {N}   Radius R = {R:.4f} cm")
print(f"Node spacing Δ = {Delta:.4f} cm")
print(f"Fast:    D1 = {D1:.4f} cm,  ΣR1 = {Sigma_R1:.4f},  νΣf1 = {nuSigma_f1}")
print(f"Thermal: D2 = {D2:.4f} cm,  Σa2 = {Sigma_a2},  νΣf2 = {nuSigma_f2}")
print(f"Downscatter: Σs12 = {Sigma_s12}")
print("=" * 72)


# =============================================================================
# STEP 2. FINITE-DIFFERENCE EQUATIONS AND a, b, c coeff VALUES
#
#   Every node i gets one equation per group, of the same form:
#
#     Fast:     a1_i φ1_(i-1) + b1_i φ1_i + c1_i φ1_(i+1) = (1/k) [νΣf1 φ1_i + νΣf2 φ2_i]
#     Thermal:  a2_i φ2_(i-1) + b2_i φ2_i + c2_i φ2_(i+1) = Σs12 φ1_i
#
#   The leakage part of a, b, c is the same for both groups; only D and the
#   loss cross section change (fast: D1 and ΣR1, thermal: D2 and Σa2).
#   So one function builds a, b, c and gets called once per group.
#
#   Check against the Project 3 hand derivation (n = 1): the cell volume
#   V_i = (r_(i+½)² - r_(i-½)²) / 2 = r_i Δ exactly, so dividing the hand
#   equations by V_i gives these same coefficients.
# =============================================================================
def finite_difference_coefficients(N, R, n, D, Sigma_loss):
    """Apply the interior, center and outer node equations to every node for one group.
    Returns r, Δ, and arrays a, b, c."""
    Delta = R / (N - 1)
    r = np.arange(N) * Delta
    a = np.zeros(N)
    b = np.zeros(N)
    c = np.zeros(N)

    # -------------------------------------------------------------------------
    # STEP 2a. INTERNAL NODES, i = 1 ... N-2
    #   Laplacian as "slope of (r^n × slope)":
    #     slope at outer face:  (φ_(i+1) - φ_i) / Δ
    #     slope at inner face:  (φ_i - φ_(i-1)) / Δ
    #     J = r^n × slope, evaluated at each face (r_(i+½) and r_(i-½))
    #     ∇²φ_i ≈ (1/r_i^n) (J_(i+½) - J_(i-½)) / Δ
    #
    #   Substitute into -D∇²φ + Σ φ = (source) and group by φ:
    #     a_i = -D r_(i-½)^n / (r_i^n Δ²)
    #     b_i =  D (r_(i-½)^n + r_(i+½)^n) / (r_i^n Δ²) + Σ
    #     c_i = -D r_(i+½)^n / (r_i^n Δ²)
    #   Σ = ΣR1 for the fast group, Σa2 for the thermal group.
    # -------------------------------------------------------------------------
    for i in range(1, N - 1):
        r_i = r[i]
        r_minus = r[i] - Delta / 2   # inner face, r_(i-½)
        r_plus = r[i] + Delta / 2    # outer face, r_(i+½)

        a[i] = -D * r_minus**n / (r_i**n * Delta**2)
        b[i] = D * (r_minus**n + r_plus**n) / (r_i**n * Delta**2) + Sigma_loss
        c[i] = -D * r_plus**n / (r_i**n * Delta**2)

    # -------------------------------------------------------------------------
    # STEP 2b. CENTER NODE, i = 0
    #
    #   Symmetry BC: -D dφ/dr = 0 at r = 0, for both groups.
    #   Inner face r_(-½) = 0: zero area (n ≥ 1) or zero slope (n = 0),
    #   so there is no inner neighbor: a_0 = 0.
    #
    #   The center cell is the half-cell from 0 to Δ/2, so its volume is
    #     V_0 = (Δ/2)^(n+1) / (n+1)
    #     c_0 = -D (Δ/2)^n / (V_0 Δ) = -2(n+1) D / Δ²
    #     b_0 = -c_0 + Σ               =  2(n+1) D / Δ² + Σ
    #
    #   (Check, n = 1: the hand-derived thermal center node
    #    (D/2 + Σa2 Δ²/8) φ_1 - (D/2) φ_2 = Σs12 (Δ²/8) φ1_1,
    #    divided by V_0 = Δ²/8, gives b_0 = 4D/Δ² + Σa2 and c_0 = -4D/Δ².)
    # -------------------------------------------------------------------------
    V0 = (Delta / 2)**(n + 1) / (n + 1)
    a[0] = 0.0
    c[0] = -D * (Delta / 2)**n / (V0 * Delta)   # = -2(n+1) D / Δ²
    b[0] = -c[0] + Sigma_loss                   # = 2(n+1) D / Δ² + Σ

    # -------------------------------------------------------------------------
    # STEP 2c. OUTER NODE, i = N-1
    #
    #   Zero-flux BC: φ(R) = 0 for both groups, so φ_(N-1) = 0 is KNOWN.
    #   - Node N-1 gets no equation (it is not an unknown).
    #   - Node N-2 still uses the interior equation, but its c term multiplies
    #     φ_(N-1) = 0, so it drops out:
    #       a_(N-2) φ_(N-3) + b_(N-2) φ_(N-2) = (source)_(N-2)
    # -------------------------------------------------------------------------
    c[N - 2] = 0.0   # c_(N-2) multiplies φ_(N-1) = 0
    # a, b, c at i = N-1 stay unused: φ_(N-1) = 0 is not solved for.

    return r, Delta, a, b, c


r, Delta, a1, b1, c1 = finite_difference_coefficients(N, R, n, D1, Sigma_R1)   # fast group
_, _, a2, b2, c2 = finite_difference_coefficients(N, R, n, D2, Sigma_a2)       # thermal group

# Print every node's coefficients for both groups
for group, a, b, c in [("FAST", a1, b1, c1), ("THERMAL", a2, b2, c2)]:
    print(f"\nSTEP 2: Finite-difference coefficients at each node, {group} group")
    print(f"{'i':>3} {'r_i (cm)':>10} {'node':>8} {'a_i':>12} {'b_i':>12} {'c_i':>12}")
    for i in range(N):
        if i == 0:
            source = "center"
        elif i == N - 1:
            source = "edge"
        else:
            source = "interior"
        if i == N - 1:
            print(f"{i:>3} {r[i]:>10.3f} {source:>8} {'φ = 0 (known, no equation)':>38}")
        else:
            print(f"{i:>3} {r[i]:>10.3f} {source:>8} {a[i]:>12.6f} {b[i]:>12.6f} {c[i]:>12.6f}")

print("\nEquations written out (first 2 and last node, both groups):")
for i in [0, 1, N - 2]:
    left = f"({a1[i]:.5f})φ1_{i-1} + " if i > 0 else ""
    right = f" + ({c1[i]:.5f})φ1_{i+1}" if c1[i] != 0 else ""
    print(f"  fast    i = {i:>2}: {left}({b1[i]:.5f})φ1_{i}{right}"
          f" = (1/k)[({nuSigma_f1})φ1_{i} + ({nuSigma_f2})φ2_{i}]")
    left = f"({a2[i]:.5f})φ2_{i-1} + " if i > 0 else ""
    right = f" + ({c2[i]:.5f})φ2_{i+1}" if c2[i] != 0 else ""
    print(f"  thermal i = {i:>2}: {left}({b2[i]:.5f})φ2_{i}{right} = ({Sigma_s12})φ1_{i}")


# =============================================================================
# STEP 3. ASSEMBLE THE MATRICES
# Unknowns are φ_0 ... φ_(N-2) in each group, so each group matrix is (N-1) x (N-1).
# Row i of A1, A2: a_i in column i-1, b_i on the diagonal, c_i in column i+1.
# The last row (i = N-2) has no c term because φ_(N-1) = 0 is known.
#
#   A1 = fast loss matrix (leakage + removal)
#   A2 = thermal loss matrix (leakage + absorption)
#   F1 = νΣf1 on the diagonal, F2 = νΣf2 on the diagonal (fission production)
#   S12 = Σs12 on the diagonal (downscatter into the thermal group)
#
# Stacked as one system, φ = [φ1, φ2]:
#   [ A1    0  ] [φ1]         [ F1  F2 ] [φ1]
#   [ -S12  A2 ] [φ2] = (1/k) [ 0   0  ] [φ2]
# =============================================================================
def assemble_matrices(a, b, c, N):
    """Place one group's Step 2 coefficients into its loss matrix."""
    M = N - 1                   # number of unknowns per group
    A = np.zeros((M, M))        # loss matrix: leakage + absorption/removal
    for i in range(M):
        if i > 0:
            A[i, i - 1] = a[i]
        A[i, i] = b[i]
        if i < M - 1:
            A[i, i + 1] = c[i]
    return A


def build_two_group_system(N, R, n):
    """Steps 2-3 for both groups. Returns r, Δ, A1, A2, F1, F2, S12."""
    r, Delta, a1, b1, c1 = finite_difference_coefficients(N, R, n, D1, Sigma_R1)
    _, _, a2, b2, c2 = finite_difference_coefficients(N, R, n, D2, Sigma_a2)
    M = N - 1
    A1 = assemble_matrices(a1, b1, c1, N)
    A2 = assemble_matrices(a2, b2, c2, N)
    F1 = nuSigma_f1 * np.eye(M)    # fast fission production
    F2 = nuSigma_f2 * np.eye(M)    # thermal fission production
    S12 = Sigma_s12 * np.eye(M)    # downscatter, fast -> thermal
    return r, Delta, A1, A2, F1, F2, S12


r, Delta, A1, A2, F1, F2, S12 = build_two_group_system(N, R, n)
M = N - 1

print("\nMatrix A1, fast (first 4 x 4 corner):")
print(np.array2string(A1[:4, :4], precision=6, suppress_small=True))
print("\nMatrix A2, thermal (first 4 x 4 corner):")
print(np.array2string(A2[:4, :4], precision=6, suppress_small=True))


# =============================================================================
# STEP 4. SOLVE BY POWER ITERATION (same method as the class MATLAB example)
# Start: φ1 = φ2 = [1, 1, ..., 1], k = 1, S = F1 φ1 + F2 φ2
# Each pass (one "neutron generation"):
#   φ1_new = A1^-1 * (1/k_old) * S_old     (fast flux from the old fission source)
#   φ2_new = A2^-1 * S12 * φ1_new          (thermal flux from downscatter)
#   S_new  = F1 φ1_new + F2 φ2_new          (new fission source)
#   k_new  = k_old * sum(S_new) / sum(S_old)
#   flxdiff = RMS change in flux, both groups together
# Stop when flxdiff and the change in k are both below the tolerances in Step 0.
#
# Note: the whole fission source (both groups) stays on the right side, so
# A1 and A2 do not depend on k and never need rebuilding.
# =============================================================================
def power_iteration(A1, A2, F1, F2, S12, keep_history=False):
    """Returns k-eff, fast flux, thermal flux, number of iterations, final flxdiff, and
    (if keep_history) the fluxes and k from every iteration, for the plots and the table."""
    flux1 = np.ones(A1.shape[0])    # initial guess, fast flux at each unknown node
    flux2 = np.ones(A2.shape[0])    # initial guess, thermal flux at each unknown node
    k = 1.0                         # initial guess for k-eff
    S = F1 @ flux1 + F2 @ flux2     # initial fission source
    history1 = [flux1.copy()]       # fast flux at every iteration
    history2 = [flux2.copy()]       # thermal flux at every iteration
    k_history = [k]                 # k-eff at every iteration

    for iteration in range(1, max_iterations + 1):
        oldflux1, oldflux2, oldk, oldS = flux1.copy(), flux2.copy(), k, S.copy()

        flux1 = np.linalg.solve(A1, oldS / oldk)    # fast:    A1 φ1 = (1/k) S
        flux2 = np.linalg.solve(A2, S12 @ flux1)    # thermal: A2 φ2 = Σs12 φ1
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


(k_eff, flux1, flux2, iterations, flxdiff,
 history1, history2, k_history) = power_iteration(A1, A2, F1, F2, S12, keep_history=True)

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
# Stack both groups into one 2(N-1) x 2(N-1) system (see Step 3).
# eig(A, B) solves A v = λ B v, so λ = 1/k.
# B has empty thermal rows, so half of the λ values are infinite; skip those.
# The fundamental mode is the SMALLEST finite λ (largest k). Pick it explicitly.
# =============================================================================
Z = np.zeros((M, M))
A_big = np.block([[A1, Z], [-S12, A2]])
B_big = np.block([[F1, F2], [Z, Z]])

eigenvalues, eigenvectors = eig(A_big, B_big)
lam = np.real(eigenvalues[np.isfinite(eigenvalues)])
lam = lam[lam > 0]
k_value = 1.0 / np.min(lam)

print("\nSTEP 5: Eigenvalue check")
print(f"  k-eff (eig)   = {k_value:.8f}")
print(f"  k_difference  = {(k_eff - k_value) * 1e5:.4f} pcm")


# =============================================================================
# STEP 6. PLOTS (same figures as the class example, one set per group)
# Figure 1: fast flux from every iteration, un-normalized, against node number.
# Figure 2: thermal flux from every iteration, un-normalized, against node number.
# Figure 3: final fast and thermal flux with φ = 0 added at r = R, both divided
#           by the same total so their relative size is kept, plotted against
#           radius, with k-eff written on it.
# =============================================================================
node_numbers = np.arange(1, M + 1)    # 1 ... N-1, like MATLAB's node numbering

for fig_num, group, history in [(1, "Fast", history1), (2, "Thermal", history2)]:
    plt.figure(fig_num, figsize=(7, 4.5))
    colors = plt.cm.viridis(np.linspace(0, 1, len(history)))
    for m, f in enumerate(history):
        plt.plot(node_numbers, f, color=colors[m], linewidth=0.8)
    plt.xlabel("Node Number")
    plt.ylabel("Flux")
    plt.title(f"Iterative Un-normalized {group} Flux")
    plt.text(0.55, 0.85, f"iterations = {iterations}", transform=plt.gca().transAxes)
    plt.text(0.55, 0.78, f"flxdiff = {flxdiff:.4e}", transform=plt.gca().transAxes)
    plt.tight_layout()
    plt.savefig(f"fig{fig_num}_iterative_{group.lower()}_flux.png", dpi=150)

normflux1 = np.append(flux1, 0.0)      # add φ1_(N-1) = 0 at r = R
normflux2 = np.append(flux2, 0.0)      # add φ2_(N-1) = 0 at r = R
total = np.sum(normflux1) + np.sum(normflux2)
normflux1 = normflux1 / total          # normalize: both groups together sum to 1
normflux2 = normflux2 / total

plt.figure(3, figsize=(7, 4.5))
plt.plot(r, normflux1, ":+", markersize=9, label="Fast, φ1")
plt.plot(r, normflux2, ":x", markersize=7, label="Thermal, φ2")
plt.xlabel("Radius, r (cm)")
plt.ylabel("Flux")
plt.title("Normalized Flux")
plt.text(R / 4, max(np.max(normflux1), np.max(normflux2)) / 2, f"k-eff = {k_eff:.4f}")
plt.legend()
plt.tight_layout()
plt.savefig("fig3_normalized_flux.png", dpi=150)


# =============================================================================
# STEP 7. CRITICAL DIMENSION
#
# 7a. Analytical (bare, homogeneous, two-group):
#   k(B²) = νΣf1 / (ΣR1 + D1 B²) + νΣf2 Σs12 / [ (ΣR1 + D1 B²)(Σa2 + D2 B²) ]
#   Critical (k = 1) gives a quadratic in x = Bm²:
#     D1 D2 x² + (D1 Σa2 + D2 ΣR1 - νΣf1 D2) x + (ΣR1 Σa2 - νΣf1 Σa2 - νΣf2 Σs12) = 0
#   Bm² = the positive root.
#   Geometric buckling Bg = j/R, with j the first zero of the flux shape:
#     slab π/2,  cylinder 2.405 (first zero of J0),  sphere π
#   Critical when Bg² = Bm², so R_c = j / Bm
#
# 7b. Numerical criticality search:
# Find the R that makes the program's k-eff = 1, using the same N.
# k-eff grows with R, so use bisection:
#    - start with a radius that is too small (k < 1) and one too large (k > 1)
#    - try the radius halfway between them
#    - if k < 1 the core is too small: move the lower bound up
#    - if k > 1 the core is too big: move the upper bound down
#    - repeat until the two bounds are within 0.001 cm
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
    """Steps 2-4 for a different radius, same n. Returns k-eff."""
    _, _, A1_t, A2_t, F1_t, F2_t, S12_t = build_two_group_system(N_trial, R_trial, n)
    k_t = power_iteration(A1_t, A2_t, F1_t, F2_t, S12_t)[0]
    return k_t


R_low, R_high = 10.0, 1000.0    # k < 1 at 10 cm, k > 1 at 1000 cm (checked below)
print(f"\nSTEP 7b: Criticality search, N = {N}")
if keff_for_radius(R_high) < 1.0:
    print(f"  k-eff < 1 even at R = {R_high} cm (k-infinity = {k_inf:.4f}); no critical radius.")
else:
    print(f"{'trial':>6} {'R (cm)':>12} {'k-eff':>14}  result")
    trial = 0
    while R_high - R_low > 0.001:
        trial += 1
        R_mid = (R_low + R_high) / 2
        k_mid = keff_for_radius(R_mid)
        if k_mid < 1.0:
            R_low = R_mid
            result = "subcritical, make it bigger"
        else:
            R_high = R_mid
            result = "supercritical, make it smaller"
        print(f"{trial:>6} {R_mid:>12.4f} {k_mid:>14.8f}  {result}")

    R_c_numerical = (R_low + R_high) / 2
    k_at_R_c_analytic = keff_for_radius(R_c_analytic)

    print("\nCritical dimension results")
    print(f"  Numerical critical radius (N = {N}) = {R_c_numerical:.4f} cm")
    print(f"  Analytical critical radius        = {R_c_analytic:.4f} cm")
    print(f"  Difference                        = {R_c_numerical - R_c_analytic:.4f} cm")
    print(f"  k-eff from the program at analytical R_c = {k_at_R_c_analytic:.8f}"
          f"  ({(k_at_R_c_analytic - 1) * 1e5:.2f} pcm from 1)")


# =============================================================================
# STEP 8. k-eff AT THE ANALYTICAL CRITICAL RADIUS FOR SEVERAL N
# If the finite-difference equations are right, k-eff should approach 1
# as N grows (smaller node spacing Δ).
# =============================================================================
print(f"\nSTEP 8: k-eff at R_c = {R_c_analytic:.4f} cm for several N")
print(f"{'N':>6} {'Δ (cm)':>10} {'k-eff':>14} {'k-eff - 1 (pcm)':>18}")
for N_test in [5, 11, 16, 21, 41, 81]:
    Delta_t = R_c_analytic / (N_test - 1)
    k_t = keff_for_radius(R_c_analytic, N_test)
    print(f"{N_test:>6} {Delta_t:>10.4f} {k_t:>14.8f} {(k_t - 1) * 1e5:>18.3f}")

plt.show()
