"Add Group 2 water gap optimization"

# =============================================================================
# STEP 12. GROUP 2 DESIGN OPTIMIZATION: interior water gap (Region 3)
#   Goal: maximize thermal flux in the interior water (flux trap) while the
#   core stays critical (k = 1) at 100 MWth.
#   Only the water gap width changes; the fuel width is found by the same
#   bisection search as Step 11. Rod = 5 cm, outer water = reflector_group2.
#   Paste this at the very bottom of NE470_Proj3_two_group.py.
# =============================================================================
gap_original = group2_water_gap              # Step 0 value (10 cm), kept for comparison
gap_sweep = np.arange(1.0, 15.5, 0.5)        # gap widths tried, cm


def solve_group2_gap(gap):
    """Critical Group 2 core for one water-gap width. Returns a dictionary of results."""
    global group2_water_gap
    group2_water_gap = gap                   # group2_layout reads this value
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
group2_water_gap = gap_original              # put the Step 0 value back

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
