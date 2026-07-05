"""
qift.reporting  –  Part V: Generowanie raportów i wykresów
===========================================================
Zawiera:
  • save_results()   – zapis wyników do plików CSV i macierzy numpy
  • export_tsv()     – eksport danych wejściowych jako TSV
  • make_plots()     – zestaw wykresów analitycznych (plot_01..plot_08)
  • _run_label()     – etykieta biegu do nazw plików
"""

from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Etykieta biegu
# ---------------------------------------------------------------------------

def _run_label(config: dict) -> str:
    """Krótka etykieta biegu (liczba klas) do nazw plików."""
    n = len(config.get('class_definition', {}))
    return f"{n}classes"


# ---------------------------------------------------------------------------
# Zapis wyników
# ---------------------------------------------------------------------------

def save_results(
    data: pd.DataFrame,
    anomalies: pd.DataFrame | None,
    class_profiles: pd.DataFrame | None,
    class_hypothesis_overview: pd.DataFrame | None,
    outlier_profile_df: pd.DataFrame | None,
    Psi: np.ndarray,
    class_rhos: dict,
    class_ground_states: dict,
    features: list[str],
    config: dict,
    energy_level_stats: pd.DataFrame | None = None,
    output_dir: str = 'output',
) -> None:
    """
    Zapisuje wszystkie wyniki do katalogu `output_dir`.

    Pliki CSV:
      qift_results_*           – główne wyniki (wszystkie rekordy)
      qift_8q_data_*           – dane wejściowe + s_* (TSV)
      qift_anomalies_*         – anomalie
      qift_class_profile_*     – profil klas
      qift_hypothesis_overview_* – przegląd hipotez
      qift_outliers_*          – profile outlierów
      qift_energy_level_stats_* – statystyki poziomów energetycznych

    Pliki numpy (.npy):
      qift_quantum_states_*         – macierz Psi
      qift_density_operator_class_* – macierze gęstości ρ
      qift_ground_state_class_*     – stany podstawowe φ₀
    """
    print("=" * 80)
    print("CZĘŚĆ V: ZAPIS WYNIKÓW")
    print("=" * 80)

    os.makedirs(output_dir, exist_ok=True)
    tag = _run_label(config)

    def _save(df: pd.DataFrame, fname: str, sep: str = ',') -> None:
        path = os.path.join(output_dir, fname)
        df.to_csv(path, index=False, sep=sep, encoding='utf-8')
        print(f"  ✓ {path}")

    # Kolumny do głównego raportu
    result_cols = (
        [c for c in ['year', 'voivodeship_code', 'voivodeship_name',
                     'class_id', 'class_label', 'assigned_ground_state',
                     'F_ground_max', 'class_resonance_self', 'E_energy',
                     'is_class_consistent', 'energy_level_idx',
                     'energy_level_label', 'energy_level_energy', 'energy_level_overlap']
         if c in data.columns]
        + [c for c in features if c in data.columns]
    )
    _save(data[result_cols], f'qift_results_{tag}.csv')

    # TSV z danymi do analizy
    z_features = [f's_{c}' for c in features]
    tsv_cols = (
        [c for c in ['year', 'voivodeship_code', 'voivodeship_name',
                     'class_id', 'class_label'] if c in data.columns]
        + [c for c in features if c in data.columns]
        + [c for c in z_features if c in data.columns]
    )
    _save(data[tsv_cols], f'qift_8q_data_{tag}.csv', sep='\t')

    # Anomalie
    if anomalies is not None and len(anomalies) > 0:
        extra = [c for c in [
            'anomaly_flag_low_fidelity', 'anomaly_flag_high_energy', 'anomaly_flag_joint',
            'core_flag_high_fidelity', 'core_flag_low_energy', 'core_flag_joint'
        ] if c in anomalies.columns]
        an_cols = [c for c in result_cols if c in anomalies.columns] + extra
        _save(anomalies[an_cols], f'qift_anomalies_{tag}.csv')

    if class_profiles is not None:
        _save(class_profiles, f'qift_class_profile_{tag}.csv')

    if class_hypothesis_overview is not None:
        _save(class_hypothesis_overview, f'qift_hypothesis_overview_{tag}.csv')

    if outlier_profile_df is not None and len(outlier_profile_df) > 0:
        _save(outlier_profile_df, f'qift_outliers_vs_ground_state_{tag}.csv')

    if energy_level_stats is not None and len(energy_level_stats) > 0:
        _save(energy_level_stats, f'qift_energy_level_stats_{tag}.csv')

    # Macierze numpy
    np.save(os.path.join(output_dir, f'qift_quantum_states_{tag}.npy'), Psi)
    for cid, rho in class_rhos.items():
        np.save(os.path.join(output_dir, f'qift_density_operator_class_{cid}_{tag}.npy'), rho)
    for cid, psi0 in class_ground_states.items():
        np.save(os.path.join(output_dir, f'qift_ground_state_class_{cid}_{tag}.npy'), psi0)

    print()


# ---------------------------------------------------------------------------
# Wykresy
# ---------------------------------------------------------------------------

def make_plots(
    data: pd.DataFrame,
    Psi: np.ndarray,
    class_spectral_info: dict,
    config: dict,
    output_dir: str = 'output',
) -> None:
    """
    Generuje wykresy wynikowe i zapisuje do `output_dir`.

    Plot 01 – rozkład norm wektorów stanu
    Plot 02 – widmo operatora gęstości
    Plot 03 – dystrybucja rezonansu (F_ground_max)
    Plot 04 – poziomy energii, mass gap i przypisanie rekordów (oś X = rok)
    Plot 05 – mapa energia vs rezonans (scatter)
    Plot 06 – timeline F_ground_max per województwo
    Plot 07 – timeline E_energy per województwo
    Plot 08 – scatter dwóch pierwszych cech (fallback: hot_days vs forest_share)
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    tag       = _run_label(config)
    class_ids = sorted(data['class_id'].unique())
    n_classes = len(class_ids)
    cid_label = {cid: data.loc[data['class_id'] == cid, 'class_label'].iloc[0]
                 for cid in class_ids}
    _palette  = plt.cm.tab10.colors if n_classes <= 10 else plt.cm.tab20.colors
    cid_color = {cid: _palette[i % len(_palette)] for i, cid in enumerate(class_ids)}

    features = config.get('features', [])

    def _grid_shape(n: int) -> tuple[int, int]:
        ncols = min(n, 4)
        return math.ceil(n / ncols), ncols

    def _get_bins(values):
        values = np.asarray(values, dtype=float)
        vstd   = float(np.std(values))
        if vstd < 1e-12:
            center = float(np.mean(values))
            return np.linspace(center - 1e-12, center + 1e-12, 11), (center - 5e-12, center + 5e-12)
        return min(30, max(10, int(np.sqrt(len(values))))), None

    def _subplots_row(n: int, h: int = 5, sharey: bool = True):
        nrows, ncols = _grid_shape(n)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, h * nrows),
                                 sharey=sharey, squeeze=False)
        flat = axes.flatten()
        for ax in flat[n:]:
            ax.set_visible(False)
        return fig, flat[:n]

    def _savefig(fname: str) -> None:
        path = os.path.join(output_dir, fname)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  ✓ {path}")

    # --- Plot 01: normy wektorów stanu ---
    fig, axes = _subplots_row(n_classes)
    for ax, cid in zip(axes, class_ids):
        sub   = data[data['class_id'] == cid]
        norms = np.linalg.norm(Psi[sub.index.to_numpy()], axis=1)
        bins, xlim = _get_bins(norms)
        ax.hist(norms, bins=bins, color=cid_color[cid], edgecolor="black", alpha=0.8)
        ax.axvline(norms.mean(), color="red", linestyle="--", linewidth=2,
                   label=f"Śr.={norms.mean():.8f}")
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_title(f"Klasa {cid}: {cid_label[cid]}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Norma stanu")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Liczba obserwacji")
    fig.suptitle("Rozkład norm wektorów stanu", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _savefig(f"plot_01_state_norms_{tag}.png")

    # --- Plot 02: widmo operatora gęstości ---
    fig, axes = _subplots_row(n_classes)
    for ax, cid in zip(axes, class_ids):
        eigs = np.sort(class_spectral_info[cid]['eigvals'])[::-1]
        ax.plot(np.arange(1, len(eigs) + 1), eigs, marker="o", markersize=2,
                linewidth=1.0, color=cid_color[cid])
        ax.set_title(f"Klasa {cid}: {cid_label[cid]}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Indeks wartości własnej")
    axes[0].set_ylabel("Wartość własna ρ")
    fig.suptitle("Widmo operatora gęstości", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _savefig(f"plot_02_density_spectrum_{tag}.png")

    # --- Plot 03: dystrybucja F_ground_max ---
    fig, axes = _subplots_row(n_classes)
    for ax, cid in zip(axes, class_ids):
        sub   = data[data['class_id'] == cid]
        vals  = sub['F_ground_max'].to_numpy()
        q_low = sub['class_low_fidelity_threshold'].iloc[0]
        ax.hist(vals, bins=30, color=cid_color[cid], edgecolor="black", alpha=0.8)
        ax.axvline(np.mean(vals),   color="red",    linestyle="--",  linewidth=2,
                   label=f"Śr.={np.mean(vals):.4f}")
        ax.axvline(np.median(vals), color="black",  linestyle=":",   linewidth=2,
                   label=f"Med.={np.median(vals):.4f}")
        ax.axvline(q_low,           color="crimson", linestyle="-.", linewidth=2,
                   label=f"Próg={q_low:.4f}")
        ax.set_title(f"Klasa {cid}: {cid_label[cid]}", fontsize=11, fontweight="bold")
        ax.set_xlabel("F_ground_max")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Liczba obserwacji")
    fig.suptitle("Dystrybucja maksymalnego rezonansu", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _savefig(f"plot_03_fidelity_dist_{tag}.png")

    # --- Plot 04: poziomy energii ---
    coverage_plot = float(config.get('energy_coverage_threshold_plot', 0.99))
    level_palette = ['#7f7f7f', '#d62728', '#1f77b4', '#2ca02c',
                     '#9467bd', '#ff7f0e', '#8c564b', '#e377c2']
    fig, axes = _subplots_row(n_classes, h=6, sharey=False)
    for ax, cid in zip(axes, class_ids):
        spec     = class_spectral_info[cid]
        cumsum   = spec['cumulative_mass']
        n_keep   = int(np.searchsorted(cumsum, coverage_plot)) + 1
        energies = spec['E_all'][:n_keep]
        sub      = data[data['class_id'] == cid].copy().sort_values('year') \
                   if 'year' in data.columns else data[data['class_id'] == cid].copy()

        year_min = int(sub['year'].min()) if 'year' in sub.columns else 0
        year_max = int(sub['year'].max()) if 'year' in sub.columns else 1
        x_pad    = max(1, int(round(0.03 * (year_max - year_min + 1))))
        text_x   = year_max + x_pad * 0.8

        for k, energy in enumerate(energies):
            color = level_palette[k % len(level_palette)]
            ax.hlines(energy, xmin=year_min - 0.3, xmax=year_max + 0.3,
                      color=color, linewidth=2.0, alpha=0.85, zorder=1)
            sub_k = sub[sub['energy_level_idx'] == k]
            if len(sub_k) > 0:
                rng    = np.random.default_rng(42 + cid + k)
                jitter = rng.normal(0, 0.06, size=len(sub_k))
                xvals  = sub_k['year'].to_numpy(dtype=float) + jitter \
                         if 'year' in sub_k.columns else np.arange(len(sub_k), dtype=float)
                yvals  = sub_k['E_energy'].to_numpy(dtype=float)
                ax.scatter(xvals, yvals, s=30, color=color, alpha=0.72,
                           edgecolors='black', linewidths=0.25, zorder=3)
                sharpness    = np.nanmean(sub_k['energy_level_overlap'])
                local_spread = np.nanstd(yvals)
                ax.text(text_x, energy,
                        f"E{k}={energy:.3f} | n={len(sub_k)} | λ={spec['eigvals'][k]:.3f}\n"
                        f"mass={cumsum[k]:.3f} | overlap={sharpness:.3f} | spread={local_spread:.3f}",
                        fontsize=8, va='center', color=color)
            else:
                ax.text(text_x, energy,
                        f"E{k}={energy:.3f} | n=0 | λ={spec['eigvals'][k]:.3f} | mass={cumsum[k]:.3f}",
                        fontsize=8, va='center', color=color)

        ax.set_xlim(year_min - 0.5, year_max + 2.5 * x_pad)
        ax.set_title(f"Klasa {cid}: {cid_label[cid]}\npoziomy do {coverage_plot*100:.1f}% masy",
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('Rok' if 'year' in data.columns else 'Indeks')
        ax.set_ylabel('Energia')
        ax.grid(True, axis='both', alpha=0.25)

    fig.suptitle('Poziomy energii i przypisanie rekordów', fontsize=14, fontweight='bold')
    plt.tight_layout()
    _savefig(f"plot_04_energy_levels_{tag}.png")

    # --- Plot 05: energia vs rezonans ---
    fig, axes = _subplots_row(n_classes, sharey=False)
    for ax, cid in zip(axes, class_ids):
        sub      = data[data['class_id'] == cid].copy()
        out_mask = sub['anomaly_flag_joint'].fillna(False) if 'anomaly_flag_joint' in sub.columns else pd.Series(False, index=sub.index)
        qF       = sub['class_low_fidelity_threshold'].iloc[0] if 'class_low_fidelity_threshold' in sub.columns else sub['F_ground_max'].quantile(0.1)
        qE       = sub['class_high_energy_threshold'].iloc[0]  if 'class_high_energy_threshold' in sub.columns else sub['E_energy'].quantile(0.9)
        x_min, x_max = sub['F_ground_max'].min(), sub['F_ground_max'].max()
        y_max        = sub['E_energy'].max()
        ax.axvspan(x_min, qF, color="lightgray",  alpha=0.12, zorder=0)
        ax.axhspan(qE, y_max, color="lightcoral", alpha=0.10, zorder=0)
        ax.axvline(qF, color="gray", linestyle="--", linewidth=1.5, alpha=0.9, zorder=1)
        ax.axhline(qE, color="gray", linestyle="--", linewidth=1.5, alpha=0.9, zorder=1)
        sub_ok  = sub[~out_mask]
        sub_out = sub[out_mask]
        if len(sub_ok) > 0:
            ax.scatter(sub_ok['F_ground_max'], sub_ok['E_energy'],
                       s=50, c=[cid_color[cid]], alpha=0.72,
                       edgecolors="black", linewidths=0.35, zorder=2)
        if len(sub_out) > 0:
            ax.scatter(sub_out['F_ground_max'], sub_out['E_energy'],
                       s=90, c=[cid_color[cid]], alpha=0.98,
                       edgecolors="red", linewidths=1.8, zorder=4)
        ax.set_title(f"Klasa {cid}: {cid_label[cid]}", fontsize=11, fontweight="bold")
        ax.set_xlabel("F_ground_max")
        ax.set_ylabel("E_energy")
        ax.grid(True, alpha=0.25)
    fig.suptitle("Mapa energii i rezonansu", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _savefig(f"plot_05_energy_vs_fidelity_{tag}.png")

    # --- Plots 06 & 07: timeline per województwo ---
    if 'voivodeship_name' in data.columns and 'year' in data.columns:
        for plot_num, (y_col, y_label, title_prefix) in enumerate([
            ('F_ground_max', 'F_ground_max', 'Timeline rezonansu'),
            ('E_energy',     'E_energy',     'Timeline energii'),
        ], start=6):
            for cid in class_ids:
                sub_cls = data[data['class_id'] == cid].copy()
                regions = sorted(sub_cls['voivodeship_name'].dropna().unique())
                n_reg   = len(regions)
                if n_reg == 0:
                    continue
                nrows, ncols = _grid_shape(n_reg)
                fig, axg = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                                        sharex=True, sharey=True, squeeze=False)
                flat_axg = axg.flatten()
                for ax in flat_axg[n_reg:]:
                    ax.set_visible(False)
                for ax, region in zip(flat_axg, regions):
                    sub_r = sub_cls[sub_cls['voivodeship_name'] == region].sort_values('year')
                    ax.plot(sub_r['year'], sub_r[y_col], color=cid_color[cid], marker='o', linewidth=1.8)
                    if 'anomaly_flag_joint' in sub_r.columns:
                        out_r = sub_r[sub_r['anomaly_flag_joint']]
                        if len(out_r) > 0:
                            ax.scatter(out_r['year'], out_r[y_col], s=90, color='gold',
                                       edgecolors='red', linewidths=1.5, zorder=5)
                    ax.set_title(region, fontsize=9, fontweight='bold')
                    ax.tick_params(axis='x', rotation=45)
                    ax.grid(True, alpha=0.25)
                fig.suptitle(f'{title_prefix} – klasa {cid} [{cid_label[cid]}]',
                             fontsize=13, fontweight='bold')
                fig.text(0.5,  0.02, 'Rok',    ha='center', fontsize=11)
                fig.text(0.02, 0.5,  y_label,  va='center', rotation='vertical', fontsize=11)
                plt.tight_layout(rect=[0.04, 0.04, 1, 0.96])
                _savefig(f'plot_0{plot_num}_{y_col}_class{cid}_{tag}.png')

    # --- Plot 08: dwie pierwsze cechy lub hot_days vs forest_share ---
    has_hd = 'hot_days_over_30' in data.columns and 'forest_share_percent' in data.columns
    x_col8 = 'hot_days_over_30'   if has_hd else (features[0] if len(features) >= 1 else None)
    y_col8 = 'forest_share_percent' if has_hd else (features[1] if len(features) >= 2 else None)

    if x_col8 and y_col8:
        fig, ax = plt.subplots(figsize=(10, 6))
        for cid in class_ids:
            sub      = data[data['class_id'] == cid].copy()
            out_mask = sub['anomaly_flag_joint'].fillna(False) if 'anomaly_flag_joint' in sub.columns else pd.Series(False, index=sub.index)
            ax.scatter(sub.loc[~out_mask, x_col8], sub.loc[~out_mask, y_col8],
                       s=40, c=[cid_color[cid]], alpha=0.65,
                       edgecolors='black', linewidths=0.3, label=cid_label[cid], zorder=2)
            if out_mask.sum() > 0:
                ax.scatter(sub.loc[out_mask, x_col8], sub.loc[out_mask, y_col8],
                           s=80, c=[cid_color[cid]], alpha=0.95,
                           edgecolors='red', linewidths=1.8, zorder=4)
        ax.set_xlabel(x_col8, fontsize=12)
        ax.set_ylabel(y_col8, fontsize=12)
        ax.set_title(f'{x_col8} vs {y_col8} (anomalie = czerwona obwódka)',
                     fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        _savefig(f'plot_08_feature_scatter_{tag}.png')

    print(f"\n✓ Wykresy zapisano w: {output_dir}/")
