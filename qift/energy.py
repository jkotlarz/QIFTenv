"""
qift.energy  –  Part IV: Oszacowanie energii i fidelity
=========================================================
Zawiera:
  • detect_anomalies()       – wykrywanie outlierów (niski F + wysoka E)
  • build_outlier_profiles() – czym outliery różnią się od ground state
  • run_hypotheses()         – trendy roczne, korelacje, przegląd klas
  • _corr_report()           – korelacja Spearmana / Pearsona
  • _yearly_trend()          – regresja trendu rocznego
  • _compare_anomalies()     – test t anomalie vs reszta
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Wykrywanie anomalii
# ---------------------------------------------------------------------------

def detect_anomalies(
    data: pd.DataFrame,
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Oznacza anomalie jako rekordy z:
      • F_ground_max ≤ percentyl anomaly_percentile_low  (niski rezonans)
      • E_energy     ≥ percentyl anomaly_percentile_high (wysoka energia)
    Warunki muszą być spełnione ŁĄCZNIE.
    Działa dla dowolnej liczby klas.

    Returns
    -------
    data      – pd.DataFrame z flagami anomalii i progami
    anomalies – podzbiór rekordów z anomaly_flag_joint = True
    """
    print("=" * 80)
    print("CZĘŚĆ IV: WYKRYWANIE ANOMALII (niski F + wysoka E)")
    print("=" * 80)

    p_lo = config.get('anomaly_percentile_low', 0.1)
    p_hi = config.get('anomaly_percentile_high', 0.9)

    flag_cols = (
        'anomaly_flag_low_fidelity', 'anomaly_flag_high_energy', 'anomaly_flag_joint',
        'core_flag_high_fidelity', 'core_flag_low_energy', 'core_flag_joint',
    )
    thr_cols = (
        'class_low_fidelity_threshold', 'class_high_fidelity_threshold',
        'class_high_energy_threshold',  'class_low_energy_threshold',
    )
    subset = data.copy()
    for col in flag_cols:
        subset[col] = False
    for col in thr_cols:
        subset[col] = np.nan

    for cid in sorted(subset['class_id'].unique()):
        mask = subset['class_id'] == cid
        sub  = subset.loc[mask]

        q_f_lo = sub['F_ground_max'].quantile(p_lo)
        q_f_hi = sub['F_ground_max'].quantile(p_hi)
        q_e_hi = sub['E_energy'].quantile(p_hi)
        q_e_lo = sub['E_energy'].quantile(p_lo)

        subset.loc[mask, 'anomaly_flag_low_fidelity'] = subset.loc[mask, 'F_ground_max'] <= q_f_lo
        subset.loc[mask, 'anomaly_flag_high_energy']  = subset.loc[mask, 'E_energy']     >= q_e_hi
        subset.loc[mask, 'anomaly_flag_joint'] = (
            subset.loc[mask, 'anomaly_flag_low_fidelity'] &
            subset.loc[mask, 'anomaly_flag_high_energy']
        )
        subset.loc[mask, 'core_flag_high_fidelity'] = subset.loc[mask, 'F_ground_max'] >= q_f_hi
        subset.loc[mask, 'core_flag_low_energy']    = subset.loc[mask, 'E_energy']     <= q_e_lo
        subset.loc[mask, 'core_flag_joint'] = (
            subset.loc[mask, 'core_flag_high_fidelity'] &
            subset.loc[mask, 'core_flag_low_energy']
        )
        subset.loc[mask, 'class_low_fidelity_threshold']  = q_f_lo
        subset.loc[mask, 'class_high_fidelity_threshold'] = q_f_hi
        subset.loc[mask, 'class_high_energy_threshold']   = q_e_hi
        subset.loc[mask, 'class_low_energy_threshold']    = q_e_lo

        label = sub['class_label'].iloc[0]
        n_an  = int(subset.loc[mask, 'anomaly_flag_joint'].sum())
        print(f"  Klasa {cid} [{label}] | F-próg={q_f_lo:.4f} | E-próg={q_e_hi:.4f} | anomalie={n_an}")

    data      = subset.sort_index()
    anomalies = data[data['anomaly_flag_joint']].copy()
    print(f"\n✓ Łączna liczba anomalii: {len(anomalies)} ({100*len(anomalies)/max(len(data),1):.1f}%)")
    print(f"✓ Definicja: F ≤ {p_lo*100:.0f}% percentyla AND E ≥ {p_hi*100:.0f}% percentyla klasy.")
    print()
    return data, anomalies


# ---------------------------------------------------------------------------
# Profile outlierów
# ---------------------------------------------------------------------------

def build_outlier_profiles(
    anomalies: pd.DataFrame,
    class_profiles: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """
    Oblicza, czym outliery różnią się od profilu ground state swojej klasy.
    Zwraca DataFrame z różnicami bezwzględnymi i standaryzowanymi (z-score).

    Parameters
    ----------
    anomalies      : pd.DataFrame – podzbiór rekordów z anomaly_flag_joint=True
    class_profiles : pd.DataFrame – profil każdej klasy (z kolumnami class_mean_*, class_std_*)
    features       : list[str]    – surowe nazwy cech
    """
    print("=" * 80)
    print("CZĘŚĆ IV (cd.): PROFILE OUTLIERÓW vs GROUND STATE")
    print("=" * 80)

    if anomalies is None or len(anomalies) == 0:
        print("Brak anomalii do analizy.\n")
        return pd.DataFrame()

    class_profile_map = class_profiles.set_index('class_id')
    rows = []

    for _, row in anomalies.iterrows():
        rec = {
            'year':                         row.get('year', np.nan),
            'voivodeship_name':             row.get('voivodeship_name', ''),
            'class_id':                     row['class_id'],
            'class_label':                  row['class_label'],
            'assigned_ground_state':        row.get('assigned_ground_state', np.nan),
            'E_energy':                     row['E_energy'],
            'F_ground_max':                 row['F_ground_max'],
            'class_resonance_self':         row.get('class_resonance_self', np.nan),
            'anomaly_flag_low_fidelity':    row['anomaly_flag_low_fidelity'],
            'anomaly_flag_high_energy':     row['anomaly_flag_high_energy'],
            'anomaly_flag_joint':           row['anomaly_flag_joint'],
            'class_low_fidelity_threshold': row.get('class_low_fidelity_threshold', np.nan),
            'class_high_energy_threshold':  row.get('class_high_energy_threshold', np.nan),
        }
        abs_diffs, z_diffs = {}, {}
        for feat in features:
            if feat not in row.index or f'class_mean_{feat}' not in class_profile_map.columns:
                continue
            c_mean = class_profile_map.loc[row['class_id'], f'class_mean_{feat}']
            c_std  = class_profile_map.loc[row['class_id'], f'class_std_{feat}']
            diff   = row[feat] - c_mean
            zdiff  = diff / c_std if pd.notnull(c_std) and c_std > 0 else np.nan
            rec[f'diff_{feat}']  = diff
            rec[f'zdiff_{feat}'] = zdiff
            abs_diffs[feat]      = abs(diff)
            z_diffs[feat]        = abs(zdiff) if pd.notnull(zdiff) else -np.inf

        top_abs = sorted(abs_diffs.items(), key=lambda x: x[1], reverse=True)[:3]
        top_z   = sorted(z_diffs.items(),   key=lambda x: x[1], reverse=True)[:3]
        rec['top3_abs_diff_features'] = '; '.join(f"{k}:{v:.3f}" for k, v in top_abs)
        rec['top3_z_diff_features']   = '; '.join(
            f"{k}:{v:.3f}" for k, v in top_z if v != -np.inf
        )
        rows.append(rec)

    result = pd.DataFrame(rows)
    print(result.head(20).to_string(index=False))
    print()
    return result


# ---------------------------------------------------------------------------
# Analiza hipotez
# ---------------------------------------------------------------------------

def run_hypotheses(
    data: pd.DataFrame,
    anomalies: pd.DataFrame,
    class_spectral_info: dict,
    class_profiles: pd.DataFrame,
    corr_pairs: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """
    Analizuje hipotezy dla wszystkich klas:
      H1 – trendy roczne i korelacje rezonansu z cechami.

    Parameters
    ----------
    data               : pd.DataFrame
    anomalies          : pd.DataFrame (może być pusty)
    class_spectral_info: dict
    class_profiles     : pd.DataFrame
    corr_pairs         : list of (x_col, y_col) do korelacji z F_ground_max.
                         Domyślnie: wszystkie cechy z config (jeśli dostępne).

    Returns
    -------
    pd.DataFrame – zbiorcza charakterystyka klas
    """
    print("=" * 80)
    print("CZĘŚĆ IV (hipotezy): TRENDY I KORELACJE")
    print("=" * 80)

    an = anomalies if (anomalies is not None and len(anomalies) > 0) else pd.DataFrame()

    # Domyślne pary korelacji: numeryczne kolumny vs F_ground_max
    if corr_pairs is None:
        numeric_cols = data.select_dtypes(include='number').columns.tolist()
        skip = {'year', 'class_id', 'assigned_ground_state',
                'F_ground_max', 'class_resonance_self', 'E_energy',
                'energy_level_idx', 'energy_level_energy', 'energy_level_overlap'}
        corr_pairs = [(c, 'F_ground_max') for c in numeric_cols if c not in skip]

    for cid in sorted(data['class_id'].unique()):
        sub   = data[data['class_id'] == cid]
        label = sub['class_label'].iloc[0]
        print(f"H1. Klasa {cid} [{label}]")
        print("-" * 60)
        print(f"  Średni F_ground_max  = {sub['F_ground_max'].mean():.4f}")
        print(f"  Mediana F_ground_max = {sub['F_ground_max'].median():.4f}")
        if 'year' in sub.columns:
            _yearly_trend(sub, 'F_ground_max', f'F_ground_max ({label})')
        for x_col, y_col in corr_pairs:
            if x_col in sub.columns and y_col in sub.columns:
                _corr_report(sub, x_col, y_col, label=f"  {label} – ")
        print()

    rows = []
    for cid, spec in class_spectral_info.items():
        label = class_profiles.loc[class_profiles['class_id'] == cid, 'class_label'].iloc[0]
        n_obs = int((data['class_id'] == cid).sum())
        rows.append(dict(
            class_id            = cid,
            class_label         = label,
            n_obs               = n_obs,
            n_regions           = (int(data.loc[data['class_id'] == cid, 'voivodeship_name'].nunique())
                                   if 'voivodeship_name' in data.columns else np.nan),
            mean_F_ground_max   = data.loc[data['class_id'] == cid, 'F_ground_max'].mean(),
            median_F_ground_max = data.loc[data['class_id'] == cid, 'F_ground_max'].median(),
            anomaly_rate        = (0.0 if n_obs == 0
                                   else len(an.loc[an['class_id'] == cid]) / n_obs
                                   if 'class_id' in an.columns else 0.0),
            E0                  = spec['E0'],
            E1                  = spec['E1'],
            mass_gap            = spec['mass_gap'],
        ))

    overview = pd.DataFrame(rows)
    print(overview.to_string(index=False))
    print()
    return overview


# ---------------------------------------------------------------------------
# Narzędzia statystyczne
# ---------------------------------------------------------------------------

def _corr_report(
    dfx: pd.DataFrame,
    x: str,
    y: str,
    method: str = "spearman",
    label: str = "",
) -> tuple | None:
    """Korelacja Spearmana / Pearsona z raportem na stdout."""
    sub = dfx[[x, y]].dropna()
    if len(sub) < 10:
        return None
    func = stats.spearmanr if method == "spearman" else stats.pearsonr
    r, p = func(sub[x], sub[y])
    print(f"{label}{method.title()}({x}, {y}) = {r:.4f}, p = {p:.4g}, n = {len(sub)}")
    return r, p


def _yearly_trend(
    dfx: pd.DataFrame,
    var: str,
    label: str | None = None,
) -> tuple | None:
    """Regresja liniowa trendu rocznego zmiennej `var`."""
    tmp = dfx[["year", var]].dropna()
    if tmp["year"].nunique() < 3:
        return None
    agg = tmp.groupby("year")[var].mean().reset_index()
    slope, _, r, p, _ = stats.linregress(agg["year"], agg[var])
    print(f"  Trend {label or var}: slope={slope:.4f}/rok, r={r:.4f}, p={p:.4g}")
    return slope, r, p


def _compare_anomalies(
    dfx: pd.DataFrame,
    an: pd.DataFrame,
    var: str,
    label: str = "",
) -> tuple | None:
    """Test t (Welch) anomalie vs reszta dla zmiennej `var`."""
    if len(an) < 5:
        return None
    rest   = dfx.loc[~dfx.index.isin(an.index), var].dropna()
    an_var = an[var].dropna()
    if len(rest) < 3 or len(an_var) < 3:
        return None
    a, b = an_var.mean(), rest.mean()
    _, p = stats.ttest_ind(an_var, rest, equal_var=False)
    print(f"{label}{var}: anomalie={a:.4f}, reszta={b:.4f}, diff={a-b:.4f}, p={p:.4g}")
    return a, b, p
