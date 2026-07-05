"""
qift.projection  –  Part III: Rzutowanie danych na eigenstates klas
=====================================================================
Zawiera:
  • regularize_density()           – regularyzacja macierzy gęstości ρ
  • compute_spectral_decomposition() – rozkład spektralny ρ (wartości/wektory własne, E₀, E₁, mass_gap)
  • compute_class_parameters()     – oblicza ρ, φ₀, H, fidelity dla każdej klasy
  • assign_records_to_energy_levels() – rzutowanie rekordów na poziomy energetyczne
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Regularyzacja macierzy gęstości
# ---------------------------------------------------------------------------

def regularize_density(rho: np.ndarray) -> np.ndarray:
    """
    Regularyzuje ρ:
      • usuwa ujemne wartości własne (shift o |λ_min| + ε)
      • normalizuje ślad do 1
    """
    min_eig = np.linalg.eigvalsh(rho).min()
    if min_eig <= 0:
        rho = rho + (1e-6 - min_eig if min_eig < 0 else 1e-6) * np.eye(rho.shape[0])
    return rho / np.trace(rho)


# ---------------------------------------------------------------------------
# Rozkład spektralny
# ---------------------------------------------------------------------------

def compute_spectral_decomposition(
    rho: np.ndarray,
    cumsum_threshold: float = 0.995,
) -> dict:
    """
    Rozkład spektralny macierzy gęstości ρ.

    Returns
    -------
    dict z kluczami:
      eigvals        – wartości własne (malejąco)
      eigvecs        – macierz wektorów własnych (kolumny)
      eigvals_995    – wartości własne pokrywające ≥ cumsum_threshold masy
      eigvecs_995    – odpowiednie wektory własne
      E_all          – energie (−log λ) dla wszystkich stanów
      phi0           – stan podstawowy (najwyższa λ), znormalizowany
      E0             – energia stanu podstawowego
      E1             – energia pierwszego wzbudzonego (nan jeśli tylko 1 stan)
      mass_gap       – E1 − E0
      H              – efektywny hamiltonian  Σ Eₖ |φₖ⟩⟨φₖ|
      cumulative_mass – skumulowana masa widma
    """
    eigvals, eigvecs = np.linalg.eigh(rho)
    eigvals = np.real(eigvals)
    idx = np.argsort(eigvals)[::-1]
    eigvals_s = eigvals[idx]
    eigvecs_s = eigvecs[:, idx]

    cumsum = np.cumsum(eigvals_s) / (eigvals_s.sum() + 1e-30)
    n_keep = int(np.searchsorted(cumsum, cumsum_threshold)) + 1
    eigvals_995 = eigvals_s[:n_keep]
    eigvecs_995 = eigvecs_s[:, :n_keep]

    E_all = -np.log(np.abs(eigvals_s) + 1e-12)
    phi0 = eigvecs_s[:, 0] / (np.linalg.norm(eigvecs_s[:, 0]) + 1e-12)
    E0 = float(E_all[0])
    E1 = float(E_all[1]) if len(E_all) > 1 else float('nan')
    mass_gap = E1 - E0 if np.isfinite(E1) else float('nan')
    H = eigvecs_s @ np.diag(E_all) @ eigvecs_s.conj().T

    return dict(
        eigvals=eigvals_s, eigvecs=eigvecs_s,
        eigvals_995=eigvals_995, eigvecs_995=eigvecs_995,
        E_all=E_all, phi0=phi0, E0=E0, E1=E1,
        mass_gap=mass_gap, H=H, cumulative_mass=cumsum,
    )


# ---------------------------------------------------------------------------
# Parametry klas i rzutowanie na ground state
# ---------------------------------------------------------------------------

def compute_class_parameters(
    data: pd.DataFrame,
    Psi: np.ndarray,
    features: list[str],
    config: dict,
) -> tuple[dict, dict, dict, pd.DataFrame, pd.DataFrame]:
    """
    Dla każdej klasy:
      1. Wyznacza macierz gęstości ρ z obserwacji w latach ground_state_year_min..max.
      2. Rozkłada spektralnie ρ → φ₀, H, E₀, E₁, mass_gap.
      3. Rzutuje WSZYSTKIE rekordy na φ₀ każdej klasy (fidelity F) i oblicza energię E.
      4. Przypisuje każdemu rekordowi klasę o maksymalnym F.

    Parameters
    ----------
    data     : pd.DataFrame (z class_id, class_label, year, voivodeship_name)
    Psi      : np.ndarray, shape (N, 2^n_qubits)
    features : list[str]  – surowe nazwy cech (do statystyk w profilu)
    config   : dict

    Returns
    -------
    class_rhos          : dict[class_id → ρ]
    class_ground_states : dict[class_id → φ₀]
    class_spectral_info : dict[class_id → wynik compute_spectral_decomposition]
    class_profiles      : pd.DataFrame z profilem każdej klasy
    data                : pd.DataFrame z nowymi kolumnami:
                            assigned_ground_state, F_ground_max,
                            class_resonance_self, E_energy, is_class_consistent
    """
    print("=" * 80)
    print("CZĘŚĆ III: RZUTOWANIE NA EIGENSTATES KLAS")
    print("=" * 80)

    year_min  = config.get('ground_state_year_min', 2014)
    year_max  = config.get('ground_state_year_max', 2020)
    threshold = config.get('eigenvalue_cumsum_threshold', 0.995)
    class_ids = sorted(data['class_id'].unique())
    n_classes = len(class_ids)

    class_rhos: dict          = {}
    class_ground_states: dict = {}
    class_spectral_info: dict = {}
    class_rows: list          = []
    F_matrix = np.zeros((len(data), n_classes))
    E_matrix = np.zeros((len(data), n_classes))
    cid_to_col = {cid: col for col, cid in enumerate(class_ids)}

    for cid in class_ids:
        # Obserwacje core (do wyznaczenia ground state)
        if 'year' in data.columns:
            mask_core = (
                (data['class_id'] == cid) &
                (data['year'] >= year_min) &
                (data['year'] <= year_max)
            )
        else:
            mask_core = data['class_id'] == cid

        idx_core = data.index[mask_core].to_numpy()
        if len(idx_core) == 0:
            raise ValueError(
                f"Brak obserwacji dla klasy {cid} w latach {year_min}–{year_max}. "
                "Sprawdź 'ground_state_year_min'/'ground_state_year_max' w CONFIG."
            )

        Psi_core = Psi[idx_core]
        rho      = regularize_density(
            (Psi_core.conj().T @ Psi_core) / float(len(Psi_core))
        )
        spec = compute_spectral_decomposition(rho, cumsum_threshold=threshold)

        class_rhos[cid]          = rho
        class_ground_states[cid] = spec['phi0']
        class_spectral_info[cid] = spec

        col    = cid_to_col[cid]
        phi0   = spec['phi0']
        H      = spec['H']
        # Fidelity: |⟨ψ|φ₀⟩|² dla wszystkich rekordów
        F_all     = np.abs(Psi @ phi0.conj()) ** 2
        # Energia: ⟨ψ|H|ψ⟩
        E_all_obs = np.real(np.einsum("ij,ij->i", (Psi @ H).conj(), Psi))
        F_matrix[:, col] = F_all
        E_matrix[:, col] = E_all_obs

        subset_core = data.loc[idx_core]
        label = subset_core['class_label'].iloc[0]
        row = dict(
            class_id              = cid,
            class_label           = label,
            n_obs_core            = len(subset_core),
            n_regions_core        = (subset_core['voivodeship_name'].nunique()
                                     if 'voivodeship_name' in subset_core.columns else np.nan),
            n_eigvecs_995         = len(spec['eigvals_995']),
            E0                    = spec['E0'],
            E1                    = spec['E1'],
            mass_gap              = spec['mass_gap'],
            mean_fidelity_all     = float(np.mean(F_all)),
            mean_energy_self_core = float(np.mean(E_all_obs[idx_core])),
            min_energy_self_core  = float(np.min(E_all_obs[idx_core])),
            max_energy_self_core  = float(np.max(E_all_obs[idx_core])),
        )
        for feat in features:
            if feat in subset_core.columns:
                row[f"class_mean_{feat}"] = float(subset_core[feat].mean())
                row[f"class_std_{feat}"]  = float(subset_core[feat].std())
        class_rows.append(row)

        print(f"✓ Klasa {cid} [{label}]")
        print(f"  • E0={spec['E0']:.6f} | E1={spec['E1']:.6f} | ΔE={spec['mass_gap']:.6f}")
        print(f"  • Wektory własne (≥{threshold*100:.1f}% masy) = {len(spec['eigvals_995'])}")

    class_profiles = pd.DataFrame(class_rows)

    # Przypisanie każdego rekordu do klasy o maksymalnej fidelity
    best_col = np.argmax(F_matrix, axis=1)
    data = data.copy()
    data['assigned_ground_state'] = np.array(class_ids)[best_col]
    data['F_ground_max']          = np.max(F_matrix, axis=1)
    data['class_resonance_self']  = [
        F_matrix[i, cid_to_col[cid]] for i, cid in enumerate(data['class_id'])
    ]
    data['E_energy'] = [
        E_matrix[i, cid_to_col[cid]]
        for i, cid in enumerate(data['assigned_ground_state'])
    ]
    data['is_class_consistent'] = data['class_id'] == data['assigned_ground_state']

    print()
    return class_rhos, class_ground_states, class_spectral_info, class_profiles, data


# ---------------------------------------------------------------------------
# Przypisanie rekordów do poziomów energetycznych
# ---------------------------------------------------------------------------

def assign_records_to_energy_levels(
    data: pd.DataFrame,
    Psi: np.ndarray,
    class_spectral_info: dict,
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Przypisuje każdy rekord do poziomu energetycznego (E0, E1, E2, …)
    wewnątrz jego klasy, na podstawie projekcji na wektory własne ρ.

    Dodaje do data:
      energy_level_idx, energy_level_label, energy_level_energy, energy_level_overlap

    Returns
    -------
    data             – pd.DataFrame z nowymi kolumnami
    energy_level_stats – pd.DataFrame ze statystykami poziomów
    """
    coverage = float(config.get('energy_coverage_threshold_plot', 0.99))
    rows = []
    data = data.copy()
    data['energy_level_idx']     = -1
    data['energy_level_label']   = 'unassigned'
    data['energy_level_energy']  = np.nan
    data['energy_level_overlap'] = np.nan

    for cid in sorted(data['class_id'].unique()):
        spec   = class_spectral_info[cid]
        cumsum = spec['cumulative_mass']
        n_keep = int(np.searchsorted(cumsum, coverage)) + 1
        energies = spec['E_all'][:n_keep]
        vectors  = spec['eigvecs'][:, :n_keep]

        class_idx = data.index[data['class_id'] == cid].to_numpy()
        Psi_c     = Psi[class_idx]
        overlaps  = np.abs(Psi_c @ vectors.conj()) ** 2
        best_level   = np.argmax(overlaps, axis=1)
        best_overlap = overlaps[np.arange(len(best_level)), best_level]

        data.loc[class_idx, 'energy_level_idx']     = best_level
        data.loc[class_idx, 'energy_level_label']   = [f'E{k}' for k in best_level]
        data.loc[class_idx, 'energy_level_energy']  = energies[best_level]
        data.loc[class_idx, 'energy_level_overlap'] = best_overlap

        label = data.loc[class_idx, 'class_label'].iloc[0]
        for k in range(n_keep):
            mask_local = best_level == k
            n_obs = int(mask_local.sum())
            frac  = n_obs / max(len(best_level), 1)
            probs = overlaps[:, k]
            rows.append({
                'class_id':               cid,
                'class_label':            label,
                'energy_level_idx':       k,
                'energy_level_label':     f'E{k}',
                'energy_value':           energies[k],
                'eigenvalue_weight':      spec['eigvals'][k],
                'cumulative_mass_to_level': cumsum[k],
                'n_obs_assigned':         n_obs,
                'share_obs_assigned':     frac,
                'mean_overlap':           float(np.mean(probs)),
                'std_overlap':            float(np.std(probs)),
                'max_overlap':            float(np.max(probs)),
                'cluster_tightness':      (float(np.mean(1.0 - probs[mask_local]))
                                           if n_obs > 0 else np.nan),
                'cluster_sharpness':      (float(np.mean(
                                               best_overlap[mask_local]
                                               - np.mean(np.delete(overlaps[mask_local], k, axis=1), axis=1)
                                           )) if (n_obs > 0 and overlaps.shape[1] > 1) else np.nan),
                'energy_dispersion':      (float(np.std(data.loc[class_idx[mask_local], 'E_energy']))
                                           if n_obs > 1 else np.nan),
            })

    return data, pd.DataFrame(rows)
