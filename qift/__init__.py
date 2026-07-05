"""
qift – Quantum Information Field Theory library
================================================
Biblioteka do analizy kwantowej danych panelowych.

Struktura modułów
-----------------
Part 0 – data        : wczytywanie z jednego CSV, wybór kolumn, skalowanie, klasy
Part I – encoding    : budowa obwodu kwantowego, kodowanie rekordów jako |ψ⟩
Part II – topology   : topologia ZZ (pary kubitów + kąty RZZ), optymalizacja
Part III – projection: rzutowanie na eigenstates klas (ρ, φ₀, H, fidelity)
Part IV – energy     : wykrywanie anomalii, profile outlierów, hipotezy
Part V  – reporting  : zapis wyników CSV/npy, generowanie wykresów

Szybki start
------------
>>> from qift import run
>>> run(CONFIG, csv_path='moje_dane.csv')

lub krok po kroku:
>>> from qift.data import load_data
>>> from qift.topology import get_or_optimize_topology
>>> from qift.encoding import encode_quantum_states
>>> from qift.projection import compute_class_parameters, assign_records_to_energy_levels
>>> from qift.energy import detect_anomalies, build_outlier_profiles, run_hypotheses
>>> from qift.reporting import save_results, make_plots
"""

from __future__ import annotations

from qift.data import (
    load_data,
    select_features,
    add_derived_columns,
    minmax_scale_features,
    normalize_text,
    export_analysis_tsv,
)
from qift.encoding import (
    build_circuit,
    encode_quantum_states,
    get_n_qubits,
)
from qift.topology import (
    make_topology_pairs,
    default_topology_angles,
    clip_topology_angles,
    load_topology_from_file,
    save_topology_to_file,
    get_or_optimize_topology,
    plot_topology,
)
from qift.projection import (
    regularize_density,
    compute_spectral_decomposition,
    compute_class_parameters,
    assign_records_to_energy_levels,
)
from qift.energy import (
    detect_anomalies,
    build_outlier_profiles,
    run_hypotheses,
)
from qift.reporting import (
    save_results,
    make_plots,
)


# ---------------------------------------------------------------------------
# Pełny potok analizy
# ---------------------------------------------------------------------------

def run(
    config: dict,
    csv_path: str,
    features: list[str] | None = None,
    exclude_cols: list[str] | None = None,
    output_dir: str = 'output',
    csv_sep: str = ',',
    csv_encoding: str = 'utf-8',
) -> dict:
    """
    Uruchamia pełen potok analizy QIFT dla N klas.

    Parameters
    ----------
    config       : dict – konfiguracja (patrz example_usage.py)
    csv_path     : str  – ścieżka do pliku CSV z danymi
    features     : list[str] | None
        Lista kolumn do kodowania kwantowego.
        Jeśli None → użyty zostanie config['features'] lub auto-wybór.
    exclude_cols : list[str] | None
        Kolumny wykluczone przy auto-wyborze cech.
    output_dir   : str  – katalog wyjściowy (domyślnie 'output')
    csv_sep      : str  – separator CSV (domyślnie ',')
    csv_encoding : str  – kodowanie pliku CSV (domyślnie 'utf-8')

    Returns
    -------
    dict z kluczami:
        data, z_features, features, Psi,
        topology_pairs, topology_angles,
        class_rhos, class_ground_states, class_spectral_info,
        class_profiles, anomalies, outlier_profile_df,
        class_hypothesis_overview, energy_level_stats
    """
    from datetime import datetime
    print("=" * 80)
    n_classes = len(config.get('class_definition', {}))
    print(f"QIFT – START ANALIZY  ({n_classes} klas)")
    print(f"Uruchomienie: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # 0. Dane
    data, raw_features, z_features = load_data(
        csv_path, config,
        features=features,
        exclude_cols=exclude_cols,
        sep=csv_sep,
        encoding=csv_encoding,
    )
    # Zaktualizuj config po wyborze cech
    config = {**config, 'features': raw_features}

    # I. Topologia
    topology_pairs, topology_angles, _ = get_or_optimize_topology(data, z_features, config)

    # II. Kodowanie
    Psi = encode_quantum_states(data, z_features, topology_pairs, topology_angles)

    # III. Rzutowanie
    class_rhos, class_ground_states, class_spectral_info, class_profiles, data = \
        compute_class_parameters(data, Psi, raw_features, config)
    data, energy_level_stats = assign_records_to_energy_levels(data, Psi, class_spectral_info, config)

    # IV. Energia i anomalie
    data, anomalies = detect_anomalies(data, config)
    outlier_profile_df = build_outlier_profiles(anomalies, class_profiles, raw_features)
    class_hypothesis_overview = run_hypotheses(
        data, anomalies, class_spectral_info, class_profiles
    )

    # V. Zapis i wykresy
    import os
    os.makedirs(output_dir, exist_ok=True)
    save_results(
        data, anomalies, class_profiles, class_hypothesis_overview,
        outlier_profile_df, Psi, class_rhos, class_ground_states,
        raw_features, config,
        energy_level_stats=energy_level_stats,
        output_dir=output_dir,
    )
    make_plots(data, Psi, class_spectral_info, config, output_dir=output_dir)

    print("=" * 80)
    print("KONIEC ANALIZY")
    print(f"  Klas:         {n_classes}")
    print(f"  Obserwacji:   {len(data)}")
    print(f"  Anomalii:     {0 if anomalies is None else len(anomalies)}")
    print("=" * 80)

    return dict(
        data=data,
        features=raw_features,
        z_features=z_features,
        Psi=Psi,
        topology_pairs=topology_pairs,
        topology_angles=topology_angles,
        class_rhos=class_rhos,
        class_ground_states=class_ground_states,
        class_spectral_info=class_spectral_info,
        class_profiles=class_profiles,
        anomalies=anomalies,
        outlier_profile_df=outlier_profile_df,
        class_hypothesis_overview=class_hypothesis_overview,
        energy_level_stats=energy_level_stats,
    )
