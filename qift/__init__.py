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
Entropy – entropy    : entropia von Neumanna między grupami cech (S(ρ_A))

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

Analiza entropii von Neumanna:
>>> from qift.entropy import run_entropy_analysis
>>> entropy_df, plot_path = run_entropy_analysis(
...     data=results['data'],
...     Psi=results['Psi'],
...     features=results['features'],
...     group_a=['mean_temp_c', 'sum_precip_mm', 'hot_days_over_30', 'heavy_precip_days_over_20'],
...     output_dir='output',
... )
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
    _run_label,
)
from qift.entropy import (
    split_features_to_qubit_groups,
    density_matrix_from_states,
    partial_trace,
    von_neumann_entropy,
    von_neumann_entropy_subsystem,
    compute_entropy_per_group,
    make_entropy_subplot_4x4,
    run_entropy_analysis,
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
    csv_sep: str = '\t',
    csv_encoding: str = 'utf-8',
) -> dict:
    """
    Uruchamia pełen potok analizy QIFT dla N klas.
    """
    from datetime import datetime
    import os

    print("=" * 80)
    n_classes = len(config.get('class_definition', {}))
    print(f"QIFT – START ANALIZY  ({n_classes} klas)")
    print(f"Uruchomienie: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # 0. Dane
    data, raw_features, z_features = load_data(
        csv_path,
        config,
        features=features,
        exclude_cols=exclude_cols,
        sep=csv_sep,
        encoding=csv_encoding,
    )
    config = {**config, 'features': raw_features}

    # I. Topologia
    topology_pairs, topology_angles, _ = get_or_optimize_topology(
        data, z_features, config
    )

    # II. Kodowanie
    Psi = encode_quantum_states(
        data, z_features, topology_pairs, topology_angles
    )

    # III. Rzutowanie
    class_rhos, class_ground_states, class_spectral_info, class_profiles, data = \
        compute_class_parameters(data, Psi, raw_features, config)

    data, energy_level_stats = assign_records_to_energy_levels(
        data, Psi, class_spectral_info, config
    )

    # IV. Energia i anomalie
    data, anomalies = detect_anomalies(data, config)
    outlier_profile_df = build_outlier_profiles(
        anomalies, class_profiles, raw_features
    )

    class_hypothesis_overview = run_hypotheses(
        data, anomalies, class_spectral_info, class_profiles
    )

    # V. Zapis i wykresy
    os.makedirs(output_dir, exist_ok=True)

    save_results(
        data=data,
        anomalies=anomalies,
        class_profiles=class_profiles,
        class_hypothesis_overview=None,
        outlier_profile_df=outlier_profile_df,
        Psi=Psi,
        class_rhos=class_rhos,
        class_ground_states=class_ground_states,
        features=raw_features,
        config=config,
        energy_level_stats=energy_level_stats,
        output_dir=output_dir,
    )

    make_plots(
        data=data,
        Psi=Psi,
        class_spectral_info=class_spectral_info,
        config=config,
        output_dir=output_dir,
        topology_pairs=topology_pairs,
        topology_angles=topology_angles,
    )

    # VI. Entropia von Neumanna (opcjonalna – włącz przez 'entropy_config' w CONFIG)
    entropy_df = None
    entropy_cfg = config.get('entropy_config', None)
    if entropy_cfg is not None:
        print("=" * 80)
        print("CZĘŚĆ VI: ENTROPIA VON NEUMANNA")
        print("=" * 80)
        entropy_df, _ = run_entropy_analysis(
            data=data,
            Psi=Psi,
            features=raw_features,
            group_a=entropy_cfg.get('group_a', None),
            group_b=entropy_cfg.get('group_b', None),
            n_group_a=entropy_cfg.get('n_group_a', None),
            base=entropy_cfg.get('base', 'nats'),
            entropy_col=entropy_cfg.get('entropy_col', 'S_A'),
            output_dir=output_dir,
            tag=_run_label(config),
            group_col=entropy_cfg.get('group_col', 'voivodeship_name'),
            year_col=entropy_cfg.get('year_col', 'year'),
            anomaly_col=entropy_cfg.get('anomaly_col', 'anomaly_flag_joint'),
            verbose=True,
            save_csv=True,
        )

    print("=" * 80)
    print("KONIEC ANALIZY")
    print(f"  Klas:         {n_classes}")
    print(f"  Obserwacji:   {len(data)}")
    print(f"  Anomalii:     {0 if anomalies is None else len(anomalies)}")
    if entropy_df is not None:
        print(f"  Entropia:     obliczona ({len(entropy_df)} rekordów)")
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
        entropy_df=entropy_df,
    )
