"""
Przykład użycia biblioteki qift
================================
Dane wczytywane z jednego pliku CSV zawierającego wszystkie kolumny.
Kolumny do analizy kwantowej wskazane przez parametr `features`.
"""

import numpy as np
from qift import run

# ---------------------------------------------------------------------------
# Konfiguracja
# ---------------------------------------------------------------------------
CONFIG = {
    # --- Kubit y / obwód ---
    'n_layers': 1,
    'rzz_angle': np.deg2rad(0.0),

    # --- Topologia ZZ ---
    # Wstępne kąty RZZ (liczba = n*(n-1)/2, gdzie n = len(features))
    # Dla 6 cech: 6*(6-1)/2 = 15 par
    'initial_topology_angles_deg': [
        52.01, 32.79, 34.33, 50.21, 19.28,
        28.37, 39.43, 22.21, 38.48,
        40.31, 44.42, 55.60,
        30.15, 44.84,
        28.42,
    ],
    'optimize_topology':          False,   # True = uruchamia strojenie kątów
    'topology_reg_lambda':        0.0001,
    'topology_maxiter':           20,
    'topology_bounds_deg':        (0.0, 90.0),
    'topology_random_seed':       43,
    'topology_step_schedule_deg': [5., 2., 1., .5],
    'topology_trials_per_stage':  10,
    'topology_batch_size':        27,
    'topology_patience':          5,
    'topology_file':              'output/best_topology_angles.csv',
    'use_saved_topology':         True,    # True = wczyta z pliku jeśli istnieje

    # --- Tryb przypisania klas ---
    'class_assignment_mode': 'manual',     # 'manual' | 'auto'
    'auto_n_classes': 3,                   # używane tylko przy 'auto'

    # --- Definicja klas (tryb 'manual') ---
    # Zasada: dokładnie jedna klasa może mieć 'voivodeships': [] → catch-all.
    # Jeśli żadna nie ma [], województwa nieprzypisane są pomijane.
    'class_definition': {
        0: {
            'label': 'explicit_climate_goals',
            'voivodeships': [
                'łódzkie', 'opolskie', 'podkarpackie', 'pomorskie', 'śląskie',
                'świętokrzyskie', 'kujawsko-pomorskie', 'mazowieckie', 'podlaskie',
                'warmińsko-mazurskie', 'wielkopolskie', 'dolnośląskie',
                'lubelskie', 'zachodniopomorskie', 'lubuskie', 'małopolskie',
            ],
        },
        # Przykład dwóch klas z catch-all:
        # 0: {'label': 'aktywne', 'voivodeships': ['mazowieckie', 'małopolskie']},
        # 1: {'label': 'reszta',  'voivodeships': []},
    },

    # --- Lata do wyznaczenia ground state ---
    'ground_state_year_min': 2002,
    'ground_state_year_max': 2024,

    # --- Anomalie ---
    'anomaly_percentile_high': 0.9,
    'anomaly_percentile_low':  0.1,

    # --- Widmo ---
    'eigenvalue_cumsum_threshold':     0.98,
    'energy_coverage_threshold_plot':  0.95,

    # --- Cechy do kodowania kwantowego ---
    # Jeśli None → automatyczny wybór (wszystkie numeryczne poza metadanymi).
    # Jeśli lista → te konkretne kolumny z CSV.
    'features': [
        'mean_temp_c',
        'sum_precip_mm',
        'hot_days_over_30',
        'forest_share_percent',
        'log_env_invest_share_gdp',
        'log_gdp_per_capita',
    ],
}

# ---------------------------------------------------------------------------
# Uruchomienie pełnego potoku
# ---------------------------------------------------------------------------
if __name__ == '__main__':

    # -------- Wariant A: podajesz features w CONFIG --------
    results = run(
        config=CONFIG,
        csv_path='merged_data.csv',   # <-- jeden plik CSV ze wszystkimi kolumnami
        output_dir='output',
    )

    # -------- Wariant B: wybór kolumn przez argument --------
    # results = run(
    #     config=CONFIG,
    #     csv_path='merged_data.csv',
    #     features=['mean_temp_c', 'sum_precip_mm', 'hot_days_over_30',
    #               'forest_share_percent', 'log_gdp_per_capita'],
    #     output_dir='output',
    # )

    # -------- Wariant C: auto-wybór (pomijasz features w CONFIG i argumencie) --------
    # CONFIG_AUTO = {**CONFIG, 'features': None}
    # results = run(
    #     config=CONFIG_AUTO,
    #     csv_path='merged_data.csv',
    #     exclude_cols=['hot_days_over_30'],   # kolumny do wykluczenia przy auto-wyborze
    #     output_dir='output',
    # )

    # -------- Dostęp do wyników --------
    data                   = results['data']
    Psi                    = results['Psi']
    class_profiles         = results['class_profiles']
    anomalies              = results['anomalies']
    class_spectral_info    = results['class_spectral_info']

    print("\nPrzegląd klas:")
    print(class_profiles[['class_id', 'class_label', 'n_obs_core', 'E0', 'E1', 'mass_gap']].to_string(index=False))

    print(f"\nAnomalii: {len(anomalies)}")

    # -------- Krok po kroku (zaawansowane użycie) --------
    # from qift.data import load_data
    # from qift.topology import get_or_optimize_topology, plot_topology
    # from qift.encoding import encode_quantum_states
    # from qift.projection import compute_class_parameters, assign_records_to_energy_levels
    # from qift.energy import detect_anomalies, build_outlier_profiles, run_hypotheses
    # from qift.reporting import save_results, make_plots
    #
    # data, features, z_features = load_data('merged_data.csv', CONFIG)
    # topology_pairs, topology_angles, _ = get_or_optimize_topology(data, z_features, CONFIG)
    # plot_topology(features, topology_pairs, topology_angles, save_path='output/topology.png')
    # Psi = encode_quantum_states(data, z_features, topology_pairs, topology_angles)
    # class_rhos, class_gs, class_si, class_profiles, data = compute_class_parameters(data, Psi, features, CONFIG)
    # data, el_stats = assign_records_to_energy_levels(data, Psi, class_si, CONFIG)
    # data, anomalies = detect_anomalies(data, CONFIG)
    # outliers = build_outlier_profiles(anomalies, class_profiles, features)
    # overview = run_hypotheses(data, anomalies, class_si, class_profiles)
    # save_results(data, anomalies, class_profiles, overview, outliers,
    #              Psi, class_rhos, class_gs, features, CONFIG, el_stats)
    # make_plots(data, Psi, class_si, CONFIG)
