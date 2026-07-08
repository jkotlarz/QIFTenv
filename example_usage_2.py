# -*- coding: utf-8 -*-
"""
Created on Mon Jul  6 09:33:29 2026

@author: User
"""

import numpy as np
from qift import run

CONFIG = {
    'n_layers': 1,
    'rzz_angle': np.deg2rad(0.0),

    # topologia
    'optimize_topology': True,
    'topology_file': 'topology.txt',
    'use_saved_topology': True,

    # klasy
    'class_assignment_mode': 'manual',
    'auto_n_classes': 1,
    'class_definition': {
        0: {
            'label': 'all',
            'voivodeships': ['dolnośląskie', 'kujawsko-pomorskie', 'lubelskie', 'łódzkie', 'mazowieckie', 'opolskie', 'podkarpackie', 'podlaskie', 'pomorskie', 'śląskie', 'świętokrzyskie', 'warmińsko-mazurskie', 'wielkopolskie', 'zachodniopomorskie']
        },
        1: {
            'label': 'lbs',
            'voivodeships': ['lubuskie']
        },
        2: {
            'label': 'młp',
            'voivodeships': ['małopolskie']
        }
    },

    # zakres lat
    'ground_state_year_min': 2002,
    'ground_state_year_max': 2024,

    # parametry analizy
    'anomaly_percentile_high': 0.9,
    'anomaly_percentile_low': 0.1,
    'eigenvalue_cumsum_threshold': 0.98,
    'energy_coverage_threshold_plot': 0.95,

    # kolumny z CSV do kodowania
    'features': [
        'mean_temp_c',
        'sum_precip_mm',
        'hot_days_over_30',
        'heavy_precip_days_over_20',
        'forest_share_percent',
        'log_env_invest_share_gdp',
        'log_gdp_per_capita',
        'water_mgmt_invest_per_capita_pln',
    ],
    
    # VI. Entropia von Neumanna – usuń tę sekcję żeby wyłączyć
    'entropy_config': {
        'group_a': [
            'mean_temp_c',
            'sum_precip_mm',
            'hot_days_over_30',
            'heavy_precip_days_over_20',
        ],
         'group_b': [
             'forest_share_percent',
             'log_env_invest_share_gdp',
             'log_gdp_per_capita',
             'water_mgmt_invest_per_capita_pln',
             ],
        'entropy_col': 'S_A',   # 'S_A', 'S_B' lub 'S_total'
        'base': 'nats',         # 'nats', 'bits' lub 'dits'
    },
}

results = run(
    config=CONFIG,
    csv_path='merged_voivodeship_data.csv',
    output_dir='output',
)
