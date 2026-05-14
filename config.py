from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "simulation": {
        "days": 120,
        "output_dir": "salidas_modelo",
        "data_dir": ".",
        "verbose": True,
        "seed": 42,
        "max_buildings": None,
        "citizens_per_building": 30,
        "min_initial_occupancy": 15,
        "monthly_interval_days": 30,
    },
    "data_weights": {
        "neighborhood_score_weight": 0.7,
        "neighborhood_recycling_weight": 0.3,
        "economic_pressure_price_weight": 0.6,
        "economic_pressure_income_weight": 0.4,
        "building_score_weight": 0.75,
        "building_recycling_weight": 0.25,
        "missing_recycling_access": 0.5,
    },
    "population": {
        "salary_min": 550.0,
        "salary_std_fraction": 0.18,
        "economic_level_std": 0.12,
        "ecological_awareness_std": 0.10,
        "economic_awareness_std": 0.12,
        "comfort_preference_min": 0.2,
        "comfort_preference_max": 0.9,
        "occupancy_beta_alpha": 6.5,
        "occupancy_beta_beta": 1.5,
    },
    "citizen": {
        "initial_money_salary_min": 1.0,
        "initial_money_salary_max": 3.5,
        "profiles": ["eco", "neutral", "anti"],
        "profile_weights": [0.3, 0.5, 0.2],
        "profile_ecological_distribution": {
            "eco": {"mean": 0.8, "std": 0.1},
            "neutral": {"mean": 0.5, "std": 0.2},
            "anti": {"mean": 0.2, "std": 0.1},
        },
        "initial_ecological_profile_weight": 0.6,
        "initial_ecological_community_weight": 0.4,
        "moving_threshold_base": 0.82,
        "moving_threshold_economic_weight": 0.45,
        "moving_threshold_noise_min": -0.04,
        "moving_threshold_noise_max": 0.04,
        "moving_threshold_min": 0.25,
        "moving_threshold_max": 0.88,
        "moving_threshold_increment_base": 0.04,
        "moving_threshold_increment_per_move": 0.02,
        "moving_threshold_after_move_max": 0.95,
        "capital_gain_tax_rate": 0.10,
        "spending_base": 0.38,
        "spending_ecological_weight": 0.22,
        "spending_economic_weight": -0.24,
        "spending_regulation_weight": 0.06,
        "spending_noise_min": -0.03,
        "spending_noise_max": 0.03,
        "spending_min": 0.15,
        "spending_max": 0.82,
        "ecological_pull_weight": 0.10,
        "ecological_baseline_pull_weight": 0.03,
        "ecological_decay": 0.004,
        "savings_salary_multiplier": 3.0,
        "minimum_spending_for_burden": 0.35,
        "economic_awareness_baseline_weight": 0.55,
        "economic_awareness_burden_weight": 0.45,
        "economic_pressure_weight": 0.08,
        "economic_awareness_adjustment_rate": 0.10,
    },
    "satisfaction": {
        "affordability_price_m2_factor": 0.0022,
        "liquidity_salary_multiplier": 2.0,
        "policy_fatigue_per_measure": 0.08,
        "policy_fatigue_max": 0.3,
        "eco_match_weight": 0.28,
        "affordability_weight": 0.28,
        "comfort_weight": 0.14,
        "liquidity_weight": 0.10,
    },
    "utility": {
        "eco_match_weight": 0.2,
        "affordability_weight": 0.4,
        "comfort_weight": 0.4,
    },
    "moving": {
        "daily_probability": 0.1,
        "minimum_utility_gain": 0.02,
        "candidate_sample_fraction": 0.1,
        "top_homes_considered": 3,
        "affordability_score_weight": 0.1,
        "same_price_band_eur_m2": 1200,
        "rich_economic_level_threshold": 0.65,
        "rich_candidates_sample_size": 6,
        "candidate_sample_size": 18,
        "mismatch_threshold": 0.35,
        "mismatch_penalty_weight": 0.08,
        "mismatch_penalty_scale": 0.65,
        "effective_threshold_min": 0.2,
    },
    "vote": {
        "local_bonus": 0.05,
        "local_bonus_ecology_threshold": 0.6,
        "approval_majority_share": 0.5,
    },
    "community": {
        "initial_regulation_base": 0.15,
        "initial_regulation_ecology_weight": 0.35,
        "initial_funds": 400.0,
        "home_area_min": 60.0,
        "home_area_max": 105.0,
        "home_area_variation_min": -0.05,
        "home_area_variation_max": 0.05,
        "home_area_clip_min": 45.0,
        "home_area_clip_max": 140.0,
        "home_ecological_factor_base": 0.88,
        "home_ecological_factor_weight": 0.24,
        "home_value_noise_min": 0.92,
        "home_value_noise_max": 1.08,
        "target_home_income_multiplier_min": 1.2,
        "target_home_income_multiplier_base": 0.8,
        "monthly_fee_base": 8.0,
        "monthly_fee_price_m2_factor": 0.0018,
        "home_fee_value_factor": 0.0005,
        "home_fee_fixed_maintenance": 5.0,
    },
    "policy": {
        "retire_probability": 0.35,
        "retire_eco_effect_fraction": 0.85,
        "low_ecology_threshold": 0.45,
        "low_recycling_threshold": 0.4,
        "preferred_low_recycling_policy": "nuevos_contenedores",
        "catalog": [
            {
                "name": "nuevos_contenedores",
                "eco_effect": 0.07,
                "regulation": 0.01,
                "monthly_cost": 9.0,
                "community_cost": 180.0,
            },
            {
                "name": "compostaje_comunitario",
                "eco_effect": 0.06,
                "regulation": 0.03,
                "monthly_cost": 7.0,
                "community_cost": 150.0,
            },
            {
                "name": "bonificacion_reciclaje",
                "eco_effect": 0.04,
                "regulation": -0.01,
                "monthly_cost": -4.0,
                "community_cost": 120.0,
            },
            {
                "name": "restriccion_aparcamiento",
                "eco_effect": 0.08,
                "regulation": 0.08,
                "monthly_cost": 5.0,
                "community_cost": 90.0,
            },
        ],
    },
}


def deep_merge(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def strip_json_comments(text: str) -> str:
    result = []
    in_string = False
    escaped = False
    index = 0

    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""

        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue

        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue

        if char == "/" and next_char == "/":
            index += 2
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            continue

        result.append(char)
        index += 1

    return "".join(result)


def load_config(config_path: str | Path | None = "parametros_simulacion.json") -> dict[str, Any]:
    if config_path is None:
        return deepcopy(DEFAULT_CONFIG)

    path = Path(config_path)
    if not path.exists() or path.stat().st_size == 0:
        return deepcopy(DEFAULT_CONFIG)

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return deepcopy(DEFAULT_CONFIG)

    user_config = json.loads(strip_json_comments(text))
    if user_config is None:
        user_config = {}
    if not isinstance(user_config, dict):
        raise ValueError(f"El archivo de parametros debe contener un objeto JSON: {path}")

    return deep_merge(DEFAULT_CONFIG, user_config)
