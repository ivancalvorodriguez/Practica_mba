from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from mesa import Agent


DEFAULT_POLICY_CATALOG = [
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
]


@dataclass
class Vivienda:
    home_id: str
    value: float
    area_m2: float
    owner: "CiudadanoCoruna | None" = None
    purchase_price: float = None  # 🔥 NUEVO


class CiudadanoCoruna(Agent):
    def __init__(
        self,
        model,
        community,
        salary: float,
        economic_level: float,
        ecological_awareness: float,  # (ya no se usa directamente)
        economic_awareness: float,
        comfort_preference: float,
    ):
        super().__init__(model)
        config = self.model.config["citizen"]

        self.community = community
        self.salary = float(salary)
        self.economic_level = float(np.clip(economic_level, 0, 1))

        # 💰 dinero inicial
        self.money = float(
            self.salary
            * self.random.uniform(config["initial_money_salary_min"], config["initial_money_salary_max"])
        )

        # =========================
        # 🌱 PERFIL ECOLÓGICO
        # =========================
        self.profile = self.random.choices(
            config["profiles"],
            weights=config["profile_weights"],
            k=1
        )[0]

        profile_distribution = config["profile_ecological_distribution"].get(
            self.profile,
            {"mean": 0.5, "std": 0.2},
        )
        base_eco = self.random.gauss(profile_distribution["mean"], profile_distribution["std"])

        # 🔥 mezcla perfil + barrio (clave)
        self.ecological_awareness = float(np.clip(
            config["initial_ecological_profile_weight"] * base_eco
            + config["initial_ecological_community_weight"] * community.ecological_level,
            0,
            1
        ))

        # =========================
        # 💸 CONCIENCIA ECONÓMICA
        # =========================
        self.economic_awareness = float(np.clip(economic_awareness, 0, 1))

        # baselines (importante para dinámica)
        self.base_ecological_awareness = self.ecological_awareness
        self.base_economic_awareness = self.economic_awareness

        # =========================
        # 🛋️ preferencias
        # =========================
        self.comfort_preference = float(np.clip(comfort_preference, 0, 1))

        # =========================
        # 🚚 MOVILIDAD
        # =========================
        self.moving_threshold = self._build_individual_moving_threshold()

        # 🔥 baseline del threshold (para reset por mismatch)
        self.base_moving_threshold = self.moving_threshold

        # contador de mudanzas
        self.move_count = 0

        # =========================
        # ⭐ otros atributos
        # =========================
        self.satisfaction = 0.0
        self.last_spending_percentage = 0.0

        # 🏠 asignación de vivienda
        self.home = self.community.add_resident(self)

    def _build_individual_moving_threshold(self) -> float:
        config = self.model.config["citizen"]
        noise = self.random.uniform(config["moving_threshold_noise_min"], config["moving_threshold_noise_max"])
        return float(
            np.clip(
                config["moving_threshold_base"]
                - config["moving_threshold_economic_weight"] * self.economic_level
                + noise,
                config["moving_threshold_min"],
                config["moving_threshold_max"],
            )
        )

    # 🔥 NUEVO
    def increase_moving_threshold(self):
        config = self.model.config["citizen"]
        increment = config["moving_threshold_increment_base"] + config["moving_threshold_increment_per_move"] * self.move_count
        self.moving_threshold = float(
            np.clip(
                self.moving_threshold + increment,
                config["moving_threshold_min"],
                config["moving_threshold_after_move_max"],
            )
        )
        self.move_count += 1

    # 🔥 NUEVO
    def capital_gain_tax(self, selling_price, purchase_price):
        if purchase_price is None:
            return 0.0  # fallback seguro

        gain = selling_price - purchase_price
        if gain <= 0:
            return 0.0

        return self.model.config["citizen"]["capital_gain_tax_rate"] * gain

    def calculate_salary_spending_percentage(self) -> float:
        config = self.model.config["citizen"]
        base = config["spending_base"]
        eco_term = config["spending_ecological_weight"] * self.ecological_awareness
        econ_term = config["spending_economic_weight"] * self.economic_awareness
        regulation_term = config["spending_regulation_weight"] * self.community.regulation_level
        noise = self.random.uniform(config["spending_noise_min"], config["spending_noise_max"])
        return float(
            np.clip(base + eco_term + econ_term + regulation_term + noise, config["spending_min"], config["spending_max"])
        )

    def pay_monthly_costs(self):
        spending_percentage = self.calculate_salary_spending_percentage()
        household_spending = self.salary * spending_percentage

        # 🔥 cuota individual basada en vivienda + barrio + saturación
        community_fee = self.community.monthly_fee_for_home(self.home)

        self.money += self.salary
        self.money -= household_spending
        self.money -= community_fee
        self.money = max(self.money, 0.0)

        self.community.community_funds += community_fee
        self.last_spending_percentage = spending_percentage

    def update_awareness(self):
        config = self.model.config["citizen"]
        eco_pull = config["ecological_pull_weight"] * (self.community.ecological_level - self.ecological_awareness)
        eco_baseline_pull = config["ecological_baseline_pull_weight"] * (self.base_ecological_awareness - self.ecological_awareness)
        eco_decay = config["ecological_decay"]
        self.ecological_awareness = float(
            np.clip(self.ecological_awareness + eco_pull + eco_baseline_pull - eco_decay, 0, 1)
        )

        savings_ratio = self.money / max(self.salary * config["savings_salary_multiplier"], 1.0)
        monthly_burden = (
            self.community.monthly_fee_per_resident()
            + self.salary * max(self.last_spending_percentage, config["minimum_spending_for_burden"])
        ) / max(self.salary, 1.0)

        target_economic_awareness = np.clip(
            config["economic_awareness_baseline_weight"] * self.base_economic_awareness
            + config["economic_awareness_burden_weight"] * np.clip(monthly_burden, 0, 1),
            0,
            1,
        )

        economic_pressure = config["economic_pressure_weight"] * (1 - np.clip(savings_ratio, 0, 1))
        self.economic_awareness = float(
            np.clip(
                self.economic_awareness
                + config["economic_awareness_adjustment_rate"] * (target_economic_awareness - self.economic_awareness)
                + economic_pressure,
                0,
                1,
            )
        )

    def compute_satisfaction(self):
        config = self.model.config["satisfaction"]
        eco_match = 1 - abs(self.ecological_awareness - self.community.ecological_level)
        affordability = 1 - np.clip(
            (
                self.community.monthly_fee_per_resident()
                + self.community.price_m2 * config["affordability_price_m2_factor"]
            )
            / max(self.salary, 1),
            0,
            1,
        )
        comfort = 1 - np.clip(self.comfort_preference * self.community.regulation_level, 0, 1)
        liquidity = np.clip(self.money / max(self.salary * config["liquidity_salary_multiplier"], 1.0), 0, 1)
        policy_fatigue = np.clip(
            config["policy_fatigue_per_measure"] * len(self.community.active_measures),
            0,
            config["policy_fatigue_max"],
        )

        self.satisfaction = float(
            np.clip(
                config["eco_match_weight"] * eco_match
                + config["affordability_weight"] * affordability
                + config["comfort_weight"] * comfort
                + config["liquidity_weight"] * liquidity
                - policy_fatigue,
                0,
                1,
            )
        )

    def expected_utility_for(self, community) -> float:
        config = self.model.config["utility"]
        eco_match = 1 - abs(self.ecological_awareness - community.ecological_level)

        # 💰 coste REAL del agente en ese barrio
        individual_fee = community.monthly_fee_for_home(self.home)

        affordability = 1 - np.clip(
            individual_fee / max(self.salary, 1),
            0,
            1,
        )

        comfort = 1 - np.clip(self.comfort_preference * community.regulation_level, 0, 1)

        return float(
            config["eco_match_weight"] * eco_match +
            config["affordability_weight"] * affordability +
            config["comfort_weight"] * comfort
        )

    def consider_moving(self):
        config = self.model.config["moving"]
        effective_threshold = self.effective_moving_threshold()

        if self.satisfaction >= effective_threshold:
            return

        current_utility = self.expected_utility_for(self.community)
        target_utility = current_utility + config["minimum_utility_gain"]

        # 🔥 SOLO 20% de comunidades (información limitada)
        all_candidates = self.model.get_move_candidates(self)
        sample_size = max(1, int(config["candidate_sample_fraction"] * len(all_candidates)))
        candidate_communities = self.random.sample(all_candidates, sample_size)

        best_option = None
        best_score = float("-inf")

        for community in candidate_communities:

            if community is self.community:
                continue

            candidate_utility = self.expected_utility_for(community)

            if candidate_utility < target_utility:
                continue

            # 🔥 varias viviendas, no solo una
            available_homes = [
                home for home in community.homes if home.owner is None
            ]

            if not available_homes:
                continue

            available_homes.sort(
                key=lambda h: abs(h.value - self.home.value)
            )

            top_homes = available_homes[:config["top_homes_considered"]]

            for home in top_homes:

                price_difference = home.value - self.home.value

                # 💰 capacidad económica tras compra
                affordability_score = self.money - max(price_difference, 0)

                score = candidate_utility + config["affordability_score_weight"] * (affordability_score / max(self.salary, 1))

                if score > best_score:
                    best_score = score
                    best_option = (community, home)

        # =========================
        # 🚚 MOVIMIENTO REAL
        # =========================
        if best_option is not None:
            community, target_home = best_option

            price_difference = target_home.value - self.home.value

            # 🔥 impuesto sobre ganancia patrimonial
            tax = self.capital_gain_tax(self.home.value, self.home.purchase_price)
            self.money -= tax

            if price_difference <= 0 or self.money >= price_difference:

                self.money += max(-price_difference, 0.0)
                self.money -= max(price_difference, 0.0)

                # 🏠 cambio de comunidad
                anterior_comunidad = self.community.barrio
                self.community.remove_resident(self)
                community.add_resident(self, home=target_home)

                self.community = community
                self.home = target_home

                # 🔥 actualizar precio de compra
                self.home.purchase_price = self.home.value

                self.increase_moving_threshold()
                self.model.total_moves += 1

                self.model.register_move(anterior_comunidad, community.barrio)
                return

    def vote(self, proposal: Dict[str, float]) -> bool:
        eco_delta = proposal["eco_delta"]

        # =====================================================
        # 1. AJUSTE ECOLOGICO SEGUN LA COMUNIDAD
        # =====================================================

        community_gap = (
            self.ecological_awareness
            - self.community.ecological_level
        )

        ecological_benefit = (
            self.ecological_awareness * eco_delta
        )

        # -----------------------------------------------------
        # Si el ciudadano es MAS ecologico que su comunidad:
        # apoya aun mas mejoras verdes
        # -----------------------------------------------------

        if eco_delta > 0 and community_gap > 0:
            ecological_benefit += community_gap * eco_delta

        # -----------------------------------------------------
        # Si el ciudadano es MENOS ecologico que su comunidad:
        # rechaza mas medidas verdes
        # -----------------------------------------------------

        if eco_delta > 0 and community_gap < 0:
            ecological_benefit += community_gap * eco_delta

        # =====================================================
        # 2. COSTE ECONOMICO CON SATURACION
        # =====================================================

        relative_cost = (
            proposal["monthly_cost_delta"]
            / max(self.salary, 1)
        )

        # Saturacion economica:
        # cuanto mas preocupado economicamente,
        # mas fuerte percibe costes altos

        economic_cost = (
            self.economic_awareness
            * np.tanh(relative_cost)
        )

        # =====================================================
        # 3. COSTE DE REGULACION / COMODIDAD
        # =====================================================

        regulation_cost = (
            self.comfort_preference
            * proposal["regulation_delta"]
        )

        # =====================================================
        # 4. DECISION FINAL
        # =====================================================

        total_cost = (economic_cost + regulation_cost) / 2

        return ecological_benefit > total_cost

    def daily_step(self):
        self.update_awareness()
        self.compute_satisfaction()

        if self.random.random() < self.model.config["moving"]["daily_probability"]:
            self.consider_moving()

    def effective_moving_threshold(self):
        config = self.model.config["moving"]
        mismatch = abs(self.ecological_awareness - self.community.ecological_level)

        if mismatch <= config["mismatch_threshold"]:
            return self.moving_threshold

        penalty = (
            config["mismatch_penalty_weight"]
            * (mismatch - config["mismatch_threshold"])
            / config["mismatch_penalty_scale"]
        )
        return max(self.moving_threshold - penalty, config["effective_threshold_min"])

class ComunidadCoruna(Agent):
    def __init__(
        self,
        model,
        building_id: int,
        barrio: str,
        lat: float,
        lon: float,
        ecological_level: float,
        recycling_access: float,
        average_income: float,
        price_m2: float,
        capacity: int,
    ):
        super().__init__(model)
        self.building_id = int(building_id)
        self.barrio = barrio
        self.lat = float(lat)
        self.lon = float(lon)
        self.ecological_level = float(np.clip(ecological_level, 0, 1))
        self.recycling_access = float(np.clip(recycling_access, 0, 1))
        self.average_income = float(average_income)
        self.price_m2 = float(price_m2)
        self.capacity = int(capacity)
        config = self.model.config["community"]
        self.regulation_level = float(
            np.clip(
                config["initial_regulation_base"]
                + config["initial_regulation_ecology_weight"] * self.ecological_level,
                0,
                1,
            )
        )
        self.community_funds = config["initial_funds"]
        self.residents = []
        self.active_measures = []
        self.approved_policies = 0
        self.rejected_policies = 0
        self.homes = self._build_homes()

    def _build_homes(self):
        config = self.model.config["community"]
        base_area_m2 = self.random.uniform(config["home_area_min"], config["home_area_max"])
        homes = []
        for index in range(self.capacity):
            area_variation = self.random.uniform(config["home_area_variation_min"], config["home_area_variation_max"])
            area_m2 = np.clip(base_area_m2 * (1 + area_variation), config["home_area_clip_min"], config["home_area_clip_max"])
            ecological_factor = config["home_ecological_factor_base"] + config["home_ecological_factor_weight"] * self.ecological_level
            building_noise = self.random.uniform(config["home_value_noise_min"], config["home_value_noise_max"])
            value = self.price_m2 * area_m2 * ecological_factor * building_noise
            homes.append(
                Vivienda(
                    home_id=f"{self.building_id}-{index + 1}",
                    value=round(value, 2),
                    area_m2=round(area_m2, 2),
                )
            )
        homes.sort(key=lambda home: home.value)
        return homes

    def add_resident(self, citizen, home: Vivienda | None = None):
        target_home = home or self.best_available_home()
        if target_home is None or target_home.owner is not None:
            return None
        if citizen not in self.residents:
            self.residents.append(citizen)
        target_home.owner = citizen
        if target_home.purchase_price is None:
            target_home.purchase_price = target_home.value
        return target_home

    def remove_resident(self, citizen):
        if citizen in self.residents:
            self.residents.remove(citizen)
        if getattr(citizen, "home", None) is not None and citizen.home in self.homes:
            citizen.home.owner = None

    def exchange_resident_home(self, outgoing_resident, incoming_resident, outgoing_home, incoming_home):
        if outgoing_resident in self.residents:
            self.residents.remove(outgoing_resident)
        if incoming_resident not in self.residents:
            self.residents.append(incoming_resident)
        outgoing_home.owner = incoming_resident
        incoming_home.owner = outgoing_resident

    def best_available_home(self):
        available = [home for home in self.homes if home.owner is None]
        if not available:
            return None
        return min(
            available,
            key=lambda home: abs(
                home.value
                - self.average_income
                * 12
                * max(
                    self.model.config["community"]["target_home_income_multiplier_min"],
                    self.model.config["community"]["target_home_income_multiplier_base"] + self.ecological_level,
                )
            ),
        )

    def vacant_homes(self) -> int:
        return sum(1 for home in self.homes if home.owner is None)

    def monthly_fee_per_resident(self) -> float:
        active_cost = sum(measure["monthly_cost"] for measure in self.active_measures)
        config = self.model.config["community"]
        price_component = self.price_m2 * config["monthly_fee_price_m2_factor"]
        return round(config["monthly_fee_base"] + price_component + active_cost, 2)

    def build_proposal(self):
        if not self.residents:
            return None

        config = self.model.config["policy"]
        can_retire = self.active_measures and self.random.random() < config["retire_probability"]
        if can_retire:
            selected = self.random.choice(self.active_measures)
            return {
                "name": selected["name"],
                "action": "retirar",
                "eco_delta": -config["retire_eco_effect_fraction"] * selected["eco_effect"],
                "regulation_delta": -selected["regulation"],
                "monthly_cost_delta": -selected["monthly_cost"],
                "community_cost": 0.0,
            }

        available = [
            policy for policy in self.policy_catalog() if policy["name"] not in {m["name"] for m in self.active_measures}
        ]
        if not available:
            return None

        if self.ecological_level < config["low_ecology_threshold"]:
            selected = max(available, key=lambda policy: policy["eco_effect"])
        elif self.recycling_access < config["low_recycling_threshold"]:
            selected = next(
                (policy for policy in available if policy["name"] == config["preferred_low_recycling_policy"]),
                self.random.choice(available),
            )
        else:
            selected = self.random.choice(available)

        return {
            "name": selected["name"],
            "action": "imponer",
            "eco_delta": selected["eco_effect"],
            "regulation_delta": selected["regulation"],
            "monthly_cost_delta": selected["monthly_cost"],
            "community_cost": selected["community_cost"],
        }

    def hold_vote(self):
        proposal = self.build_proposal()
        if proposal is None:
            return

        total_votes = len(self.residents)
        votes_in_favor = sum(resident.vote(proposal) for resident in self.residents)
        support_rate = votes_in_favor / total_votes if total_votes else 0.0
        approved = votes_in_favor > total_votes * self.model.config["vote"]["approval_majority_share"]

        if approved:
            self.apply_proposal(proposal)
            self.approved_policies += 1
            self.model.approved_policies += 1
        else:
            self.rejected_policies += 1
            self.model.rejected_policies += 1

        self.model.register_vote(
            barrio=self.barrio,
            building_id=self.building_id,
            proposal_name=proposal["name"],
            approved=approved,
            support_rate=support_rate,
            votes_in_favor=votes_in_favor,
            total_votes=total_votes,
        )

    def apply_proposal(self, proposal: Dict[str, float]):
        if proposal["action"] == "imponer":
            selected = next(policy for policy in self.policy_catalog() if policy["name"] == proposal["name"])
            self.active_measures.append(selected)
            self.community_funds = max(self.community_funds - proposal["community_cost"], 0.0)
        else:
            self.active_measures = [measure for measure in self.active_measures if measure["name"] != proposal["name"]]

        self.ecological_level = float(np.clip(self.ecological_level + proposal["eco_delta"], 0, 1))
        self.regulation_level = float(np.clip(self.regulation_level + proposal["regulation_delta"], 0, 1))

    def policy_catalog(self):
        return self.model.config.get("policy", {}).get("catalog", DEFAULT_POLICY_CATALOG)

    
    def monthly_fee_for_home(self, home: Vivienda) -> float:
        if home is None:
            return 0.0

        config = self.model.config["community"]
        base_cost = home.area_m2 * self.price_m2

        # coste de políticas repartido
        policy_cost = sum(max(0.0, m["monthly_cost"]) for m in self.active_measures)

        fee = (
            base_cost * config["home_fee_value_factor"]
            + policy_cost
            + config["home_fee_fixed_maintenance"]
        )

        return round(fee, 2)
