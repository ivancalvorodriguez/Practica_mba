from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from mesa import Model
from matplotlib.colors import LogNorm

from agents import CiudadanoCoruna, ComunidadCoruna
from config import load_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class CityModel(Model):
    def __init__(
        self,
        citizens_per_building: int | None = None,
        max_buildings: int | None = None,
        min_initial_occupancy: int | None = None,
        seed: int | None = None,
        data_dir: str | Path | None = None,
        verbose: bool | None = None,
        config_path: str | Path | None = "parametros_simulacion.json",
        config: dict | None = None,
    ):
        self.config = load_config(config_path) if config is None else config
        simulation_config = self.config["simulation"]
        if citizens_per_building is None:
            citizens_per_building = simulation_config["citizens_per_building"]
        if max_buildings is None:
            max_buildings = simulation_config["max_buildings"]
        if min_initial_occupancy is None:
            min_initial_occupancy = simulation_config["min_initial_occupancy"]
        if seed is None:
            seed = simulation_config["seed"]
        if data_dir is None:
            data_dir = simulation_config["data_dir"]
        if verbose is None:
            verbose = simulation_config["verbose"]

        super().__init__(rng=seed)
        self.data_dir = Path(data_dir)
        self.verbose = verbose
        self.day = 0
        self.citizens_per_building = citizens_per_building
        self.min_initial_occupancy = max(1, min(min_initial_occupancy, citizens_per_building))
        self.total_moves = 0
        self.approved_policies = 0
        self.rejected_policies = 0
        self.initial_moves = 0
        self.communities = []
        self.citizens = []
        self.history = []
        self.move_events = []
        self.monthly_move_counts = []
        self.neighborhood_snapshots = []
        self.vote_events = []

        self._log("Inicializando modelo de A Coruna...")
        self._log("Cargando datos de barrios...")
        self.neighborhood_data = self._load_neighborhood_data()
        self._log("Cargando datos de edificios...")
        self.building_data = self._load_building_data(max_buildings=max_buildings)
        self._log(f"Creando comunidades por edificio: {len(self.building_data)} edificios")
        self._create_communities()
        self._log("Generando ciudadanos iniciales...")
        self._create_citizens()
        self._record_metrics()
        self._log(
            f"Inicializacion completada: {len(self.communities)} comunidades y {len(self.citizens)} ciudadanos"
        )

    def _log(self, message: str):
        if self.verbose:
            print(f"[modelo] {message}")

    def _load_neighborhood_data(self) -> pd.DataFrame:
        renta = pd.read_csv(self.data_dir / "renta_estimada_barrios.csv")
        precios = pd.read_csv(self.data_dir / "plantilla_precios_barrios.csv")
        score = pd.read_csv(self.data_dir / "score_ecologico_final.csv")
        reciclaje = pd.read_csv(self.data_dir / "accesibilidad_reciclaje_por_barrio.csv")

        renta = renta.drop(columns=[col for col in renta.columns if col.startswith("Unnamed")], errors="ignore")
        score_barrio = score.groupby("barrio", as_index=False)["score_norm"].mean()

        if "precio_m2" not in renta.columns:
            df = renta.merge(precios, on="barrio", how="inner")
        else:
            df = renta.copy()
        df = df.merge(score_barrio, on="barrio", how="left")
        df = df.merge(reciclaje[["barrio", "distancia_media"]], on="barrio", how="left")

        df["score_norm"] = df["score_norm"].fillna(df["score_norm"].median())
        df["distancia_media"] = df["distancia_media"].fillna(df["distancia_media"].median())
        weights = self.config["data_weights"]

        distance_norm = (df["distancia_media"] - df["distancia_media"].min()) / (
            df["distancia_media"].max() - df["distancia_media"].min()
        )
        df["recycling_access"] = 1 - distance_norm.fillna(weights["missing_recycling_access"])
        df["ecological_base"] = (
            weights["neighborhood_score_weight"] * df["score_norm"]
            + weights["neighborhood_recycling_weight"] * df["recycling_access"]
        ).clip(0, 1)
        df["income_monthly"] = df["renta_estimada"] / 12.0

        price_norm = (df["precio_m2"] - df["precio_m2"].min()) / (df["precio_m2"].max() - df["precio_m2"].min())
        income_norm = (df["renta_estimada"] - df["renta_estimada"].min()) / (
            df["renta_estimada"].max() - df["renta_estimada"].min()
        )
        df["economic_pressure"] = (
            weights["economic_pressure_price_weight"] * price_norm
            + weights["economic_pressure_income_weight"] * (1 - income_norm)
        ).clip(0, 1)
        df["economic_level_barrio"] = income_norm.clip(0, 1)
        return df.sort_values("barrio").reset_index(drop=True)

    def _load_building_data(self, max_buildings: int | None) -> pd.DataFrame:
        buildings = pd.read_csv(self.data_dir / "edificios_con_barrio_completo.csv")
        score_building = pd.read_csv(self.data_dir / "score_ecologico_final.csv")[["building_id", "score_norm"]]

        merged = buildings.merge(
            self.neighborhood_data[
                [
                    "barrio",
                    "precio_m2",
                    "income_monthly",
                    "recycling_access",
                    "ecological_base",
                    "economic_pressure",
                    "economic_level_barrio",
                ]
            ],
            on="barrio",
            how="left",
        )
        merged = merged.merge(score_building, left_on="id", right_on="building_id", how="left")
        merged["score_norm"] = merged["score_norm"].fillna(merged["ecological_base"])
        weights = self.config["data_weights"]
        merged["building_ecology"] = (
            weights["building_score_weight"] * merged["score_norm"]
            + weights["building_recycling_weight"] * merged["recycling_access"]
        ).clip(0, 1)

        if max_buildings is not None:
            per_barrio = max(1, max_buildings // max(1, merged["barrio"].nunique()) + 1)
            sampled_frames = []
            for _, frame in merged.groupby("barrio", sort=False):
                sampled_frames.append(frame.sample(min(len(frame), per_barrio), random_state=self._seed_for_pandas()))
            merged = pd.concat(sampled_frames, ignore_index=True)
            merged = merged.sample(min(len(merged), max_buildings), random_state=self._seed_for_pandas()).copy()

        return merged.sort_values(["barrio", "id"]).reset_index(drop=True)

    def _seed_for_pandas(self) -> int:
        return int(self.random.random() * 10_000_000)

    def _create_communities(self):
        for row in self.building_data.itertuples(index=False):
            community = ComunidadCoruna(
                model=self,
                building_id=row.id,
                barrio=row.barrio,
                lat=row.lat,
                lon=row.lon,
                ecological_level=row.building_ecology,
                recycling_access=row.recycling_access,
                average_income=row.income_monthly,
                price_m2=row.precio_m2,
                capacity=self.citizens_per_building,
            )
            self.communities.append(community)

        self.communities_by_barrio = {}
        for community in self.communities:
            self.communities_by_barrio.setdefault(community.barrio, []).append(community)

    def _create_citizens(self):
        total_communities = len(self.communities)
        checkpoint = max(1, total_communities // 10)

        for index, community in enumerate(self.communities, start=1):
            initial_residents = self._initial_residents_for_community()
            for _ in range(initial_residents):
                population = self.config["population"]
                salary = max(
                    population["salary_min"],
                    self.random.gauss(
                        community.average_income,
                        community.average_income * population["salary_std_fraction"],
                    ),
                )
                neighborhood_row = self.neighborhood_data.loc[self.neighborhood_data["barrio"] == community.barrio].iloc[0]
                economic_level = np.clip(
                    self.random.gauss(neighborhood_row["economic_level_barrio"], population["economic_level_std"]),
                    0,
                    1,
                )
                ecological_awareness = np.clip(
                    self.random.gauss(community.ecological_level, population["ecological_awareness_std"]),
                    0,
                    1,
                )
                economic_awareness = np.clip(
                    self.random.gauss(neighborhood_row["economic_pressure"], population["economic_awareness_std"]),
                    0,
                    1,
                )
                comfort_preference = np.clip(
                    self.random.uniform(population["comfort_preference_min"], population["comfort_preference_max"]),
                    0,
                    1,
                )
                citizen = CiudadanoCoruna(
                    model=self,
                    community=community,
                    salary=salary,
                    economic_level=economic_level,
                    ecological_awareness=ecological_awareness,
                    economic_awareness=economic_awareness,
                    comfort_preference=comfort_preference,
                )
                self.citizens.append(citizen)

            if self.verbose and (index == total_communities or index % checkpoint == 0):
                self._log(
                    f"Ciudadanos creados en {index}/{total_communities} edificios "
                    f"({len(self.citizens)} ciudadanos acumulados)"
                )

    def _initial_residents_for_community(self) -> int:
        # Distribucion beta sesgada a ocupaciones altas:
        # aumenta la media inicial hacia 25-27 vecinos, pero sin fijar
        # siempre valores cercanos al maximo.
        population = self.config["population"]
        beta_sample = self.random.betavariate(
            population["occupancy_beta_alpha"],
            population["occupancy_beta_beta"],
        )
        initial_count = int(
            round(
                self.min_initial_occupancy
                + beta_sample * (self.citizens_per_building - self.min_initial_occupancy)
            )
        )
        return max(1, min(self.citizens_per_building, initial_count))

    def get_move_candidates(self, citizen: CiudadanoCoruna, sample_size: int | None = None):
        moving = self.config["moving"]
        if sample_size is None:
            sample_size = moving["candidate_sample_size"]
        same_barrio = self.communities_by_barrio.get(citizen.community.barrio, [])
        affordable = [
            community
            for community in self.communities
            if abs(community.price_m2 - citizen.community.price_m2) <= moving["same_price_band_eur_m2"]
        ]

        richer_barrios = []
        if citizen.economic_level > moving["rich_economic_level_threshold"]:
            richer_barrios = [
                community
                for community in self.communities
                if community.price_m2 >= citizen.community.price_m2
            ]

        candidate_pool = [community for community in same_barrio if community is not citizen.community]
        candidate_pool.extend(self.random.sample(affordable, min(sample_size, len(affordable))) if affordable else [])
        if richer_barrios:
            candidate_pool.extend(
                self.random.sample(richer_barrios, min(moving["rich_candidates_sample_size"], len(richer_barrios)))
            )

        unique_candidates = []
        seen = set()
        for community in candidate_pool:
            if community.building_id not in seen:
                unique_candidates.append(community)
                seen.add(community.building_id)
        return unique_candidates

    def register_move(self, origin_barrio: str, destination_barrio: str):
        self.move_events.append(
            {
                "day": self.day,
                "origin_barrio": origin_barrio,
                "destination_barrio": destination_barrio,
            }
        )

    def register_vote(
        self,
        barrio: str,
        building_id: str,
        proposal_name: str,
        approved: bool,
        support_rate: float,
        votes_in_favor: int,
        total_votes: int,
    ):
        self.vote_events.append(
            {
                "day": self.day,
                "barrio": barrio,
                "building_id": building_id,
                "proposal_name": proposal_name,
                "approved": bool(approved),
                "support_rate": float(support_rate),
                "votes_in_favor": int(votes_in_favor),
                "total_votes": int(total_votes),
            }
        )

    def _monthly_neighborhood_snapshot(self):
        rows = []
        for barrio, communities in self.communities_by_barrio.items():
            residents = [resident for community in communities for resident in community.residents]
            if not residents:
                continue
            rows.append(
                {
                    "day": self.day,
                    "barrio": barrio,
                    "residentes": len(residents),
                    "salario_medio": np.mean([resident.salary for resident in residents]),
                    "dinero_medio": np.mean([resident.money for resident in residents]),
                    "eco_media": np.mean([resident.ecological_awareness for resident in residents]),
                    "econ_media": np.mean([resident.economic_awareness for resident in residents]),
                    "umbral_medio": np.mean([resident.moving_threshold for resident in residents]),
                    "ecologia_comunidad_media": np.mean([community.ecological_level for community in communities]),
                }
            )
        if rows:
            self.neighborhood_snapshots.extend(rows)

    def _gini_index(self, values: list[float]) -> float:
        if not values:
            return 0.0

        array = np.asarray(values, dtype=float)
        array = array[np.isfinite(array)]
        if array.size == 0:
            return 0.0

        array = np.clip(array, 0.0, None)
        total = array.sum()
        if total == 0:
            return 0.0

        sorted_array = np.sort(array)
        n_values = sorted_array.size
        index = np.arange(1, n_values + 1)
        gini = (2 * np.sum(index * sorted_array)) / (n_values * total) - (n_values + 1) / n_values
        return float(gini)

    def _record_metrics(self):
        ecological_awareness_values = [citizen.ecological_awareness for citizen in self.citizens]
        economic_awareness_values = [citizen.economic_awareness for citizen in self.citizens]
        money_values = [citizen.money for citizen in self.citizens]
        spending_values = [citizen.last_spending_percentage for citizen in self.citizens]
        satisfaction_values = [citizen.satisfaction for citizen in self.citizens]
        moving_threshold_values = [citizen.moving_threshold for citizen in self.citizens]

        avg_eco = float(np.mean(ecological_awareness_values))
        avg_econ = float(np.mean(economic_awareness_values))
        avg_money = float(np.mean(money_values))
        avg_spending = float(np.mean(spending_values))
        avg_satisfaction = float(np.mean(satisfaction_values))
        avg_regulation = float(np.mean([community.regulation_level for community in self.communities]))
        avg_community_eco = float(np.mean([community.ecological_level for community in self.communities]))
        avg_threshold = float(np.mean(moving_threshold_values))
        ecological_polarization = float(np.std(ecological_awareness_values))
        economic_inequality = self._gini_index(money_values)

        self.history.append(
            {
                "day": self.day,
                "avg_ecological_awareness": avg_eco,
                "avg_economic_awareness": avg_econ,
                "avg_money": avg_money,
                "avg_spending_percentage": avg_spending,
                "avg_satisfaction": avg_satisfaction,
                "avg_regulation": avg_regulation,
                "avg_community_ecology": avg_community_eco,
                "avg_moving_threshold": avg_threshold,
                "ecological_polarization": ecological_polarization,
                "gini_money": economic_inequality,
                "total_moves": self.total_moves,
                "approved_policies": self.approved_policies,
                "rejected_policies": self.rejected_policies,
            }
        )

    def step(self):
        self.day += 1
        self._log(f"Dia {self.day}: actualizando ciudadanos")

        self.random.shuffle(self.citizens)
        for citizen in self.citizens:
            citizen.daily_step()

        monthly_interval = self.config["simulation"]["monthly_interval_days"]
        if self.day % monthly_interval == 0:
            self._log(f"Procesando mes {self.day // monthly_interval}: pagos, mudanzas y votaciones")
            

            self.random.shuffle(self.citizens)
            for citizen in self.citizens:
                citizen.pay_monthly_costs()

            for citizen in self.citizens:
                citizen.compute_satisfaction()

            for community in self.communities:
                community.hold_vote()

            self.monthly_move_counts.append({"day": self.day, "moves": self.total_moves - self.initial_moves})
            self._monthly_neighborhood_snapshot()
            self._log(
                f"Mes {self.day // monthly_interval} completado: {self.total_moves - self.initial_moves} mudanzas, "
                f"{self.approved_policies} medidas aprobadas acumuladas"
            )
            self.initial_moves = self.total_moves

        self._record_metrics()

    def run_model(self, days: int | None = None):
        if days is None:
            days = self.config["simulation"]["days"]
        self._log(f"Iniciando simulacion de {days} dias")
        for _ in range(days):
            self.step()
        self._log("Simulacion finalizada")

    def history_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)

    def moves_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.move_events)

    def monthly_moves_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.monthly_move_counts)

    def neighborhood_snapshots_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.neighborhood_snapshots)

    def votes_dataframe(self) -> pd.DataFrame:
        votes_df = pd.DataFrame(self.vote_events)
        if votes_df.empty:
            return votes_df

        aggregated = (
            votes_df.groupby("day", as_index=False)
            .agg(
                approved=("approved", "sum"),
                support_rate=("support_rate", "mean"),
            )
            .sort_values("day")
            .reset_index(drop=True)
        )
        aggregated["approved"] = aggregated["approved"].astype(int)
        return aggregated

    def neighborhood_summary(self) -> pd.DataFrame:
        rows = []
        for barrio, communities in self.communities_by_barrio.items():
            residents = [resident for community in communities for resident in community.residents]
            rows.append(
                {
                    "barrio": barrio,
                    "edificios": len(communities),
                    "residentes": len(residents),
                    "viviendas_vacias": sum(c.vacant_homes() for c in communities),
                    "salario_medio": np.mean([r.salary for r in residents]) if residents else 0.0,
                    "dinero_medio": np.mean([r.money for r in residents]) if residents else 0.0,
                    "ecologia_barrio": np.mean([c.ecological_level for c in communities]) if communities else 0.0,
                    "regulacion_media": np.mean([c.regulation_level for c in communities]) if communities else 0.0,
                    "cuota_media": np.mean([c.monthly_fee_per_resident() for c in communities]) if communities else 0.0,
                    "conciencia_eco_media": np.mean([r.ecological_awareness for r in residents]) if residents else 0.0,
                    "conciencia_econ_media": np.mean([r.economic_awareness for r in residents]) if residents else 0.0,
                    "umbral_mudanza_medio": np.mean([r.moving_threshold for r in residents]) if residents else 0.0,
                    "satisfaccion_media": np.mean([r.satisfaction for r in residents]) if residents else 0.0,
                }
            )

        summary = pd.DataFrame(rows).sort_values("barrio").reset_index(drop=True)
        if not summary.empty:
            salary_cut = summary["salario_medio"].median()
            eco_cut = summary["ecologia_barrio"].median()
            summary["segmento_socioecologico"] = np.select(
                [
                    (summary["salario_medio"] < salary_cut) & (summary["ecologia_barrio"] >= eco_cut),
                    (summary["salario_medio"] >= salary_cut) & (summary["ecologia_barrio"] >= eco_cut),
                    (summary["salario_medio"] < salary_cut) & (summary["ecologia_barrio"] < eco_cut),
                ],
                [
                    "pobre_ecologico",
                    "rico_ecologico",
                    "pobre_no_ecologico",
                ],
                default="rico_no_ecologico",
            )
        return summary

    def citizen_summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "citizen_id": [citizen.unique_id for citizen in self.citizens],
                "building_id": [citizen.community.building_id for citizen in self.citizens],
                "home_id": [citizen.home.home_id for citizen in self.citizens],
                "valor_vivienda": [citizen.home.value for citizen in self.citizens],
                "barrio": [citizen.community.barrio for citizen in self.citizens],
                "salario": [citizen.salary for citizen in self.citizens],
                "nivel_economico": [citizen.economic_level for citizen in self.citizens],
                "umbral_mudanza": [citizen.moving_threshold for citizen in self.citizens],
                "dinero": [citizen.money for citizen in self.citizens],
                "conciencia_ecologica": [citizen.ecological_awareness for citizen in self.citizens],
                "conciencia_economica": [citizen.economic_awareness for citizen in self.citizens],
                "porcentaje_gasto": [citizen.last_spending_percentage for citizen in self.citizens],
                "satisfaccion": [citizen.satisfaction for citizen in self.citizens],
            }
        )

    def community_summary(self) -> pd.DataFrame:
        rows = []
        for community in self.communities:
            residents = community.residents
            rows.append(
                {
                    "building_id": community.building_id,
                    "barrio": community.barrio,
                    "lat": community.lat,
                    "lon": community.lon,
                    "residentes": len(residents),
                    "viviendas_vacias": community.vacant_homes(),
                    "ecologia_comunidad": community.ecological_level,
                    "regulacion": community.regulation_level,
                    "precio_m2": community.price_m2,
                    "cuota_mensual": community.monthly_fee_per_resident(),
                    "salario_medio": np.mean([r.salary for r in residents]) if residents else 0.0,
                    "umbral_medio": np.mean([r.moving_threshold for r in residents]) if residents else 0.0,
                }
            )
        return pd.DataFrame(rows)

    def save_outputs(self, output_dir: str | Path = "salidas_modelo"):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        self._log(f"Guardando resultados en {output_path} ...")

        history_df = self.history_dataframe()
        neighborhoods_df = self.neighborhood_summary()
        citizens_df = self.citizen_summary()
        communities_df = self.community_summary()
        moves_df = self.moves_dataframe()
        monthly_moves_df = self.monthly_moves_dataframe()
        snapshots_df = self.neighborhood_snapshots_dataframe()
        votes_df = self.votes_dataframe()

        history_df.to_csv(output_path / "evolucion_modelo_coruna.csv", index=False)
        neighborhoods_df.to_csv(output_path / "resumen_barrios_coruna.csv", index=False)
        citizens_df.to_csv(output_path / "resumen_ciudadanos_coruna.csv", index=False)
        communities_df.to_csv(output_path / "resumen_comunidades_coruna.csv", index=False)
        moves_df.to_csv(output_path / "movimientos_ciudadanos_coruna.csv", index=False)
        monthly_moves_df.to_csv(output_path / "movimientos_mensuales_coruna.csv", index=False)
        snapshots_df.to_csv(output_path / "evolucion_barrios_coruna.csv", index=False)
        votes_df.to_csv(output_path / "votaciones_medidas_coruna.csv", index=False)

        self._save_plots(
            output_path,
            history_df,
            neighborhoods_df,
            citizens_df,
            moves_df,
            monthly_moves_df,
            snapshots_df,
            votes_df,
        )
        self._log("Resultados y graficas guardados")

    def _save_plots(
        self,
        output_path: Path,
        history_df: pd.DataFrame,
        neighborhoods_df: pd.DataFrame,
        citizens_df: pd.DataFrame,
        moves_df: pd.DataFrame,
        monthly_moves_df: pd.DataFrame,
        snapshots_df: pd.DataFrame,
        votes_df: pd.DataFrame,
    ):
        # Series historicas principales
        plt.figure(figsize=(10, 5))
        plt.plot(history_df["day"], history_df["avg_community_ecology"], label="Ecologia media barrios")
        plt.plot(history_df["day"], history_df["avg_ecological_awareness"], label="Conciencia ecologica media")
        plt.xlabel("Dia")
        plt.ylabel("Nivel")
        plt.title("Evolucion ecologica en A Coruna")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path / "evolucion_ecologica.png")
        plt.close()

        plt.figure(figsize=(10, 5))
        plt.plot(history_df["day"], history_df["avg_money"], label="Dinero medio", color="#1b5e20")
        plt.xlabel("Dia")
        plt.ylabel("Euros")
        plt.title("Dinero medio de los ciudadanos")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path / "dinero_medio_ciudadanos.png")
        plt.close()

        plt.figure(figsize=(10, 5))
        plt.plot(history_df["day"], history_df["avg_spending_percentage"], label="Porcentaje gasto medio", color="#ef6c00")
        plt.xlabel("Dia")
        plt.ylabel("Proporcion")
        plt.ylim(0, 1)
        plt.title("Porcentaje medio de gasto del salario")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path / "porcentaje_gasto_medio.png")
        plt.close()

        plt.figure(figsize=(10, 5))
        plt.plot(history_df["day"], history_df["avg_moving_threshold"], label="Umbral medio mudanza", color="#6a1b9a")
        plt.xlabel("Dia")
        plt.ylabel("Proporcion")
        plt.ylim(0, 1)
        plt.title("Umbral medio de mudanza")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path / "umbral_medio_mudanza.png")
        plt.close()

        plt.figure(figsize=(10, 5))
        plt.plot(history_df["day"], history_df["approved_policies"], label="Medidas aprobadas")
        plt.plot(history_df["day"], history_df["rejected_policies"], label="Medidas rechazadas")
        plt.xlabel("Dia")
        plt.ylabel("Acumulado")
        plt.title("Votaciones sobre medidas ecologicas")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path / "votaciones_ecologicas.png")
        plt.close()

        # Movilidad y segregacion espacial
        if not monthly_moves_df.empty:
            plt.figure(figsize=(10, 5))
            plt.bar(monthly_moves_df["day"].astype(str), monthly_moves_df["moves"], color="#3c7dd9")
            plt.xticks(rotation=45)
            plt.xlabel("Dia del corte mensual")
            plt.ylabel("Mudanzas")
            plt.title("Mudanzas mensuales")
            plt.tight_layout()
            plt.savefig(output_path / "mudanzas_mensuales.png")
            plt.close()

        if not moves_df.empty:
            move_matrix = (
                moves_df.groupby(["origin_barrio", "destination_barrio"])
                .size()
                .unstack(fill_value=0)
                .sort_index()
            )
            move_matrix_log = move_matrix + 1
            plt.figure(figsize=(12, 10))
            plt.imshow(
                move_matrix_log.values,
                cmap="YlOrRd",
                aspect="auto",
                norm=LogNorm(vmin=1, vmax=move_matrix_log.values.max()),
            )
            plt.colorbar(label="Mudanzas + 1 (escala logaritmica)")
            plt.xticks(range(len(move_matrix.columns)), move_matrix.columns, rotation=90, fontsize=7)
            plt.yticks(range(len(move_matrix.index)), move_matrix.index, fontsize=7)
            plt.xlabel("Barrio destino")
            plt.ylabel("Barrio origen")
            plt.title("Mapa de flujos de mudanza entre barrios en escala logaritmica")
            plt.tight_layout()
            plt.savefig(output_path / "flujos_mudanza_barrios.png")
            plt.close()

        if not neighborhoods_df.empty:
            plt.figure(figsize=(11, 7))
            colors = neighborhoods_df["ecologia_barrio"]
            r = neighborhoods_df["residentes"]

            min_size = 100
            max_size = 1000

            sizes = min_size + (r - r.min()) * (max_size - min_size) / (r.max() - r.min())
            plt.scatter(
                neighborhoods_df["salario_medio"],
                neighborhoods_df["ecologia_barrio"],
                s=sizes,
                c=colors,
                cmap="viridis",
                alpha=0.75,
                edgecolors="black",
                linewidths=0.3,
            )
            for row in neighborhoods_df.itertuples(index=False):
                plt.text(row.salario_medio, row.ecologia_barrio, row.barrio, fontsize=7)
            plt.xlabel("Salario medio")
            plt.ylabel("Ecologia media del barrio")
            plt.title("Segregacion socioecologica por barrio")
            plt.colorbar(label="Ecologia media")
            plt.tight_layout()
            plt.savefig(output_path / "segregacion_socioecologica_barrios.png")
            plt.close()

            segment_counts = neighborhoods_df["segmento_socioecologico"].value_counts().sort_index()
            plt.figure(figsize=(9, 5))
            plt.bar(segment_counts.index, segment_counts.values, color=["#4daf4a", "#377eb8", "#ff7f00", "#e41a1c"])
            plt.xticks(rotation=20)
            plt.ylabel("Numero de barrios")
            plt.title("Tipos de barrio al final de la simulacion")
            plt.tight_layout()
            plt.savefig(output_path / "tipos_barrios_socioecologicos.png")
            plt.close()

        if not snapshots_df.empty:
            snapshots = snapshots_df.copy()
            salary_cut = snapshots["salario_medio"].median()
            eco_cut = snapshots["ecologia_comunidad_media"].median()
            snapshots["segmento"] = np.select(
                [
                    (snapshots["salario_medio"] < salary_cut) & (snapshots["ecologia_comunidad_media"] >= eco_cut),
                    (snapshots["salario_medio"] >= salary_cut) & (snapshots["ecologia_comunidad_media"] >= eco_cut),
                    (snapshots["salario_medio"] < salary_cut) & (snapshots["ecologia_comunidad_media"] < eco_cut),
                ],
                ["pobre_ecologico", "rico_ecologico", "pobre_no_ecologico"],
                default="rico_no_ecologico",
            )
            timeline = snapshots.groupby(["day", "segmento"]).size().unstack(fill_value=0)
            plt.figure(figsize=(11, 6))
            for column in timeline.columns:
                plt.plot(timeline.index, timeline[column], label=column)
            plt.xlabel("Dia")
            plt.ylabel("Numero de barrios")
            plt.title("Evolucion de la segregacion socioecologica")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_path / "evolucion_segregacion_barrios.png")
            plt.close()

        self._save_advanced_plots(output_path, history_df, citizens_df, votes_df)

    def _save_advanced_plots(
        self,
        output_path: Path,
        history_df: pd.DataFrame,
        citizens_df: pd.DataFrame,
        votes_df: pd.DataFrame,
    ):
        # Distribuciones ciudadanas y relaciones individuales
        if not citizens_df.empty:
            plt.figure(figsize=(10, 5))
            plt.hist(citizens_df["conciencia_ecologica"], bins=20, color="#43a047", edgecolor="black", alpha=0.85)
            plt.xlabel("Conciencia ecologica")
            plt.ylabel("Numero de ciudadanos")
            plt.title("Distribucion de conciencia ecologica")
            plt.tight_layout()
            plt.savefig(output_path / "distribucion_conciencia_ecologica.png")
            plt.close()

            plt.figure(figsize=(10, 5))
            plt.hist(citizens_df["dinero"], bins=20, color="#2e7d32", edgecolor="black", alpha=0.85)
            plt.xlabel("Dinero")
            plt.ylabel("Numero de ciudadanos")
            plt.title("Distribucion de riqueza")
            plt.tight_layout()
            plt.savefig(output_path / "distribucion_riqueza_ciudadanos.png")
            plt.close()

            plt.figure(figsize=(10, 6))
            plt.scatter(
                citizens_df["salario"],
                citizens_df["conciencia_ecologica"],
                alpha=0.45,
                color="#1565c0",
                edgecolors="none",
            )
            plt.xlabel("Salario")
            plt.ylabel("Conciencia ecologica")
            plt.title("Relacion entre riqueza y conciencia ecologica")
            plt.tight_layout()
            plt.savefig(output_path / "relacion_riqueza_ecologia.png")
            plt.close()

            plt.figure(figsize=(10, 6))
            plt.scatter(
                citizens_df["conciencia_economica"],
                citizens_df["conciencia_ecologica"],
                alpha=0.45,
                color="#8e24aa",
                edgecolors="none",
            )
            plt.xlabel("Conciencia economica")
            plt.ylabel("Conciencia ecologica")
            plt.title("Conflicto entre economia y ecologia")
            plt.tight_layout()
            plt.savefig(output_path / "economia_vs_ecologia.png")
            plt.close()

        # Series historicas avanzadas
        if not history_df.empty and "ecological_polarization" in history_df:
            plt.figure(figsize=(10, 5))
            plt.plot(
                history_df["day"],
                history_df["ecological_polarization"],
                color="#c62828",
                label="Desviacion estandar ecologica",
            )
            plt.xlabel("Dia")
            plt.ylabel("Desviacion estandar")
            plt.title("Polarizacion ecologica")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_path / "polarizacion_ecologica.png")
            plt.close()

        if not votes_df.empty:
            plt.figure(figsize=(10, 5))
            plt.plot(votes_df["day"], votes_df["support_rate"], color="#00897b", marker="o", label="Apoyo medio")
            plt.xlabel("Dia")
            plt.ylabel("Porcentaje de apoyo")
            plt.ylim(0, 1)
            plt.title("Apoyo politico a medidas ecologicas")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_path / "apoyo_politico_ecologico.png")
            plt.close()

        if not history_df.empty and "gini_money" in history_df:
            plt.figure(figsize=(10, 5))
            plt.plot(history_df["day"], history_df["gini_money"], color="#f4511e", label="Indice de Gini")
            plt.xlabel("Dia")
            plt.ylabel("Indice")
            plt.ylim(0, 1)
            plt.title("Desigualdad economica")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_path / "desigualdad_economica_gini.png")
            plt.close()
