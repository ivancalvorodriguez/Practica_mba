from model import CityModel


def main():
    print("Arrancando simulacion de A Coruna...")
    model = CityModel(config_path="parametros_simulacion.json")
    model.run_model()
    model.save_outputs(model.config["simulation"]["output_dir"])

    history = model.history_dataframe()
    final_row = history.iloc[-1]
    communities = model.community_summary()

    print("Simulacion completada para A Coruna.")
    print(f"Edificios simulados: {len(communities)}")
    print(f"Ciudadanos simulados: {len(model.citizens)}")
    print(f"Dia final: {int(final_row['day'])}")
    print(f"Conciencia ecologica media: {final_row['avg_ecological_awareness']:.3f}")
    print(f"Conciencia economica media: {final_row['avg_economic_awareness']:.3f}")
    print(f"Ecologia media de barrios: {final_row['avg_community_ecology']:.3f}")
    print(f"Porcentaje medio de gasto: {final_row['avg_spending_percentage']:.3f}")
    print(f"Umbral medio de mudanza: {final_row['avg_moving_threshold']:.3f}")
    print(f"Medidas aprobadas: {int(final_row['approved_policies'])}")
    print(f"Medidas rechazadas: {int(final_row['rejected_policies'])}")
    print(f"Mudanzas acumuladas: {int(final_row['total_moves'])}")
    print(f"Archivos guardados en: {model.config['simulation']['output_dir']}")


if __name__ == "__main__":
    main()
