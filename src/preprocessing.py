features = [
    "traffic_density",
    "horn_events_per_min",
    "avg_speed",
    "signal_wait_time",
    "road_quality_score"
]

def prepare_features(data):
    prepared = data[features].copy()

    for weather in ["Foggy", "Hot", "Rainy"]:
        prepared[f"weather_condition_{weather}"] = (data["weather_condition"] == weather).astype(int)

    levels = ["Expert", "Intermediate"]
    for level in levels:
        prepared[f"driver_experience_level_{level}"] = (
            data["driver_experience_level"] == level
        ).astype(int)

    for feature in features:
        for level in levels:
            name = f"{feature}_{level}"
            if feature == "traffic_density":
                name = f"density_{level.lower()}"
            prepared[name] = prepared[feature] * prepared[f"driver_experience_level_{level}"]

    return prepared
