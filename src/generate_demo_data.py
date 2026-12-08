"""Generate a realistic synthetic urban watershed dataset for reproducible demos.

This script creates 1,500 spatially distributed sample points across a 20 km x 20 km
synthetic urban basin with 10 hydrological, topographic, and land-cover conditioning
factors so the full GeoAI pipeline can be tested without restricted municipal data.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_urban_flood_dataset(
    n_samples: int = 1500,
    seed: int = 42,
    output_path: Path = Path("data/demo_urban_flood_samples.csv"),
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Spatial coordinates in projected meters (20 km x 20 km urban grid)
    x_m = rng.uniform(0, 20_000, n_samples)
    y_m = rng.uniform(0, 20_000, n_samples)

    # Spatially correlated terrain baseline (gentle slope toward river corridor at x=10 km)
    dist_river = np.abs(x_m - 10_000) + rng.normal(0, 400, n_samples)
    dist_to_drainage_m = np.clip(dist_river, 20, 10_000)

    elevation_m = np.clip(42.0 + 0.0018 * dist_to_drainage_m + rng.normal(0, 2.2, n_samples), 35, 75)
    slope_deg = np.clip(rng.gamma(shape=1.6, scale=1.2, size=n_samples), 0.1, 15.0)
    twi = np.clip(11.5 - 0.35 * slope_deg - 0.00025 * dist_to_drainage_m + rng.normal(0, 1.0, n_samples), 3.0, 18.0)
    impervious_pct = np.clip(rng.beta(2.5, 1.8, n_samples) * 100.0, 5.0, 98.0)
    ndvi = np.clip(0.55 - 0.0045 * impervious_pct + rng.normal(0, 0.06, n_samples), -0.1, 0.8)
    rainfall_max1d_mm = np.clip(rng.normal(95.0, 22.0, n_samples), 35.0, 185.0)
    soil_cn = np.clip(62.0 + 0.28 * impervious_pct + rng.normal(0, 4.0, n_samples), 55.0, 96.0)
    drainage_density = np.clip(rng.normal(2.4, 0.7, n_samples), 0.3, 5.5)
    curvature = rng.normal(0.0, 0.4, n_samples)
    hand_m = np.clip(0.0012 * dist_to_drainage_m + rng.normal(1.5, 0.9, n_samples), 0.1, 18.0)

    # Physically grounded log-odds for urban flood occurrence
    logits = (
        -2.2
        + 0.32 * (twi - 9.0)
        + 0.025 * (impervious_pct - 55.0)
        + 0.022 * (rainfall_max1d_mm - 95.0)
        - 0.28 * (hand_m - 5.0)
        - 0.18 * (slope_deg - 2.0)
        - 0.25 * curvature
        + rng.normal(0, 0.75, n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logits))
    flood_label = (prob >= 0.5).astype(int)

    df = pd.DataFrame(
        {
            "x_m": np.round(x_m, 2),
            "y_m": np.round(y_m, 2),
            "elevation_m": np.round(elevation_m, 3),
            "slope_deg": np.round(slope_deg, 3),
            "twi": np.round(twi, 3),
            "hand_m": np.round(hand_m, 3),
            "dist_to_drainage_m": np.round(dist_to_drainage_m, 2),
            "impervious_pct": np.round(impervious_pct, 2),
            "ndvi": np.round(ndvi, 3),
            "rainfall_max1d_mm": np.round(rainfall_max1d_mm, 2),
            "soil_cn": np.round(soil_cn, 2),
            "drainage_density": np.round(drainage_density, 3),
            "curvature": np.round(curvature, 3),
            "flood_label": flood_label,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} synthetic samples (flood rate: {df['flood_label'].mean():.1%}) -> {output_path}")
    return df


if __name__ == "__main__":
    generate_synthetic_urban_flood_dataset()
