import os
import warnings
import lightkurve as lk
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="lightkurve")

EXOFOP_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=pipe"


def fetch_toi_catalog(n_per_class=25):
    """Download NASA's ExoFOP-TESS catalog and return a balanced CP/FP sample."""
    toi = pd.read_csv(EXOFOP_URL, delimiter="|")

    # Keep Confirmed Planets (CP) and False Positives (FP) with valid periods
    toi = toi[
        toi["TFOPWG Disposition"].isin(["CP", "FP"])
        & (toi["Period (days)"] > 0)
    ].drop_duplicates(subset="TIC ID")

    cols = [
        "TIC ID",
        "TOI",
        "TFOPWG Disposition",
        "Period (days)",
        "Epoch (BJD)",
        "Duration (hours)",
        "Depth (ppm)",
    ]

    cp = toi[toi["TFOPWG Disposition"] == "CP"][cols].head(n_per_class)
    fp = toi[toi["TFOPWG Disposition"] == "FP"][cols].head(n_per_class)
    return pd.concat([cp, fp], ignore_index=True)


def build_dataset(n_per_class=25, save_dir="data/cleaned"):
    """Download, clean, and cache TESS SPOC light curves for a balanced TOI set."""
    os.makedirs(save_dir, exist_ok=True)
    catalog = fetch_toi_catalog(n_per_class=n_per_class)
    records = []

    for i, row in catalog.iterrows():
        tic = int(row["TIC ID"])
        label = row["TFOPWG Disposition"]
        out_path = os.path.join(save_dir, f"TIC_{tic}_{label}.csv")

        # Skip if already downloaded
        if os.path.exists(out_path):
            print(f"[{i+1}/{len(catalog)}] TIC {tic} ({label}) — already cached.")
            records.append({**row.to_dict(), "file_path": out_path})
            continue

        print(f"[{i+1}/{len(catalog)}] Fetching TIC {tic} ({label})...", end=" ")
        try:
            search = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author="SPOC")
            if len(search) == 0:
                print("No SPOC data — skipped.")
                continue

            lc = search[0].download()
            clean_lc = (
                lc.remove_nans()
                .remove_outliers(sigma_upper=5, sigma_lower=20)
                .flatten(window_length=401)
            )

            pd.DataFrame({
                "time": clean_lc.time.value,
                "flux": clean_lc.flux.value,
                "flux_err": clean_lc.flux_err.value,
            }).to_csv(out_path, index=False)

            records.append({**row.to_dict(), "file_path": out_path})
            print(f"Saved! ({len(clean_lc)} pts)")

        except Exception as e:
            print(f"Failed: {e}")

    # Save an index CSV listing every star that downloaded successfully
    index_df = pd.DataFrame(records)
    index_path = os.path.join(os.path.dirname(save_dir), "dataset_index.csv")
    index_df.to_csv(index_path, index=False)
    print(f"\nDone! Saved {len(index_df)} light curves. Index written to {index_path}")
    return index_df
