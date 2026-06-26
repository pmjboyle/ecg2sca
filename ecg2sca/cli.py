import os
import sys
import argparse
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .predict import (
    load_encoder,
    load_classifier,
    run_batch,
    run_batch_csv,
)
from .downloader import download_encoder

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

log = logging.getLogger("ecg2sca")

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENCODER_PATH = str(PACKAGE_ROOT / "models" / "encoder_median.h5")
DEFAULT_BUNDLE_PATH = str(PACKAGE_ROOT / "models" / "lasso_logreg_bundle.joblib")
ENCODER_DOWNLOAD_URL = "https://media.githubusercontent.com/media/broadinstitute/ml4h/master/model_zoo/ECG_PheWAS/encoder_median.h5"

def self_test(encoder_path: str, bundle_path: str, run_encoder: bool = False) -> dict:
    """
    Run lightweight self checks: files present, TensorFlow imports, optional encoder load.
    """
    results = {}

    results["encoder_path"] = encoder_path
    results["bundle_path"] = bundle_path
    results["encoder_file_exists"] = os.path.isfile(encoder_path)
    results["bundle_file_exists"] = os.path.isfile(bundle_path)

    try:
        import tensorflow as tf
        results["tensorflow"] = tf.__version__
    except Exception as e:
        results["tensorflow"] = f"IMPORT_ERROR: {e}"

    try:
        import tensorflow_addons as tfa
        results["tensorflow_addons"] = getattr(tfa, "__version__", "installed")
    except Exception as e:
        results["tensorflow_addons"] = f"NOT_INSTALLED: {e}"

    if run_encoder:
        if not results.get("encoder_file_exists"):
            log.info(f"VAE encoder weights missing for self_test. Downloading to {encoder_path}...")
            try:
                download_encoder(ENCODER_DOWNLOAD_URL, encoder_path)
                results["encoder_file_exists"] = os.path.isfile(encoder_path)
            except Exception as e:
                results["encoder_download_error"] = f"DOWNLOAD_FAILED: {e}"

        if results.get("encoder_file_exists"):
            try:
                enc = load_encoder(encoder_path)
                results["encoder_input_shape"] = getattr(enc, "input_shape", None)
                results["encoder_output_shape"] = getattr(enc, "output_shape", None)
            except Exception as e:
                results["encoder_load_error"] = str(e)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="ECG2SCA: Predict SCA risk from GE MUSE XML or raw CSV ECG files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a directory of XMLs
  ecg2sca --input_dir /path/to/xmls --output_csv predictions.csv

  # Process a directory of CSV waveforms
  ecg2sca --input_dir /path/to/csvs --output_csv predictions.csv

  # Process a single file
  ecg2sca --input_file /path/to/file.xml --output_csv pred.csv
""",
    )

    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--input_dir", type=str, help="Directory containing ECG files")
    group.add_argument("--input_file", type=str, help="Path to a single ECG file")

    parser.add_argument(
        "--self_test",
        action="store_true",
        help="Run quick self-check and exit",
    )

    parser.add_argument(
        "--run_encoder_load",
        action="store_true",
        help="During --self_test, attempt to load encoder",
    )

    parser.add_argument(
        "--output_csv",
        type=str,
        help="Output CSV path for predictions",
    )

    parser.add_argument(
        "--encoder_path",
        type=str,
        default=DEFAULT_ENCODER_PATH,
        help="Path to encoder_median.h5",
    )

    parser.add_argument(
        "--bundle_path",
        type=str,
        default=DEFAULT_BUNDLE_PATH,
        help="Path to lasso_logreg_bundle.joblib",
    )

    args = parser.parse_args()

    if args.self_test:
        results = self_test(
            args.encoder_path,
            args.bundle_path,
            run_encoder=args.run_encoder_load,
        )

        print("\nECG2SCA self_test results:\n")
        for k, v in results.items():
            print(f"  {k}: {v}")
        print("")

        return

    if not args.output_csv:
        parser.error("--output_csv is required unless using --self_test")

    if not args.input_file and not args.input_dir:
        parser.error("Either --input_file or --input_dir must be specified unless using --self_test")

    # Check and download encoder weights if missing
    if not os.path.exists(args.encoder_path):
        if args.encoder_path == DEFAULT_ENCODER_PATH or not os.path.isdir(args.encoder_path):
            log.info(f"VAE encoder weights not found locally. Downloading to {args.encoder_path}...")
            try:
                download_encoder(ENCODER_DOWNLOAD_URL, args.encoder_path)
            except Exception as e:
                log.error(f"Could not retrieve VAE encoder weights: {e}")
                sys.exit(1)

    if args.input_file:
        if not os.path.isfile(args.input_file):
            log.error(f"File not found: {args.input_file}")
            sys.exit(1)

        paths = [args.input_file]

    else:
        if not os.path.isdir(args.input_dir):
            log.error(f"Directory not found: {args.input_dir}")
            sys.exit(1)

        paths = sorted(
            [
                os.path.join(args.input_dir, f)
                for f in os.listdir(args.input_dir)
                if f.lower().endswith(".xml") or f.lower().endswith(".csv")
            ]
        )

    if not paths:
        log.error("No ECG XML or CSV files found.")
        sys.exit(1)

    log.info(f"Found {len(paths)} file(s) to process.")

    log.info("Loading VAE encoder...")
    encoder = load_encoder(args.encoder_path)

    log.info("Loading classifier bundle...")
    model, scaler, feature_names, thresholds = load_classifier(args.bundle_path)

    xml_paths = [p for p in paths if p.lower().endswith(".xml")]
    csv_paths = [p for p in paths if p.lower().endswith(".csv")]

    df_results = pd.DataFrame()

    if xml_paths:
        log.info(f"Running inference on {len(xml_paths)} XML file(s)...")
        df_xml = run_batch(
            xml_paths,
            encoder,
            model,
            scaler,
            feature_names,
            thresholds,
        )
        df_results = pd.concat([df_results, df_xml], ignore_index=True)

    if csv_paths:
        log.info(f"Running inference on {len(csv_paths)} CSV file(s)...")
        df_csv = run_batch_csv(
            csv_paths,
            encoder,
            model,
            scaler,
            feature_names,
            thresholds,
        )
        df_results = pd.concat([df_results, df_csv], ignore_index=True)

    # Calculate threshold flagging columns
    if not df_results.empty and "sca_risk_score" in df_results.columns:
        for thr_name, thr_val in thresholds.items():
            col = f"flagged_{thr_name.replace(' ', '_').lower()}"
            df_results[col] = np.where(
                df_results["sca_risk_score"].isna(),
                np.nan,
                (df_results["sca_risk_score"] >= thr_val).astype(float)
            )

    output_dir = os.path.dirname(os.path.abspath(args.output_csv))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    df_results.to_csv(args.output_csv, index=False)
    log.info(f"Results saved to {args.output_csv}")

    print("\n" + "=" * 60)
    print(" ECG2SCA — Prediction Summary")
    print("=" * 60)
    print(f" Total files processed : {len(df_results)}")

    if "sca_risk_score" in df_results.columns:
        print(f" Successful predictions: {df_results['sca_risk_score'].notna().sum()}")
        print(f" Failed predictions    : {df_results['sca_risk_score'].isna().sum()}")

        if df_results["sca_risk_score"].notna().any():
            print("\n Risk score statistics:")
            print(f" Mean : {df_results['sca_risk_score'].mean():.4f}")
            print(f" Min  : {df_results['sca_risk_score'].min():.4f}")
            print(f" Max  : {df_results['sca_risk_score'].max():.4f}")

        for thr_name, thr_val in thresholds.items():
            col = f"flagged_{thr_name.replace(' ', '_').lower()}"
            if col in df_results.columns:
                flagged = df_results[col].sum()
                print(
                    f"\n Threshold '{thr_name}' >= {thr_val:.4f}: "
                    f"{flagged}/{len(df_results)} flagged"
                )

    print("=" * 60)


if __name__ == "__main__":
    main()
