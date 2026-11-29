from pathlib import Path


def get_environment_paths():
    # Points to project root: DiabeticRetinopathy
    root = Path(__file__).resolve().parents[2]

    return {
        "PROJECT_DIR": root,
        "SPLIT_DIR": root / "data" / "aptos2019" / "splits",
        "GLPCSI_DIR": root / "data" / "aptos2019" / "preprocessed_glpcsi",
        "RGB_DIR": root / "data" / "aptos2019" / "preprocessed_rgb",
        "RAW_DIR": root / "data" / "aptos2019" / "raw"
    }