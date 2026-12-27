"""Environment-configurable settings for the AeroTwin FastAPI backend."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Application paths and server configuration resolved from environment variables."""

    project_root: Path
    registry_path: Path
    checkpoint_dir: Path
    data_archive_path: Path
    processed_csv_path: Path
    assembly_cache_path: Path
    cors_origins: tuple[str, ...]

    @classmethod
    def from_env(cls) -> "Settings":
        default_root = Path(__file__).resolve().parents[3]
        root = Path(os.environ.get("AEROTWIN_ROOT", str(default_root))).resolve()
        registry = Path(
            os.environ.get(
                "AEROTWIN_REGISTRY_PATH",
                str(root / "checkpoints" / "phase9" / "aerotwin_model_registry_phase9.json"),
            )
        )
        ckpt_dir = Path(os.environ.get("AEROTWIN_CHECKPOINT_DIR", str(root / "checkpoints")))
        data_archive = Path(os.environ.get("AEROTWIN_DATA_PATH", str(root / "EEE-HPT-2_Stage.zip")))
        processed_csv = Path(
            os.environ.get(
                "AEROTWIN_PROCESSED_CSV",
                str(root / "data" / "processed" / "eee_hpt_airfoil_surface_clean.csv"),
            )
        )
        assembly_cache = Path(
            os.environ.get(
                "AEROTWIN_ASSEMBLY_CACHE",
                str(root / "data" / "processed" / "turbine_assembly_cache.json"),
            )
        )
        raw_origins = os.environ.get(
            "AEROTWIN_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        )
        origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())
        return cls(
            project_root=root,
            registry_path=registry,
            checkpoint_dir=ckpt_dir,
            data_archive_path=data_archive,
            processed_csv_path=processed_csv,
            assembly_cache_path=assembly_cache,
            cors_origins=origins,
        )
