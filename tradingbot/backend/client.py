"""Identity and data-path management for Spectline."""

# ============================================================================
# IMPORTS
# ============================================================================

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


# ============================================================================
# CONFIGURATION
# ============================================================================

# ============================================================================
# PROJECT ROOT
# ============================================================================

APP_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = (
    APP_DIR.parent
    if APP_DIR.name.casefold() == "backend"
    else APP_DIR
)

BASE_DIR = PROJECT_ROOT

WEB_MODE = os.getenv("WEB_MODE", "false").strip().lower() == "true"

DEFAULT_LOCAL_USER_ID = os.getenv("SPECTLINE_LOCAL_USER_ID", "LOCAL")
DEFAULT_LOCAL_STRATEGY_ID = os.getenv(
    "SPECTLINE_LOCAL_STRATEGY_ID",
    "DEFAULT_STRATEGY",
)
DEFAULT_LOCAL_TRADINGBOT_ID = os.getenv(
    "SPECTLINE_LOCAL_TRADINGBOT_ID",
    "DEFAULT_TRADINGBOT",
)

DEFAULT_WEB_STRATEGY_ID = "DEFAULT_STRATEGY"
DEFAULT_WEB_TRADINGBOT_ID = "DEFAULT_TRADINGBOT"

DEFAULT_MODEL_FILENAME = "model.pth"
DEFAULT_SETUP_FILENAME = "setups.json"
DEFAULT_AI_SETUP_EXTENSION = ".json"
DEFAULT_CANDLE_FILENAME = "candles.csv"

MANUAL_SETUP_DIRECTORY_NAME = "MANUAL SETUP"
AI_SETUP_DIRECTORY_NAME = "AI SETUP"
MODELS_DIRECTORY_NAME = "MODELS"
LEGACY_MANUAL_SETUP_DIRECTORY_NAME = "TRADING SET UP"

SUPPORTED_TIMEFRAMES = frozenset({
    "M1",
    "M5",
    "M15",
    "M30",
    "H1",
    "H4",
    "D1",
    "W1",
})


# ============================================================================
# CUSTOMER DATA ROOTS
# ============================================================================

DATA_ROOT = Path(
    os.getenv(
        "SPECTLINE_DATA_ROOT",
        "/data/CUSTOMERS" if WEB_MODE else str(BASE_DIR / "CUSTOMERS"),
    )
).expanduser().resolve()

# These are the local PC roots. WEB paths are resolved per customer below.
MANUAL_SETUP_ROOT = (BASE_DIR / MANUAL_SETUP_DIRECTORY_NAME).resolve()
AI_SETUP_ROOT = (BASE_DIR / AI_SETUP_DIRECTORY_NAME).resolve()
MODELS_ROOT = (BASE_DIR / MODELS_DIRECTORY_NAME).resolve()

# MODELS_ROOT is the shared base directory. Identity-aware model artifacts live
# one level below it, inside MODELS/<MARKET>/.
MODELS_BASE_ROOT = MODELS_ROOT

# Backward-compatible name used by the existing AI engine settings module.
TRADING_SETUP_ROOT = MANUAL_SETUP_ROOT

CHARTS_ROOT = Path(
    os.getenv(
        "SPECTLINE_CHARTS_ROOT",
        str(BASE_DIR / "CHARTS"),
    )
).expanduser().resolve()


# ============================================================================
# VALIDATION AND NORMALIZATION
# ============================================================================

_SAFE_COMPONENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_path_component(value: Any, field_name: str) -> str:
    """Validate one identifier before it is used as a file or directory name."""
    if value is None:
        raise ValueError(f"{field_name} is required.")

    component = str(value).strip()

    if (
        not component
        or component in {".", ".."}
        or not _SAFE_COMPONENT_PATTERN.fullmatch(component)
    ):
        raise ValueError(f"Invalid {field_name}.")

    return component


def normalize_market(market: Any) -> str:
    """Normalize a market symbol into a safe, consistent folder name."""
    if market is None:
        raise ValueError("market is required.")

    normalized = (
        str(market)
        .strip()
        .upper()
        .replace("/", "_")
        .replace("\\", "_")
    )

    return _validate_path_component(normalized, "market")


def normalize_timeframe(timeframe: Any) -> str:
    """Validate and normalize a supported chart timeframe."""
    if timeframe is None:
        raise ValueError("timeframe is required.")

    normalized = str(timeframe).strip().upper()

    if normalized not in SUPPORTED_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: {normalized}")

    return normalized


# ============================================================================
# IDENTITY
# ============================================================================

@dataclass(frozen=True)
class ClientIdentity:
    """Trusted identity of one customer, market, strategy and TradingBot."""

    user_id: str
    market: str
    strategy_id: str
    tradingbot_id: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "user_id",
            _validate_path_component(self.user_id, "user_id"),
        )
        object.__setattr__(
            self,
            "market",
            normalize_market(self.market),
        )
        object.__setattr__(
            self,
            "strategy_id",
            _validate_path_component(self.strategy_id, "strategy_id"),
        )
        object.__setattr__(
            self,
            "tradingbot_id",
            _validate_path_component(self.tradingbot_id, "tradingbot_id"),
        )

    @property
    def key(self) -> Tuple[str, str, str, str]:
        """Return a stable, hashable key for runtime/session dictionaries."""
        return (
            self.user_id,
            self.market,
            self.strategy_id,
            self.tradingbot_id,
        )

    def as_dict(self) -> Dict[str, str]:
        """Return the identity fields for logs and model metadata."""
        return {
            "user_id": self.user_id,
            "market": self.market,
            "strategy_id": self.strategy_id,
            "tradingbot_id": self.tradingbot_id,
        }


def resolve_identity(
    market: str,
    user_id: Optional[str] = None,
    strategy_id: Optional[str] = None,
    tradingbot_id: Optional[str] = None,
) -> ClientIdentity:
    """Build an identity from trusted backend/authentication values.

    In WEB_MODE, user_id must be supplied by the authenticated context.
    Missing strategy_id and tradingbot_id use stable web defaults.
    In local mode, stable local defaults are used when optional identity
    fields are not supplied.
    """
    if WEB_MODE:
        resolved_user_id = _validate_path_component(
            user_id,
            "user_id",
        )

        resolved_strategy_id = _validate_path_component(
            strategy_id if strategy_id is not None else DEFAULT_WEB_STRATEGY_ID,
            "strategy_id",
        )

        resolved_tradingbot_id = _validate_path_component(
            tradingbot_id if tradingbot_id is not None else DEFAULT_WEB_TRADINGBOT_ID,
            "tradingbot_id",
        )
    else:
        resolved_user_id = _validate_path_component(
            user_id or DEFAULT_LOCAL_USER_ID,
            "user_id",
        )
        resolved_strategy_id = _validate_path_component(
            strategy_id or DEFAULT_LOCAL_STRATEGY_ID,
            "strategy_id",
        )
        resolved_tradingbot_id = _validate_path_component(
            tradingbot_id or DEFAULT_LOCAL_TRADINGBOT_ID,
            "tradingbot_id",
        )

    return ClientIdentity(
        user_id=resolved_user_id,
        market=market,
        strategy_id=resolved_strategy_id,
        tradingbot_id=resolved_tradingbot_id,
    )


def identity_from_verified_claims(
    claims: Dict[str, Any],
    market: str,
) -> ClientIdentity:
    """Build an identity from claims already verified by the auth layer.

    This function does not verify a ticket or token. Its caller must pass only
    claims returned by the trusted authentication layer.
    """
    if not isinstance(claims, dict):
        raise TypeError("Verified authentication claims must be a dictionary.")

    return resolve_identity(
        user_id=claims.get("sub"),
        market=market,
        strategy_id=claims.get("strategy_id"),
        tradingbot_id=claims.get("tradingbot_id"),
    )


# ============================================================================
# CUSTOMER PATHS
# ============================================================================

@dataclass(frozen=True)
class ClientPaths:
    """Resolved storage locations belonging to one TradingBot identity."""

    identity: ClientIdentity
    customer_root: Path
    market_root: Path
    strategy_root: Path
    tradingbot_root: Path
    manual_setup_root: Path
    ai_setup_root: Path
    learning_setups_file: Path
    models_base_root: Path
    models_root: Path
    results_root: Path
    runtime_root: Path

    def model_dir(self, version: Optional[str] = None) -> Path:
        """Return the MODELS/<MARKET> directory containing this market's models."""
        if version is not None:
            version_number = _validate_path_component(
                version,
                "model version",
            )

            if not version_number.isdigit() or int(version_number) < 1:
                raise ValueError("model version must be a positive integer.")

        return self.models_root

    def model_path(
        self,
        version: Optional[str] = None,
        filename: str = DEFAULT_MODEL_FILENAME,
    ) -> Path:
        """Return a final .pth model file directly inside MODELS/<MARKET>."""
        if filename == DEFAULT_MODEL_FILENAME:
            model_stem = self.identity.market.lower()

            if version is not None:
                version_number = _validate_path_component(
                    version,
                    "model version",
                )

                if not version_number.isdigit() or int(version_number) < 1:
                    raise ValueError("model version must be a positive integer.")

                model_stem = f"{model_stem}_{version_number}"

            safe_filename = f"{model_stem}.pth"
        else:
            if version is not None:
                raise ValueError(
                    "Do not combine a custom model filename with a model version."
                )

            safe_filename = _validate_path_component(
                filename,
                "model filename",
            )

            if Path(safe_filename).suffix.lower() != ".pth":
                raise ValueError("model filename must have a .pth extension.")

        return self.model_dir(version) / safe_filename

    def ai_setup_path(self, model_filename: str) -> Path:
        """Return the JSON trade-history file paired with one .pth model."""
        safe_model_filename = _validate_path_component(
            model_filename,
            "model filename",
        )

        model_name = Path(safe_model_filename)
        if model_name.suffix.lower() != ".pth":
            raise ValueError("AI setup references must use a .pth model filename.")

        return self.ai_setup_root / f"{model_name.stem}{DEFAULT_AI_SETUP_EXTENSION}"


def get_client_paths(identity: ClientIdentity) -> ClientPaths:
    """Resolve storage locations for one customer's market."""
    if not isinstance(identity, ClientIdentity):
        raise TypeError("identity must be a ClientIdentity instance.")

    if WEB_MODE:
        customer_root = DATA_ROOT / identity.user_id
    else:
        customer_root = BASE_DIR

    market_root = customer_root / identity.market
    strategy_root = market_root / identity.strategy_id
    tradingbot_root = strategy_root / identity.tradingbot_id

    manual_setup_root = customer_root / MANUAL_SETUP_DIRECTORY_NAME
    ai_setup_root = customer_root / AI_SETUP_DIRECTORY_NAME
    models_base_root = customer_root / MODELS_DIRECTORY_NAME
    models_root = models_base_root / identity.market

    # Manual setup files remain separated by market inside the manual folder.
    learning_setups_file = (
        manual_setup_root / identity.market / DEFAULT_SETUP_FILENAME
    )

    # Models and temporary runtime data share the market-specific directory.
    runtime_root = models_root / "RUNTIME"

    return ClientPaths(
        identity=identity,
        customer_root=customer_root,
        market_root=market_root,
        strategy_root=strategy_root,
        tradingbot_root=tradingbot_root,
        manual_setup_root=manual_setup_root,
        ai_setup_root=ai_setup_root,
        learning_setups_file=learning_setups_file,
        models_base_root=models_base_root,
        models_root=models_root,
        results_root=runtime_root,
        runtime_root=runtime_root,
    )


def _migrate_legacy_local_manual_setup_root() -> None:
    """Rename the old PC manual setup folder when the new folder is absent."""
    if WEB_MODE:
        return

    legacy_root = (BASE_DIR / LEGACY_MANUAL_SETUP_DIRECTORY_NAME).resolve()

    if not legacy_root.exists():
        return

    if MANUAL_SETUP_ROOT.exists():
        raise RuntimeError(
            "Both 'TRADING SET UP' and 'MANUAL SETUP' exist. "
            "Move or merge the old manual setup data manually before starting."
        )

    legacy_root.rename(MANUAL_SETUP_ROOT)


def _migrate_legacy_web_manual_setup(paths: ClientPaths) -> None:
    """Move one customer's legacy market setup file into MANUAL SETUP."""
    if not WEB_MODE:
        return

    legacy_file = paths.market_root / DEFAULT_SETUP_FILENAME
    new_file = paths.learning_setups_file

    if legacy_file.is_file() and not new_file.exists():
        new_file.parent.mkdir(parents=True, exist_ok=True)
        legacy_file.replace(new_file)


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_legacy_model_without_overwrite(source: Path, destination: Path) -> bool:
    """Copy one legacy model while preserving the original file and any target."""
    if source.is_symlink() or not source.is_file():
        return False

    source_hash = _sha256_file(source)

    if destination.exists():
        if destination.is_symlink() or not destination.is_file():
            raise RuntimeError(
                f"Cannot migrate model because the destination is not a regular file: {destination}"
            )
        if _sha256_file(destination) != source_hash:
            raise RuntimeError(
                "A legacy model conflicts with a different file already present in "
                f"the market directory: {destination}. Both files were preserved."
            )
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None

    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.migration-",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        temporary_path = Path(temporary_name)

        with source.open("rb") as source_handle, os.fdopen(
            file_descriptor,
            "wb",
        ) as target_handle:
            shutil.copyfileobj(source_handle, target_handle, length=1024 * 1024)
            target_handle.flush()
            os.fsync(target_handle.fileno())

        try:
            shutil.copystat(source, temporary_path, follow_symlinks=False)
        except OSError:
            pass

        if _sha256_file(temporary_path) != source_hash:
            raise RuntimeError(
                f"The copied model failed SHA-256 verification: {source.name}"
            )

        try:
            # Linking a same-directory temporary file creates the destination
            # atomically and never overwrites a model created by another process.
            os.link(temporary_path, destination)
        except FileExistsError:
            if destination.is_symlink() or not destination.is_file():
                raise RuntimeError(
                    f"A conflicting destination appeared during model migration: {destination}"
                )
            if _sha256_file(destination) != source_hash:
                raise RuntimeError(
                    "A different model appeared during migration. The legacy file "
                    f"was preserved: {source}"
                )
            return False
        except OSError:
            # Some filesystems do not support hard links. Use exclusive creation
            # as a safe fallback, then verify the completed destination.
            try:
                with destination.open("xb") as target_handle, temporary_path.open(
                    "rb"
                ) as source_handle:
                    shutil.copyfileobj(source_handle, target_handle, length=1024 * 1024)
                    target_handle.flush()
                    os.fsync(target_handle.fileno())
            except FileExistsError:
                if (
                    destination.is_symlink()
                    or not destination.is_file()
                    or _sha256_file(destination) != source_hash
                ):
                    raise RuntimeError(
                        f"A conflicting destination appeared during model migration: {destination}"
                    )
                return False
            except Exception:
                destination.unlink(missing_ok=True)
                raise

        if _sha256_file(destination) != source_hash:
            destination.unlink(missing_ok=True)
            raise RuntimeError(
                f"The migrated model failed SHA-256 verification: {destination}"
            )

        return True
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _migrate_legacy_model_files(paths: ClientPaths) -> int:
    """Copy legacy flat model files into MODELS/<MARKET> without deleting originals.

    Only names that explicitly identify this market are migrated. Ambiguous files
    such as model.pth are left untouched because their market cannot be inferred
    safely from the filename alone.
    """
    legacy_root = paths.models_base_root
    market_root = paths.models_root

    if not legacy_root.is_dir() or legacy_root.resolve() == market_root.resolve():
        return 0

    market_stem = paths.identity.market.lower()
    filename_pattern = re.compile(
        rf"^{re.escape(market_stem)}(?:_(?P<version>[0-9]+))?\.pth$",
        re.IGNORECASE,
    )

    migrated = 0
    for source in sorted(legacy_root.iterdir(), key=lambda item: item.name.casefold()):
        if source.is_symlink() or not source.is_file():
            continue

        match = filename_pattern.fullmatch(source.name)
        if match is None:
            continue

        version = match.group("version")
        destination_name = (
            f"{market_stem}.pth"
            if version is None
            else f"{market_stem}_{int(version)}.pth"
        )
        destination = market_root / destination_name

        if _copy_legacy_model_without_overwrite(source, destination):
            migrated += 1

    return migrated


def _natural_model_sort_key(path: Path) -> Tuple[Any, ...]:
    """Sort model filenames naturally so version 10 follows version 9."""
    parts = re.split(r"([0-9]+)", path.name.casefold())
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part)
        for part in parts
    )


def ensure_client_directories(identity: ClientIdentity) -> ClientPaths:
    """Create customer setup/model/runtime folders and perform safe migration."""
    _migrate_legacy_local_manual_setup_root()

    paths = get_client_paths(identity)
    _migrate_legacy_web_manual_setup(paths)

    for directory in (
        paths.learning_setups_file.parent,
        paths.ai_setup_root,
        paths.models_base_root,
        paths.models_root,
        paths.runtime_root,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    # Copy matching flat legacy checkpoints into MODELS/<MARKET>. Originals are
    # intentionally retained so existing version manifests and recovery paths
    # continue to reference valid files during the staged migration.
    _migrate_legacy_model_files(paths)

    return paths


# ============================================================================
# SHARED MARKET DATA PATHS
# ============================================================================

def get_chart_history_path(
    market: str,
    timeframe: str,
    filename: str = DEFAULT_CANDLE_FILENAME,
) -> Path:
    """Return the shared, read-only historical chart archive path."""
    market_folder = normalize_market(market)
    timeframe_folder = normalize_timeframe(timeframe)
    safe_filename = _validate_path_component(filename, "chart filename")

    return CHARTS_ROOT / market_folder / timeframe_folder / safe_filename


# ============================================================================
# PUBLIC PATH HELPERS
# ============================================================================

def get_manual_setups_path(identity: ClientIdentity) -> Path:
    """Return the MANUAL SETUP file for one customer and market."""
    return get_client_paths(identity).learning_setups_file


def get_learning_setups_path(identity: ClientIdentity) -> Path:
    """Backward-compatible alias for the manual setup file."""
    return get_manual_setups_path(identity)


def get_ai_setup_path(
    identity: ClientIdentity,
    model_filename: str,
) -> Path:
    """Return the AI SETUP JSON file paired with a specific .pth model."""
    return get_client_paths(identity).ai_setup_path(model_filename)


def get_model_dir(
    identity: ClientIdentity,
    version: Optional[str] = None,
) -> Path:
    """Return MODELS/<MARKET> for one customer and market."""
    return get_client_paths(identity).model_dir(version)


def list_model_files(identity: ClientIdentity) -> Tuple[Path, ...]:
    """Return direct .pth files for one market, sorted by natural filename order."""
    paths = ensure_client_directories(identity)
    model_directory = paths.model_dir()

    if model_directory.is_symlink():
        raise RuntimeError(
            f"The market model directory must not be a symbolic link: {model_directory}"
        )

    model_files = [
        item
        for item in model_directory.iterdir()
        if item.is_file()
        and not item.is_symlink()
        and item.suffix.lower() == ".pth"
    ]
    return tuple(sorted(model_files, key=_natural_model_sort_key))


def get_model_path(
    identity: ClientIdentity,
    version: Optional[str] = None,
    filename: str = DEFAULT_MODEL_FILENAME,
) -> Path:
    """Return a model checkpoint path inside MODELS/<MARKET>."""
    return get_client_paths(identity).model_path(
        version=version,
        filename=filename,
    )


def get_results_dir(identity: ClientIdentity) -> Path:
    """Return the market-specific runtime results directory."""
    return get_client_paths(identity).results_root


def get_runtime_dir(identity: ClientIdentity) -> Path:
    """Return the market-specific temporary runtime directory."""
    return get_client_paths(identity).runtime_root


# ============================================================================
# EXPORTS
# ============================================================================

__all__ = [
    "BASE_DIR",
    "WEB_MODE",
    "DATA_ROOT",
    "MANUAL_SETUP_ROOT",
    "AI_SETUP_ROOT",
    "MODELS_ROOT",
    "MODELS_BASE_ROOT",
    "TRADING_SETUP_ROOT",
    "CHARTS_ROOT",
    "SUPPORTED_TIMEFRAMES",
    "ClientIdentity",
    "ClientPaths",
    "resolve_identity",
    "identity_from_verified_claims",
    "get_client_paths",
    "ensure_client_directories",
    "get_chart_history_path",
    "get_manual_setups_path",
    "get_learning_setups_path",
    "get_ai_setup_path",
    "get_model_dir",
    "list_model_files",
    "get_model_path",
    "get_results_dir",
    "get_runtime_dir",
    "normalize_market",
    "normalize_timeframe",
]
