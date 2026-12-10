"""Model downloader for HuggingFace models with progress tracking and local caching."""

import logging
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
)

from .config import config


@dataclass
class DownloadResult:
    """Model download operation result with path and error information."""

    success: bool
    model_path: Path | None = None
    error: str | None = None


class ModelDownloader:
    """HuggingFace model downloader with progress tracking and verification."""

    def __init__(self) -> None:
        """Initialize downloader with model cache directory and HF API client."""
        self.logger = logging.getLogger(__name__)
        self.config = config
        self.console = Console()

        self.models_dir = Path(self.config.docling.artifacts_path).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info(f"Models directory: {self.models_dir}")

        self.downloaded_count = 0
        self.total_models = 2
        self.hf_api = HfApi()

    def _verify_model_exists(self, repo_id: str) -> bool:
        """Check if model repository exists on HuggingFace Hub."""
        try:
            self.hf_api.repo_info(repo_id=repo_id)
            return True
        except Exception as e:
            self.logger.warning(f"Could not verify model {repo_id}: {e}")
            return False

    def _download_model(
        self,
        repo_id: str,
        model_type: str,
        cache_subdir: str,
        emoji: str,
        progress: Progress,
        task_id: TaskID,
        local_dir: Path | None = None,
    ) -> DownloadResult:
        """Download model from HuggingFace Hub with verification and progress updates."""
        progress.update(
            task_id, description=f"{emoji} Verifying {model_type}: {repo_id}"
        )

        if not self._verify_model_exists(repo_id):
            error_msg = f"Model {repo_id} not found on HuggingFace Hub"
            progress.update(task_id, description=f"❌ {model_type.title()} not found")
            return DownloadResult(success=False, error=error_msg)

        progress.update(
            task_id, description=f"{emoji} Downloading {model_type}: {repo_id}"
        )
        try:
            if local_dir:
                model_path = snapshot_download(
                    repo_id=repo_id,
                    local_dir=local_dir,
                    local_files_only=False,
                )
            else:
                model_path = snapshot_download(
                    repo_id=repo_id,
                    cache_dir=self.models_dir / cache_subdir,
                    local_files_only=False,
                )

            self.downloaded_count += 1
            progress.update(
                task_id,
                description=f"✅ {model_type.title()} downloaded ({self.downloaded_count}/{self.total_models})",
            )
            self.logger.info(
                f"✅ {model_type.title()} downloaded successfully to {model_path}"
            )
            return DownloadResult(success=True, model_path=Path(model_path))

        except Exception as e:
            error_msg = f"Failed to download {model_type} {repo_id}: {e}"
            progress.update(task_id, description=f"❌ {model_type.title()} failed")
            self.logger.error(error_msg)
            return DownloadResult(success=False, error=error_msg)

    def download_conversion_model(
        self, progress: Progress, task_id: TaskID
    ) -> DownloadResult:
        """Download the Granite Docling v2 conversion model."""
        return self._download_model(
            repo_id=self.config.docling.vlm_model,
            model_type="conversion",
            cache_subdir="conversion-cache",
            emoji="📝",
            progress=progress,
            task_id=task_id,
            local_dir=self._model_directory(self.config.docling.vlm_model),
        )

    def download_embedding_model(
        self, progress: Progress, task_id: TaskID
    ) -> DownloadResult:
        """Download BGE-M3 multilingual embedding model."""
        return self._download_model(
            repo_id=self.config.chunking.embedding_model,
            model_type="embedding",
            cache_subdir="embeddings",
            emoji="🧮",
            progress=progress,
            task_id=task_id,
        )

    def download_all_models(self) -> dict[str, DownloadResult]:
        """Download all configured models with progress display and error handling."""
        self.logger.info("🚀 Starting model downloads...")

        results = {}
        self.downloaded_count = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=self.console,
        ) as progress:
            task_id = progress.add_task(
                "📦 Preparing downloads...", total=self.total_models
            )
            progress.update(task_id, advance=0)
            results["conversion"] = self.download_conversion_model(progress, task_id)
            if results["conversion"].success:
                progress.update(task_id, advance=1)

            results["embedding"] = self.download_embedding_model(progress, task_id)
            if results["embedding"].success:
                progress.update(task_id, advance=1)

            progress.update(
                task_id,
                description=f"🎯 Downloads completed ({self.downloaded_count}/{self.total_models})",
            )

        successful = [name for name, result in results.items() if result.success]
        failed = [name for name, result in results.items() if not result.success]

        self.logger.info(f"✅ Successfully downloaded: {', '.join(successful)}")
        if failed:
            self.logger.error(f"❌ Failed to download: {', '.join(failed)}")
        else:
            self.logger.info("🎉 All models downloaded successfully!")

        return results

    def check_models_exist(self) -> dict[str, bool]:
        """Verify which models exist in local cache."""
        conversion_path = self._model_directory(self.config.docling.vlm_model)
        embedding_path = self.models_dir / "embeddings"
        return {
            "conversion": self._conversion_model_complete(conversion_path),
            "embedding": embedding_path.exists() and any(embedding_path.iterdir()),
        }

    def _model_directory(self, repo_id: str) -> Path:
        """Return the flattened model directory used by Docling artifacts."""
        return self.models_dir / repo_id.replace("/", "--")

    @staticmethod
    def _conversion_model_complete(model_path: Path) -> bool:
        """Require completed weights as well as model metadata."""
        if not (model_path / "config.json").is_file():
            return False
        return any(model_path.glob("*.safetensors")) or any(
            model_path.glob("pytorch_model*.bin")
        )

    def get_model_info(self) -> dict[str, str]:
        """Return configured model repository IDs."""
        return {
            "conversion": self.config.docling.vlm_model,
            "embedding": self.config.chunking.embedding_model,
        }
