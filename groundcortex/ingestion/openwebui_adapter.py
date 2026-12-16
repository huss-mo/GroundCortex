from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from groundcortex.buffer.db import Database
from groundcortex.config import GroundCortexConfig
from groundcortex.ingestion.base import IngestionAdapter
from groundcortex.ingestion.file_adapter import parse_content
from groundcortex.pipeline.models import Experience

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpenWebUIFile:
    source_id: str   # owui:<knowledge_id>:<file_id>
    filename: str
    content: str     # text Open WebUI extracted from the upload


class OpenWebUIAdapter(IngestionAdapter):
    """Pulls the extracted text of every file in the configured Open WebUI
    knowledge bases and runs it through the shared parsing pipeline.

    Open WebUI has already turned PDFs, DOCX files and so on into plain text, so
    this adapter only reads that text. Two calls per knowledge base:

        GET /api/v1/knowledge/{id}/files         -> {"items": [...], "total": n}
        GET /api/v1/files/{file_id}/data/content -> {"content": "..."}

    Each file is stored under the source ID ``owui:<knowledge_id>:<file_id>``, so
    the usual hash check skips files whose text has not changed.

    Limits, on purpose for now:
    - Only the first page of a knowledge base's file list is read (Open WebUI
      returns 30 files per page). A warning is logged when files are left out.
    - A file removed from the knowledge base keeps its trained experiences.
    """

    def __init__(
        self,
        config: GroundCortexConfig,
        db: Database | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._config = config
        self._db = db
        self._base = config.openwebui_url.rstrip("/") + "/api/v1"
        self._knowledge_ids = config.openwebui_knowledge_ids
        self._api_key = config.openwebui_api_key
        self._transport = transport  # tests inject httpx.MockTransport here

    # ------------------------------------------------------------------
    # Fetch (no DB access; also used by --dry-run)
    # ------------------------------------------------------------------

    def fetch(self) -> list[OpenWebUIFile]:
        """Return every readable file with non-empty extracted text.

        A knowledge base or file that cannot be read is logged and skipped; it
        never raises, so one broken source does not stop the others.
        """
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        files: list[OpenWebUIFile] = []
        with httpx.Client(timeout=30.0, headers=headers, transport=self._transport) as client:
            for knowledge_id in self._knowledge_ids:
                for item in self._list_files(client, knowledge_id):
                    file = self._fetch_file(client, knowledge_id, item)
                    if file is not None:
                        files.append(file)
        return files

    def _list_files(self, client: httpx.Client, knowledge_id: str) -> list[dict]:
        try:
            resp = client.get(f"{self._base}/knowledge/{knowledge_id}/files")
            resp.raise_for_status()
            listing = resp.json()
            items = listing["items"]
            if not isinstance(items, list):
                raise TypeError("'items' is not a list")
        # ValueError: the body was not JSON. A wrong OPENWEBUI_URL path gets
        # Open WebUI's HTML page with a 200, so this is the usual symptom.
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.warning(
                "Open WebUI: could not list knowledge base %s: %r", knowledge_id, exc
            )
            return []

        total = listing.get("total")
        if isinstance(total, int) and total > len(items):
            logger.warning(
                "Open WebUI: knowledge base %s has %d files but only the first %d were "
                "read (pagination is not implemented). The rest are NOT ingested.",
                knowledge_id, total, len(items),
            )
        if listing.get("directories"):
            logger.warning(
                "Open WebUI: knowledge base %s contains folders. Files inside folders "
                "may not be read; keep files at the top level.",
                knowledge_id,
            )
        return [item for item in items if isinstance(item, dict) and item.get("id")]

    def _fetch_file(
        self, client: httpx.Client, knowledge_id: str, item: dict
    ) -> OpenWebUIFile | None:
        file_id = item["id"]
        filename = item.get("filename") or (item.get("meta") or {}).get("name") or file_id
        try:
            resp = client.get(f"{self._base}/files/{file_id}/data/content")
            resp.raise_for_status()
            content = resp.json().get("content") or ""
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            logger.warning(
                "Open WebUI: could not read file %s (%s): %r", filename, file_id, exc
            )
            return None

        # Open WebUI answers 200 with empty content while it is still extracting
        # the text, and when extraction failed. Ingesting "" would supersede what
        # was already learned from this file and put nothing in its place.
        if not isinstance(content, str) or not content.strip():
            logger.info(
                "Open WebUI: file %s (%s) has no extracted text yet "
                "(still processing, or extraction failed) - skipped.",
                filename, file_id,
            )
            return None

        return OpenWebUIFile(
            source_id=f"owui:{knowledge_id}:{file_id}", filename=filename, content=content
        )

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    def ingest(self) -> list[Experience]:
        if self._db is None:
            raise RuntimeError("OpenWebUIAdapter.ingest() needs a Database.")
        results: list[Experience] = []
        for file in self.fetch():
            new = parse_content(
                file.content, file.source_id, "openwebui", self._db, self._config
            )
            results.extend(new)
            if new:
                logger.info(
                    "Open WebUI ingestion: %s (%s) → %d new experiences",
                    file.filename, file.source_id, len(new),
                )
        return results
