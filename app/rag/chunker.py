from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from loguru import logger


MAX_CHUNK_CHARS = 1800


class KnowledgeBaseChunker:
    """
    Structure-aware Markdown chunker for the knowledge base.

    Chunking priorities:
        1. Horizontal rules (---) are hard boundaries.
        2. Heading hierarchy defines semantic sections.
        3. Tables are kept intact whenever possible.
        4. Lists and Q&A blocks stay together.
        5. Oversized semantic sections are split safely.

    Every generated chunk receives a deterministic UUID5.
    """

    def __init__(
        self,
        tracking_dir: str | Path = "tracking",
        max_chunk_chars: int = MAX_CHUNK_CHARS,
    ) -> None:
        self.tracking_dir = Path(tracking_dir)
        self.chunks_dir = self.tracking_dir / "chunks"
        self.max_chunk_chars = max_chunk_chars

        self.chunks_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ================================================================
    # Markdown detection helpers
    # ================================================================

    @staticmethod
    def _is_horizontal_rule(line: str) -> bool:
        stripped = line.strip()

        return bool(
            re.fullmatch(
                r"(?:-{3,}|\*{3,}|_{3,})",
                stripped,
            )
        )

    @staticmethod
    def _heading_level(line: str) -> int | None:
        match = re.match(
            r"^(#{1,6})\s+(.+?)\s*$",
            line.strip(),
        )

        if not match:
            return None

        return len(match.group(1))

    @staticmethod
    def _heading_text(line: str) -> str | None:
        match = re.match(
            r"^(#{1,6})\s+(.+?)\s*$",
            line.strip(),
        )

        if not match:
            return None

        return match.group(2).strip()

    @staticmethod
    def _is_table_row(line: str) -> bool:
        stripped = line.strip()

        return (
            stripped.startswith("|")
            and stripped.endswith("|")
            and stripped.count("|") >= 2
        )

    @staticmethod
    def _is_table_separator(line: str) -> bool:
        if not KnowledgeBaseChunker._is_table_row(line):
            return False

        cells = [
            cell.strip()
            for cell in line.strip().strip("|").split("|")
        ]

        return bool(cells) and all(
            bool(re.fullmatch(r":?-{3,}:?", cell))
            for cell in cells
        )

    @staticmethod
    def _is_list_item(line: str) -> bool:
        return bool(
            re.match(
                r"^\s*(?:[-*+]|\d+\.)\s+",
                line,
            )
        )

    @staticmethod
    def _is_qa_start(line: str) -> bool:
        return bool(
            re.match(
                r"^\s*(?:\*\*)?Q(?:uestion)?\s*:",
                line,
                re.IGNORECASE,
            )
        )

    # ================================================================
    # Heading hierarchy
    # ================================================================

    @staticmethod
    def _update_heading_path(
        heading_path: list[str],
        level: int,
        heading: str,
    ) -> list[str]:
        updated = heading_path[: level - 1]
        updated.append(heading)

        return updated

    # ================================================================
    # Table handling
    # ================================================================

    def _split_large_table(
        self,
        table_lines: list[str],
    ) -> list[str]:
        """
        Split an oversized table while repeating the table header
        and separator in every resulting chunk.
        """

        if len(table_lines) <= 2:
            return ["\n".join(table_lines)]

        header = table_lines[:2]
        rows = table_lines[2:]

        chunks: list[str] = []
        current_rows: list[str] = []

        for row in rows:
            candidate = "\n".join(
                header + current_rows + [row]
            )

            if (
                current_rows
                and len(candidate) > self.max_chunk_chars
            ):
                chunks.append(
                    "\n".join(header + current_rows)
                )

                current_rows = [row]

            else:
                current_rows.append(row)

        if current_rows:
            chunks.append(
                "\n".join(header + current_rows)
            )

        return chunks

    # ================================================================
    # Logical block parser
    # ================================================================

    def _parse_blocks(
        self,
        text: str,
    ) -> list[dict[str, Any]]:
        """
        Convert Markdown into logical blocks.

        Supported block types:
            heading
            text
            list
            table
            qa
            section_break
        """

        lines = text.splitlines()

        blocks: list[dict[str, Any]] = []

        i = 0

        while i < len(lines):
            line = lines[i]

            # --------------------------------------------------------
            # Blank lines
            # --------------------------------------------------------

            if not line.strip():
                i += 1
                continue

            # --------------------------------------------------------
            # Horizontal rule
            # --------------------------------------------------------

            if self._is_horizontal_rule(line):
                blocks.append(
                    {
                        "type": "section_break",
                        "text": "---",
                    }
                )

                i += 1
                continue

            # --------------------------------------------------------
            # Heading
            # --------------------------------------------------------

            heading_level = self._heading_level(line)

            if heading_level is not None:
                blocks.append(
                    {
                        "type": "heading",
                        "level": heading_level,
                        "text": line.strip(),
                    }
                )

                i += 1
                continue

            # --------------------------------------------------------
            # Markdown table
            # --------------------------------------------------------

            if (
                i + 1 < len(lines)
                and self._is_table_row(line)
                and self._is_table_separator(lines[i + 1])
            ):
                table_lines = [
                    line,
                    lines[i + 1],
                ]

                i += 2

                while (
                    i < len(lines)
                    and self._is_table_row(lines[i])
                ):
                    table_lines.append(lines[i])
                    i += 1

                blocks.append(
                    {
                        "type": "table",
                        "text": "\n".join(table_lines),
                    }
                )

                continue

            # --------------------------------------------------------
            # Q&A block
            # --------------------------------------------------------

            if self._is_qa_start(line):
                qa_lines = [line]
                i += 1

                while i < len(lines):
                    next_line = lines[i]

                    if (
                        self._is_horizontal_rule(next_line)
                        or self._heading_level(next_line)
                    ):
                        break

                    qa_lines.append(next_line)
                    i += 1

                blocks.append(
                    {
                        "type": "qa",
                        "text": "\n".join(
                            qa_lines
                        ).strip(),
                    }
                )

                continue

            # --------------------------------------------------------
            # List block
            # --------------------------------------------------------

            if self._is_list_item(line):
                list_lines = [line]
                i += 1

                while i < len(lines):
                    next_line = lines[i]

                    if not next_line.strip():
                        i += 1

                        if (
                            i < len(lines)
                            and self._is_list_item(lines[i])
                        ):
                            continue

                        break

                    if (
                        self._is_horizontal_rule(next_line)
                        or self._heading_level(next_line)
                        or (
                            not self._is_list_item(next_line)
                            and not next_line.startswith(" ")
                        )
                    ):
                        break

                    list_lines.append(next_line)
                    i += 1

                blocks.append(
                    {
                        "type": "list",
                        "text": "\n".join(
                            list_lines
                        ).strip(),
                    }
                )

                continue

            # --------------------------------------------------------
            # Normal paragraph
            # --------------------------------------------------------

            paragraph_lines = [line]
            i += 1

            while i < len(lines):
                next_line = lines[i]

                if not next_line.strip():
                    i += 1
                    break

                if (
                    self._is_horizontal_rule(next_line)
                    or self._heading_level(next_line)
                    or (
                        i + 1 < len(lines)
                        and self._is_table_row(next_line)
                        and self._is_table_separator(
                            lines[i + 1]
                        )
                    )
                    or self._is_qa_start(next_line)
                    or self._is_list_item(next_line)
                ):
                    break

                paragraph_lines.append(next_line)
                i += 1

            blocks.append(
                {
                    "type": "text",
                    "text": "\n".join(
                        paragraph_lines
                    ).strip(),
                }
            )

        return blocks

    # ================================================================
    # Semantic section construction
    # ================================================================

    def _build_sections(
        self,
        document: Document,
    ) -> list[dict[str, Any]]:
        """
        Build semantic retrieval sections.

        Parent headings are used as context and are attached to
        their first meaningful content block.

        Example:

            ## Core Modules

            ### Dashboard
            content...

            ### Reports
            content...

        becomes:

            ## Core Modules

            ### Dashboard
            content...

        and:

            ## Core Modules

            ### Reports
            content...

        rather than producing standalone heading chunks.
        """

        blocks = self._parse_blocks(
            document.page_content
        )

        sections: list[dict[str, Any]] = []

        heading_path: list[str] = []

        pending_headings: list[str] = []
        current_blocks: list[str] = []
        current_heading_path: list[str] = []

        def flush() -> None:
            nonlocal current_blocks

            if not current_blocks:
                return

            text = "\n\n".join(
                block.strip()
                for block in current_blocks
                if block.strip()
            ).strip()

            if not text:
                current_blocks = []
                return

            sections.append(
                {
                    "text": text,
                    "heading_path": (
                        current_heading_path.copy()
                    ),
                }
            )

            current_blocks = []

        for block in blocks:
            block_type = block["type"]

            # ----------------------------------------------------------
            # Hard boundary
            # ----------------------------------------------------------

            if block_type == "section_break":
                flush()

                pending_headings = []
                current_heading_path = []

                continue

            # ----------------------------------------------------------
            # Heading
            # ----------------------------------------------------------

            if block_type == "heading":
                level = block["level"]

                heading = self._heading_text(
                    block["text"]
                )

                if heading is None:
                    continue

                heading_path = self._update_heading_path(
                    heading_path,
                    level,
                    heading,
                )

                # If we already have content, the new heading starts
                # a new semantic section.
                if current_blocks:
                    flush()

                current_heading_path = (
                    heading_path.copy()
                )

                pending_headings.append(
                    block["text"]
                )

                continue

            # ----------------------------------------------------------
            # First actual content after heading(s)
            # ----------------------------------------------------------

            if pending_headings:
                # Include the relevant heading hierarchy in the text.
                current_blocks.extend(
                    pending_headings
                )

                pending_headings = []

            current_blocks.append(
                block["text"]
            )

        # Flush remaining content.
        flush()

        return sections

    # ================================================================
    # Oversized semantic section handling
    # ================================================================

    def _split_large_text_section(
        self,
        text: str,
        heading_path: list[str],
    ) -> list[dict[str, Any]]:
        """
        Split an oversized semantic section at paragraph/list/QA
        boundaries rather than blindly slicing characters.
        """

        blocks = self._parse_blocks(text)

        result: list[dict[str, Any]] = []

        current: list[str] = []

        def flush() -> None:
            nonlocal current

            if not current:
                return

            content = "\n\n".join(
                current
            ).strip()

            if content:
                result.append(
                    {
                        "text": content,
                        "heading_path": heading_path.copy(),
                    }
                )

            current = []

        for block in blocks:
            if block["type"] in {
                "heading",
                "section_break",
            }:
                continue

            candidate = "\n\n".join(
                current + [block["text"]]
            ).strip()

            if (
                current
                and len(candidate) > self.max_chunk_chars
            ):
                flush()

            current.append(
                block["text"]
            )

        flush()

        # If one indivisible block itself exceeds the limit,
        # retain it rather than destroying its structure.
        if not result:
            return [
                {
                    "text": text.strip(),
                    "heading_path": heading_path.copy(),
                }
            ]

        return result

    # ================================================================
    # Final chunk generation
    # ================================================================

    def _build_chunks_for_document(
        self,
        document: Document,
    ) -> list[dict[str, Any]]:
        source = document.metadata["source"]

        sections = self._build_sections(
            document
        )

        chunks: list[dict[str, Any]] = []

        for section in sections:
            text = section["text"]
            heading_path = section["heading_path"]

            # --------------------------------------------------------
            # Detect Markdown table
            # --------------------------------------------------------

            lines = text.splitlines()

            table_start = next(
                (
                    index
                    for index, line in enumerate(lines)
                    if (
                        self._is_table_row(line)
                        and index + 1 < len(lines)
                        and self._is_table_separator(
                            lines[index + 1]
                        )
                    )
                ),
                None,
            )

            # --------------------------------------------------------
            # Section contains a table
            # --------------------------------------------------------

            if table_start is not None:
                before_table = "\n".join(
                    lines[:table_start]
                ).strip()

                table_lines = lines[table_start:]

                table_chunks = self._split_large_table(
                    table_lines
                )

                # ----------------------------------------------------
                # If heading/text + table fits together,
                # keep them as ONE chunk.
                # ----------------------------------------------------

                if before_table:
                    combined = (
                        f"{before_table}\n\n"
                        f"{table_chunks[0]}"
                    ).strip()

                    if (
                        len(table_chunks) == 1
                        and len(combined)
                        <= self.max_chunk_chars
                    ):
                        chunks.append(
                            {
                                "text": combined,
                                "heading_path": (
                                    heading_path.copy()
                                ),
                            }
                        )

                        continue

                    # ------------------------------------------------
                    # If the table itself is too large, keep the
                    # heading/context with the first table chunk.
                    # ------------------------------------------------

                    first_table_chunk = table_chunks[0]

                    combined = (
                        f"{before_table}\n\n"
                        f"{first_table_chunk}"
                    ).strip()

                    if len(combined) <= self.max_chunk_chars:
                        chunks.append(
                            {
                                "text": combined,
                                "heading_path": (
                                    heading_path.copy()
                                ),
                            }
                        )

                        table_chunks = table_chunks[1:]

                    else:
                        # --------------------------------------------
                        # Heading/context cannot fit with table.
                        # Split the non-table content normally.
                        # --------------------------------------------

                        chunks.extend(
                            self._split_large_text_section(
                                before_table,
                                heading_path,
                            )
                        )

                # ----------------------------------------------------
                # Add remaining table chunks.
                # ----------------------------------------------------

                for table_chunk in table_chunks:
                    chunks.append(
                        {
                            "text": table_chunk,
                            "heading_path": (
                                heading_path.copy()
                            ),
                        }
                    )

                continue

            # --------------------------------------------------------
            # Normal semantic section
            # --------------------------------------------------------

            if len(text) <= self.max_chunk_chars:
                chunks.append(
                    {
                        "text": text,
                        "heading_path": (
                            heading_path.copy()
                        ),
                    }
                )

            else:
                chunks.extend(
                    self._split_large_text_section(
                        text,
                        heading_path,
                    )
                )

        # ------------------------------------------------------------
        # Add deterministic IDs and metadata
        # ------------------------------------------------------------

        final_chunks: list[dict[str, Any]] = []

        for chunk_index, chunk in enumerate(chunks):
            chunk_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{source}:{chunk_index}",
                )
            )

            heading_path = chunk[
                "heading_path"
            ]

            metadata = {
                **document.metadata,
                "heading_path": heading_path,
                "section": (
                    heading_path[-1]
                    if heading_path
                    else None
                ),
                "chunk_index": chunk_index,
                "chunk_id": chunk_id,
            }

            final_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                    "text": chunk["text"],
                    "metadata": metadata,
                }
            )

        return final_chunks

    # ================================================================
    # Tracking
    # ================================================================

    def _write_chunk_tracking(
        self,
        document: Document,
        chunks: list[dict[str, Any]],
    ) -> None:
        source = document.metadata["source"]

        filename = (
            Path(source).stem + ".json"
        )

        output_path = (
            self.chunks_dir / filename
        )

        payload = {
            "source": source,
            "document_type": document.metadata[
                "document_type"
            ],
            "product": document.metadata.get(
                "product"
            ),
            "document_title": document.metadata.get(
                "document_title"
            ),
            "chunk_count": len(chunks),
            "chunks": chunks,
        }

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                payload,
                file,
                indent=2,
                ensure_ascii=False,
            )

        logger.info(
            "Wrote {} chunks to {}",
            len(chunks),
            output_path,
        )

    def _update_ingestion_tracker(
        self,
        document: Document,
        chunks: list[dict[str, Any]],
    ) -> None:
        tracker_path = (
            self.tracking_dir
            / "ingestion_tracker.json"
        )

        if not tracker_path.exists():
            logger.warning(
                "Ingestion tracker not found: {}",
                tracker_path,
            )
            return

        with tracker_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            tracker = json.load(file)

        source = document.metadata["source"]

        if source not in tracker["documents"]:
            logger.warning(
                "Source not found in tracker: {}",
                source,
            )
            return

        tracker["documents"][source][
            "status"
        ] = "chunked"

        tracker["documents"][source][
            "chunk_count"
        ] = len(chunks)

        tracker["documents"][source][
            "chunked_at"
        ] = self._timestamp()

        with tracker_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                tracker,
                file,
                indent=2,
                ensure_ascii=False,
            )

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(
            timezone.utc
        ).isoformat()

    # ================================================================
    # Public API
    # ================================================================

    def chunk(
        self,
        documents: list[Document],
    ) -> list[dict[str, Any]]:
        """Chunk all loaded knowledge-base documents."""

        all_chunks: list[dict[str, Any]] = []

        logger.info(
            "Starting KB chunking for {} documents",
            len(documents),
        )

        for document in documents:
            source = document.metadata["source"]

            try:
                chunks = (
                    self._build_chunks_for_document(
                        document
                    )
                )

                self._write_chunk_tracking(
                    document,
                    chunks,
                )

                self._update_ingestion_tracker(
                    document,
                    chunks,
                )

                all_chunks.extend(chunks)

                logger.info(
                    "Chunked {} into {} chunks",
                    source,
                    len(chunks),
                )

            except Exception:
                logger.exception(
                    "Failed to chunk {}",
                    source,
                )

        logger.success(
            "KB chunking complete: {} total chunks",
            len(all_chunks),
        )

        return all_chunks