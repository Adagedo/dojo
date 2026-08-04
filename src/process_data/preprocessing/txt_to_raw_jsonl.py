import json
import re
import unicodedata


class Text2JsonlPipeline:

    def __init__(
        self,
        target_chunk_words=400,
        min_doc_words=40,
        line_max_comma_ratio=0.15,
    ):
        self.target_chunk_words = target_chunk_words
        self.min_doc_words = min_doc_words
        self.line_max_comma_ratio = line_max_comma_ratio

    def is_noisy_line(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        comma_ratio = stripped.count(",") / max(len(stripped), 1)
        if comma_ratio > self.line_max_comma_ratio:
            return True
        if re.match(r'^\s*["\'],|,\s*["\']', stripped):
            return True
        return False

    def process_file(
        self, input_path: str, output_path: str, domain: str = "stem"
    ):
        print(f"Streaming text from {input_path} to {output_path}...")

        current_paragraph_lines = []
        current_chunk = []
        current_word_count = 0
        written_count = 0

        # FIXED: Changed "w" to "a" for output_path to append without overwriting
        with (
            open(input_path, "r", encoding="utf-8", errors="ignore") as infile,
            open(output_path, "a", encoding="utf-8") as outfile,
        ):

            for line in infile:
                # Clean line
                norm_line = unicodedata.normalize("NFKC", line)
                if self.is_noisy_line(norm_line):
                    continue

                # Empty line signals paragraph boundary
                if not norm_line.strip():
                    if current_paragraph_lines:
                        paragraph_text = "\n".join(
                            current_paragraph_lines
                        ).strip()
                        current_paragraph_lines = []

                        if paragraph_text:
                            p_words = len(paragraph_text.split())

                            if (
                                current_word_count + p_words
                                > self.target_chunk_words
                                and current_word_count >= self.min_doc_words
                            ):

                                doc_text = "\n\n".join(current_chunk)
                                payload = {
                                    "text": doc_text,
                                    "meta": {"domain": domain},
                                }
                                outfile.write(
                                    json.dumps(payload, ensure_ascii=False)
                                    + "\n"
                                )
                                written_count += 1

                                current_chunk = [paragraph_text]
                                current_word_count = p_words
                            else:
                                current_chunk.append(paragraph_text)
                                current_word_count += p_words
                else:
                    current_paragraph_lines.append(norm_line.rstrip())

            # Flush remaining chunk at EOF
            if current_paragraph_lines:
                current_chunk.append(
                    "\n".join(current_paragraph_lines).strip()
                )

            if current_chunk and current_word_count >= self.min_doc_words:
                doc_text = "\n\n".join(current_chunk)
                payload = {"text": doc_text, "meta": {"domain": domain}}
                outfile.write(json.dumps(payload, ensure_ascii=False) + "\n")
                written_count += 1

        print(
            f"Successfully appended {written_count} documents into {output_path}!"
        )


