import json
import re


import unicodedata


class Text2JsonlPipeline:

    def __init__(
        self,
        target_chunk_words=500,
        min_doc_words=50,
        line_max_comma_ratio=0.15,
    ):
        self.target_chunk_words = target_chunk_words
        self.min_doc_words = min_doc_words
        self.line_max_comma_ratio = line_max_comma_ratio

    def is_noisy_line(self, line: str) -> bool:

        stripped = line.strip()
        if not stripped:
            return False

        comma_ratio = stripped.count(',') / max(len(stripped), 1)
        if comma_ratio > self.line_max_comma_ratio:
            return True

        if re.match(r'^\s*["\'],|,\s*["\']', stripped):
            return True

        return False

    def clean_and_prefilter(self, raw_text: str) -> str:

        normalized = unicodedata.normalize('NFKC', raw_text)
        clean_lines = []

        for line in normalized.splitlines():
            if not self.is_noisy_line(line):
                clean_lines.append(line)

        return '\n'.join(clean_lines)

    def aggregate_into_chunks(self, text: str) -> list[str]:

        paragraphs = re.split(r'\n\s*\n', text)
        chunks = []
        current_chunk = []
        current_word_count = 0

        for paragraph in paragraphs:
            p_clean = paragraph.strip()
            if not p_clean:
                continue

            p_words = len(p_clean.split())

            if (
                current_word_count + p_words > self.target_chunk_words
                and current_word_count >= self.min_doc_words
            ):
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = [p_clean]
                current_word_count = p_words
            else:
                current_chunk.append(p_clean)
                current_word_count += p_words

        if current_chunk and current_word_count >= self.min_doc_words:
            chunks.append('\n\n'.join(current_chunk))

        return chunks

    def process_file(self, input_path: str, output_path: str):
        with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
            raw_text = f.read()

        filtered_text = self.clean_and_prefilter(raw_text)
        documents = self.aggregate_into_chunks(filtered_text)

        with open(output_path, 'a', encoding='utf-8') as f:
            for doc in documents:
                payload = {'text': doc}
                f.write(json.dumps(payload, ensure_ascii=False) + '\n')

        print(
            f"Successfully appended {len(documents)} context-rich documents to {output_path}!"
        )


pipeline = Text2JsonlPipeline(target_chunk_words=400, min_doc_words=40)
# pipeline.process_file('Calculus Volume 1.pdf', 'test.jsonl')