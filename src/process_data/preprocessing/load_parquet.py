from pathlib import Path
import pandas as pd
from src.process_data.preprocessing.txt_to_raw_jsonl import Text2JsonlPipeline


def get_column_value(row, possible_names):
    """Helper to get the first matching column value from a list of possible names."""
    for col in possible_names:
        if col in row.index and pd.notna(row[col]):
            val = str(row[col]).strip()
            if val:
                return val
    return ""


def convert_target_text(output_txt_path: Path, output_jsonl_path: Path):
    math_dir = Path(r"C:\Users\User\Desktop\dojo\data\math")

    if math_dir.exists():
        parquet_files = [
            file
            for file in math_dir.iterdir()
            if file.is_file() and file.suffix == ".parquet"
        ]
        print(f"Found {len(parquet_files)} parquet files.")

        # Common column names across datasets
        prompt_cols = ["prompt", "problem", "question", "instruction", "input"]
        response_cols = ["response", "solution", "answer", "output", "completion"]
        single_text_cols = ["text", "content"]

        total_rows = 0

        # FIXED: Changed "w" to "a" to append instead of overwrite
        with open(output_txt_path, "a", encoding="utf-8") as f:
            for parquet_file in parquet_files:
                df = pd.read_parquet(parquet_file)
                total_rows += len(df)

                print(f"Processing {parquet_file.name} | Columns: {list(df.columns)}")

                for _, row in df.iterrows():
                    # Check for prompt/response pairs
                    prompt = get_column_value(row, prompt_cols)
                    response = get_column_value(row, response_cols)

                    # Check if dataset just uses a single 'text' column
                    single_text = get_column_value(row, single_text_cols)

                    if prompt or response:
                        f.write(f"{prompt}\n{response}\n\n")
                    elif single_text:
                        f.write(f"{single_text}\n\n")

        print(
            f"Success! Appended {total_rows} total rows to {output_txt_path}"
        )

    # # Pass full Path objects (as strings) to the pipeline
    # pipeline = Text2JsonlPipeline()
    # pipeline.process_file(str(output_txt_path), str(output_jsonl_path))


if __name__ == "__main__":
    temp_txt_path = Path(r"C:\Users\User\Desktop\dojo\data\train_data.txt")
    final_jsonl_path = Path(r"C:\Users\User\Desktop\dojo\data\train_data.jsonl")

    convert_target_text(temp_txt_path, final_jsonl_path)