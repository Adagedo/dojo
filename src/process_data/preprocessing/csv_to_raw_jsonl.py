import csv
import json


def convert_csv_to_jsonl(input_csv, output_jsonl):

    with open(input_csv, 'r', encoding="utf-8") as input_file, open(output_jsonl, 'w', encoding="utf-8") as output_file:

        reader = csv.DictReader(input_file)
        for row in reader:
            if not row["Content"].strip():
                continue

            combined_text = f"{row['Content']}: {row["Title"]}"

            pretrain_object = {
                "text": combined_text
            }

            json.dump(pretrain_object, output_file)
            output_file.write("\n")

