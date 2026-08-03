import pandas as pd



def convert_target_text(parquest_file, output_txt_path):
    parquet_file_path = rf'{parquest_file}'

    df = pd.read_parquet(parquet_file_path)

    with open(output_txt_path, 'w', encoding='utf-8') as f:
        for _, row in df.iterrows():
            prompt = str(row['prompt']).strip() if pd.notna(row['prompt']) else ""
            response = str(row['response']).strip() if pd.notna(row['response']) else ""

            if prompt or response:
                f.write(f"{prompt}\n{response}\n\n")

    print(f"Success! Converted {len(df)} rows from Parquet to {output_txt_path}")








