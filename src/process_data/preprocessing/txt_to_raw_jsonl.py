import json



def convert_txt_to_jsonl(txt_file, jsonl_file):

    with open(txt_file, 'r', encoding="utf-8") as input_txt_file, open(jsonl_file, 'w', encoding="utf-8") as jsonl_file:

        content = input_txt_file.read()

        paragraphs = content.split('\n\n')

        for paragraph in paragraphs:

            clean_text = paragraph.strip()
            if not clean_text:
                continue

            pretrained_object = {
                "text": clean_text
            }

            json.dump(pretrained_object, jsonl_file)
            jsonl_file.write('\n')