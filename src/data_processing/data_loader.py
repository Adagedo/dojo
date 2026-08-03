import tiktoken
from torch.utils.data import DataLoader, dataloader
from pathlib import Path
from src.data_processing.dojodataset import DojoDataset


def create_dataloader_v1(text_data, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True,
                         num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")

    dataset = DojoDataset(text_data=text_data, tokenizer=tokenizer, max_length=max_length, stride=stride)

    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)

    return dataloader





current_file = Path(__file__).resolve()
root_dir = current_file.parent.parent.parent
path = root_dir / "dummys.txt"

with open(path, "r", encoding="utf-8") as f:
    raw_text = f.read()

print(len(raw_text))

dl = create_dataloader_v1(raw_text, batch_size=8, max_length=5, stride=3, shuffle=True, drop_last=True, num_workers=0)
dataIter = iter(dl)
first = next(dataIter)
print(first)

