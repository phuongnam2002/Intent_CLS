import os

from glob import glob
from tqdm import tqdm
from utils.io import load_json, load_csv, write_jsonl

if __name__ == '__main__':
    csv_files = glob(pathname='data/raw_data/*.csv')

    for file in tqdm(csv_files):
        if "bm_m8" in file:
            continue
        data = load_csv(file)
        intent_name = file.split('/')[-1].split('.')[0]

        json_data = []

        for text in data:
            result = {
                'text': text,
                'label': intent_name
            }
            json_data.append(result)

        json_files = glob(pathname=f'data/gen_gpt/{intent_name}/*.json')

        for json_file in json_files:
            x = load_json(json_file)

            result = {
                'text': x['new_query'],
                'label': intent_name
            }

            json_data.append(result)

        if not os.path.exists('data/train'):
            os.mkdir('data/train')

        print(f'File {intent_name} has {len(json_data)}')

        write_jsonl(file_path=f'data/train/{intent_name.lower()}.jsonl', data=json_data)
