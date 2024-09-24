import os
import time
import json
import requests
import argparse
from tqdm import tqdm
from multiprocessing import Pool

from utils.io import load_csv


def write_data_to_file(args):
    index, document, label = args
    response = None

    for i in range(20):
        try:
            response = get_answer(document)
            break
        except:
            time.sleep(3)

    if response:
        metadata = {
            'new_query': response,
            'label': label
        }

        if not os.path.exists('data/gen_gpt_v2'):
            os.mkdir('data/gen_gpt_v2')

        if not os.path.exists(f'data/gen_gpt_v2/{intent_name}'):
            os.mkdir(f'data/gen_gpt_v2/{intent_name}')

        with open(f'data/gen_gpt_v2/{intent_name}/{index}.json', 'a', encoding='utf-8') as file:
            file.write(json.dumps(metadata, ensure_ascii=False, indent=4) + '\n')


def get_answer(document):
    prompt = f"""Bạn hãy viết lại đoạn văn dưới đây theo một cách diễn đạt mới.
                 Đoạn văn: {document}.
                 AI Response:
            """
    url = "https://litellm.dev.ftech.ai/v1/chat/completions"

    headers = {
        "Content-Type": "application/json",
        'Authorization': 'Bearer sk-hPBBRAePsjmdlgxSX8ad3A'
    }

    data = {
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.9,
        "top_p": 0.9,
        "stream": False,
        "model": "gpt-4o-mini",
        "max_tokens": 4096
    }

    response = requests.post(url, headers=headers, data=json.dumps(data)).json()

    response = response['choices'][0]['message']['content']

    return response


def main(documents):
    documents = [(id, doc, label) for id, (doc, label) in enumerate(documents)]

    with Pool(processes=5) as p:
        max_iteration = len(documents)
        with tqdm(total=max_iteration) as pbar:
            for _ in p.imap_unordered(write_data_to_file, documents):
                pbar.update()


if __name__ == '__main__':
    from utils.io import load_jsonl

    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_path', default='/home/namdp/intent_cls/data/benchmark/bm_m8_full.jsonl', type=str)

    args = parser.parse_args()

    documents = load_jsonl(args.csv_path)
    documents = [(x['text'], x['label']) for x in documents]

    print(f'Number of documents: {len(documents)}')

    intent_name = args.csv_path.split('/')[-1].split('.')[0]

    main(documents)
