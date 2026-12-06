# Modified from EAGLE (https://github.com/SafeAILab/EAGLE), Apache-2.0.
import json
from transformers import AutoTokenizer
import numpy as np

# Compares the throughput of two answer files. Edit the tokenizer and the two paths:
# jsonl_file = a speculative run, jsonl_file_base = the matching autoregressive baseline
# (baseline files store new_tokens = 0, so their tokens are counted with the tokenizer).
tokenizer=AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf")

jsonl_file = "alpaca/meta-llama/Llama-2-7b-chat-hf.jsonl"
jsonl_file_base = "sum/lmsys/Vicuna-7B-v1.3.jsonl"


data = []
with open(jsonl_file, 'r', encoding='utf-8') as file:
    for line in file:
        json_obj = json.loads(line)
        data.append(json_obj)



speeds=[]
for datapoint in data:
    tokens=sum(datapoint["choices"][0]['new_tokens'])
    times = sum(datapoint["choices"][0]['wall_time'])
    speeds.append(tokens/times)


data = []
with open(jsonl_file_base, 'r', encoding='utf-8') as file:
    for line in file:
        json_obj = json.loads(line)
        data.append(json_obj)


total_time=0
total_token=0
speeds0=[]
for datapoint in data[:80]:
    qid=datapoint["question_id"]
    answer=datapoint["choices"][0]['turns']
    tokens = 0
    for i in answer:
        tokens += (len(tokenizer(i).input_ids) - 1)
    times = sum(datapoint["choices"][0]['wall_time'])
    speeds0.append(tokens / times)
    total_time+=times
    total_token+=tokens



print('speed',np.array(speeds).mean())
print('speed0',np.array(speeds0).mean())
print("ratio",np.array(speeds).mean()/np.array(speeds0).mean())


