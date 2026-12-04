import pickle
from time import perf_counter
from tests.adapters import run_train_bpe

start = perf_counter()
vocab, merges = run_train_bpe(
    input_path="data/owt_train.txt",
    vocab_size=10_000,
    special_tokens=["<|endoftext|>"],
)
elapsed = perf_counter() - start

with open("tinystories-bpe.pkl", "wb") as f:
    pickle.dump((vocab, merges), f)

print(f"训练耗时 {elapsed:.2f} 秒")
print(f"词表 {len(vocab)} 项，合并规则 {len(merges)} 条")
print("最长词元", repr(max(vocab.values(), key=len)))