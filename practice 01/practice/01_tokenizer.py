from collections import Counter

def pairs(tokens):
    return Counter(zip(tokens, tokens[1:]))

def merge(tokens, pair, new_id):
    out = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out

corpus = "banana banana bandana"
chars = sorted(set(corpus.replace(" ", "")))
stoi = {c: i for i, c in enumerate(chars)}
stoi[" "] = len(stoi)

stoi = {c: i for i, c in enumerate(chars)}
stoi[" "] = len(stoi)
itos = {i: c for c, i in stoi.items()}

tokens = [stoi[c] for c in corpus]   

c = pairs(tokens)                  
for (a, b), count in c.most_common(5):
    print(repr(itos[a]), "+", repr(itos[b]), "=", count)

tokens = [stoi[c] for c in corpus]
vocab = dict(stoi)
next_id = len(vocab)
merges = []
for _ in range(3):
    c = pairs(tokens)
    if not c:
        break
    pair = c.most_common(1)[0][0]
    merges.append(pair)
    tokens = merge(tokens, pair, next_id)
    vocab[f"m{next_id}"] = next_id
    next_id += 1
print("merges", len(merges))
print("sequence length after merges", len(tokens))
assert len(tokens) < len(corpus)
print("ok")
print("merges list:", merges)
print("final token ids:", tokens)