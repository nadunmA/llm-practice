from transformers import AutoTokenizer

model_id = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_id)

print("Tokenizer loaded successfully!")

#Padding & Attention Mask
texts = [
    "Hello",
    "I love machine learning",
    "What is an LLM?",
    "Python is easy to learn",
    "I am learning AI engineering",
    "RAG stands for Retrieval Augmented Generation",
    "Embeddings represent text as vectors",
    "Transformers are used in modern AI",
    "I want to build an AI application",
    "Machine learning is interesting"
]

for text in texts:
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.encode(text)

    print("Text:", text)
    print("Tokens:", tokens)
    print("Token IDs:", token_ids)
    print("-" * 40)


texts = [
    "Hello",
    "I love AI"
]

encoded = tokenizer(
    texts,
    padding=True,
)

print("Input IDs:")
print(encoded["input_ids"])

print("Attention Mask:")
print(encoded["attention_mask"])


# special token inspect
print("Special Tokens Map:")
print(tokenizer.special_tokens_map)

print("\nAll Special Tokens:")
print(tokenizer.all_special_tokens)

print("\nCLS Token:")
print(tokenizer.cls_token)

print("\nSEP Token:")
print(tokenizer.sep_token)

print("\nPAD Token:")
print(tokenizer.pad_token)