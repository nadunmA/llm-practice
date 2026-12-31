from transformers import AutoTokenizer

model_id = "HuggingFaceH4/zephyr-7b-beta"

tokenizer = AutoTokenizer.from_pretrained(model_id)

print("Tokenizer loaded!")

print("Chat template available:")
print(tokenizer.chat_template is not None)

# stored conversation
messages = [
    {
        "role": "system",
        "content": "You are a helpful AI assistant."
    },
    {
        "role": "user",
        "content": "What is RAG?"
    },
    {
        "role": "assistant",
        "content": "RAG stands for Retrieval-Augmented Generation."
    },
    {
        "role": "user",
        "content": "Why is it useful?"
    }
]

# apply chat template
formatted_chat = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False
)

print("\nFormatted Conversation:")
print(formatted_chat)