from datasets import load_dataset

dataset = load_dataset(
    "json",
    data_files="conversations.jsonl"
)

print(dataset)
print("Number of records:", len(dataset["train"]))

print("\nFirst conversation:")
print(dataset["train"][0])


# use map() add new columns
def extract_messages(example):
    user_text = next(
        (
            message["content"]
            for message in example["messages"]
            if message["role"] == "user"
        ),
        ""
    )

    assistant_text = next(
        (
            message["content"]
            for message in example["messages"]
            if message["role"] == "assistant"
        ),
        ""
    )

    return {
        "user_text": user_text,
        "assistant_text": assistant_text,
        "user_message_length": len(user_text)
    }


processed_dataset = dataset.map(extract_messages)

print("New columns:")
print(processed_dataset["train"].column_names)

print("\nFirst record:")
print(processed_dataset["train"][0])

# filter records
filtered_dataset = processed_dataset.filter(
    lambda example: example["user_message_length"] >= 16
)

print("Filtered records:", len(filtered_dataset["train"]))

for example in filtered_dataset["train"]:
    print(example["ticket_id"], example["user_text"])