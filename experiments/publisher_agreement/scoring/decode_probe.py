"""Does the publisher's decoding (transformers 4.38.2, gpt2 tokenizer as
ReMDM's get_tokenizer sets it up) give the same text as the tokenizers
library's raw decode that DLMKit's scoring uses?"""

import transformers

print("transformers", transformers.__version__)
tok = transformers.AutoTokenizer.from_pretrained(
    "openai-community/gpt2", revision="607a30d783dfa663caf39e06633721c8d4cfcd7e"
)
print("clean_up_tokenization_spaces", tok.clean_up_tokenization_spaces)
text = "Hello , world . It 's a test ; isn 't it ? Yes ! n't 've 're 'm 'll"
ids = tok(text)["input_ids"]
a = tok.batch_decode([ids])[0]
b = tok._tokenizer.decode(ids, skip_special_tokens=False)
print(repr(a))
print(repr(b))
print("equal", a == b)
