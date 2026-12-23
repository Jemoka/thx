from theseus.data.datasets import ChatTurn
from theseus.data.tokenizer import HuggingFaceTokenizer
from tests.test_rollout_eos import build_inference


class FakeHFBackend:
    eos_token_id = 0

    def apply_chat_template(
        self,
        turns,
        tokenize,
        add_generation_prompt,
        return_tensors=None,
    ):
        del return_tensors
        user_msg = turns[-1]["content"]
        if tokenize:
            if user_msg == "What is the capital of France?":
                return [11, 12]
            if user_msg == "Fuck you!":
                return [21, 22]
            raise AssertionError(f"unexpected user message: {user_msg}")
        suffix = "|assistant" if add_generation_prompt else ""
        return f"rendered::{user_msg}{suffix}"

    def __call__(self, texts, add_special_tokens=False):
        del add_special_tokens
        # If rollout ever falls back to render-then-batch-tokenize for chat
        # inputs, this intentionally corrupts the second prompt.
        ids = []
        for text in texts:
            if "Fuck you!" in text:
                ids.append([])
            else:
                ids.append([31, 32])
        return {"input_ids": ids}

    def decode(
        self,
        tokens,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    ):
        del skip_special_tokens, clean_up_tokenization_spaces
        return " ".join(str(tok) for tok in tokens)

    def batch_decode(
        self,
        tokens_batch,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    ):
        del skip_special_tokens, clean_up_tokenization_spaces
        return [self.decode(tokens) for tokens in tokens_batch]


def test_rollout_chat_inputs_use_direct_hf_chat_tokenization():
    inference = build_inference(batch_size=2)
    tokenizer = HuggingFaceTokenizer(FakeHFBackend())
    convos = [
        [
            ChatTurn("system", "You are a helpful assistant."),
            ChatTurn("user", "What is the capital of France?"),
        ],
        [
            ChatTurn("system", "You are a helpful assistant."),
            ChatTurn("user", "Fuck you!"),
        ],
    ]

    out = inference.rollout(
        convos,
        encoding=tokenizer,
        max_new_tokens=2,
        max_prompt_length=4,
        return_type="indices",
    )

    assert [row[:-2] for row in out] == [[11, 12], [21, 22]]
