from transformers import AutoTokenizer, GPT2TokenizerFast


DECODER_DOMAIN_TOKENS = (
    '[INDICATION]', '[HISTORY]', '[RESERVED]', '[FINDINGS]',
    '[PRIOR_FINDINGS]', '[NO_PRIOR]',
)


def build_tokenizers(cxr_bert_path, distilgpt2_path):
    encoder_tokenizer = AutoTokenizer.from_pretrained(
        cxr_bert_path, trust_remote_code=True
    )
    decoder_tokenizer = GPT2TokenizerFast.from_pretrained(distilgpt2_path)
    decoder_tokenizer.add_special_tokens({
        'pad_token': '[PAD]', 'sep_token': '[SEP]', 'cls_token': '[CLS]',
    })
    decoder_tokenizer.add_tokens(list(DECODER_DOMAIN_TOKENS))
    return encoder_tokenizer, decoder_tokenizer
