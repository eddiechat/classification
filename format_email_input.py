"""
Email input formatting utility.

Assembles structured metadata + subject + body into a single text string
suitable for model input. Reserves ~100 tokens for metadata + subject,
~380 tokens for body, staying within the 512 token limit.
"""

from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-multilingual-cased"


def truncate_to_tokens(text: str, max_tokens: int, tokenizer=None) -> str:
    """Truncate text to approximately max_tokens using the tokenizer."""
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return text
    truncated_tokens = tokens[:max_tokens]
    return tokenizer.decode(truncated_tokens, skip_special_tokens=True)


def format_email_input(email: dict, max_body_tokens: int = 380) -> str:
    """
    Assemble model input from email metadata and content.

    Args:
        email: dict with keys:
            - from_name, from_email: sender info
            - to_count: number of recipients
            - cc_count: number of CC recipients
            - has_attachments: bool
            - has_unsubscribe: bool (List-Unsubscribe header present)
            - reply_depth: int (0=new, 1=reply, 2+=deep thread)
            - subject: email subject line
            - body_text: plain text body
        max_body_tokens: max tokens to use for body text

    Returns:
        Formatted string ready for tokenization.
    """
    meta = []
    meta.append(f"[FROM: {email['from_name']} <{email['from_email']}>]")
    meta.append(f"[TO: {email['to_count']} recipients]")
    meta.append(f"[CC: {email['cc_count']}]")
    meta.append(f"[HAS_ATTACHMENTS: {'yes' if email['has_attachments'] else 'no'}]")
    meta.append(
        f"[LIST_UNSUBSCRIBE: {'present' if email['has_unsubscribe'] else 'absent'}]"
    )
    meta.append(f"[REPLY_DEPTH: {email['reply_depth']}]")

    header = "\n".join(meta)
    subject = f"Subject: {email['subject']}"
    body = truncate_to_tokens(email["body_text"], max_body_tokens)

    return f"{header}\n\n{subject}\n\n{body}"
