import re
def preprocessing(text: str) -> str:
    text = text.lower()

    text = text.strip()

    text = re.sub(r"\s+", " ", text)

    return text
