"""
We start with preparing the tweet dataset for training.
Then we clean the text, remove duplicate 
Finally, save the cleaned tweets with their split assignments in one CSV.
"""
import argparse
import csv
import html
import re
import unicodedata
from pathlib import Path
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer


LABELS = (
    "anger", "boredom", "empty", "enthusiasm", "fun", "happiness", "hate",
    "love", "neutral", "relief", "sadness", "surprise", "worry",
)
# keep this order fixed so each emotion gets the same number on every run.
LABEL_IDS = {}
for index, label in enumerate(LABELS):
    LABEL_IDS[label] = index
# use one specific tokenizer version so updates do not change the prepared data.
MODEL = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
SEED = 42
FIELDS = ("row_id", "content", "sentiment", "label_id", "split", "n_tokens")
# match complete html entities like &amp; or &#39; before decoding them.
ENTITY = re.compile(r"&(?:#[xX][0-9a-fA-F]+|#[0-9]+|[A-Za-z][A-Za-z0-9]+);")
# avoid treating the @ inside an email address as a user mention.
MENTION = re.compile(r"(?<![\w@])@[A-Za-z0-9_]+(?!\w)")
URL = re.compile(r'(?i)(?<!\w)(?:https?://|www\.)[^\s<>"]+')
# after masking a tweet containing only users or links has no other text to learn from.
PLACEHOLDERS_ONLY = re.compile(r"(?:\[(?:USER|URL)\](?:\s+|$))+")


def  Cleanlinks(link):
 # Mask a URL while keeping punctuation at the end of the match.
    grouped = link.group()
    trim = grouped.rstrip(".,!?;:")
    dots = grouped[len(trim):]

    return "[URL]" + dots


def clean_tweet(raw): 
# Decode HTML, and mask URLs and mentions.
    # remove html bug, metions and extra spaces

    decoded = ENTITY.sub(lambda Htmlissue: html.unescape(Htmlissue.group()), raw)

    text = unicodedata.normalize("NFC", decoded)

    text = URL.sub(Cleanlinks, text)
    text = MENTION.sub("[USER]", text)


  
    wordlst = text.split()
    tweet = " ".join(wordlst)

    return tweet

def prepare_dataset(source, output, ):

    
    tokenizer = Tokenizer.from_pretrained(MODEL, revision=REVISION)


    # clean each tweet and group tweets with identical token ids.
    groups = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        for row_id, row in enumerate(reader, 1):
            text = clean_tweet(row["content"])
            if PLACEHOLDERS_ONLY.fullmatch(text):
                continue

            tokens = tuple(tokenizer.encode(text).ids)
            # skip tweets with only the two special tokens left.
            if len(tokens) <= 2:
                continue

            tweet = {  
                "row_id": row_id,
                "content": text, 
                "sentiment": row["sentiment"], 
                "label_id": LABEL_IDS[row["sentiment"]],
                "n_tokens": len(tokens),
            }
            if tokens not in groups:
                groups[tokens] = []
            groups[tokens].append(tweet)

    # keep the first copy when labels agree and drop the group when they conflict.
    clean_rows = []   
    for group in groups.values():  
        conflicting = False  
        for tweet in group:                    
            if tweet["sentiment"] != group[0]["sentiment"]:
                conflicting = True
                break    
        if not conflicting:    
            clean_rows.append(group[0])

    clean_rows.sort(key=lambda row: row["row_id"])
               
    # split 70/15/15. stratification keeps class proportions similar across splits.
    labels = [row["sentiment"] for row in clean_rows]
    train, next = train_test_split(
        clean_rows, test_size=0.30, stratify=labels, random_state=SEED,
    )         
    holdout_labels = [row["sentiment"] for row in next]
    validation, test = train_test_split(
        next, test_size=0.5, stratify=holdout_labels, random_state=SEED,
    )          
                 
    splits = {"train": train, "validation": validation, "test": test}
    prepared = []
    for name, split_rows in splits.items():
        for row in split_rows:
            row["split"] = name
            prepared.append(row)
           
    # save in source-row order. the split column still records where each tweet belongs.
    prepared.sort(key=lambda row: row["row_id"])

    with (output / "tweets_clean.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(prepared)
          

def main():
   
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("prepared"))

    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prepare_dataset(args.source, args.out)


if __name__ == "__main__":
    main()
