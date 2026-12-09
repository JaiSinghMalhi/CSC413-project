import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
import os,  json, random

EMOTIONS = ["anger", "boredom", "empty", "enthusiasm", "fun", "happiness", "hate", "love", "neutral",
             "relief", "sadness", "surprise", "worry"]
LABELS = EMOTIONS

GROUPS = {
    "positive": ["enthusiasm", "fun", "happiness", "love", "relief"],
    "negative": ["anger", "boredom", "hate", "sadness", "worry"],
    "neutral":  ["neutral", "empty", "surprise"],
}

class EmotionClassifier(nn.Module):
    def __init__(self, num_labels=len(EMOTIONS), dropout=0, model_name="distilbert-base-uncased"): 
        super().__init__()  
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.pre_classifier = nn.Linear(hidden_size, hidden_size)  
        self.dropout = nn.Dropout(dropout)  
        self.classifier = nn.Linear(hidden_size, num_labels)  

    def forward(self, input_ids, attention_mask): 
        hidden = self.encoder(input_ids=input_ids, 
                              attention_mask=attention_mask).last_hidden_state 
        cls = hidden.select(1, 0)   
        x = torch.relu(self.pre_classifier(cls))
        h = self.dropout(x)
        logits = self.classifier(h)
        return logits

def train_onePath(model, dataloader, optimizer, loss_func, device):
    model.train()
    tot_loss = 0  
    tweet_num = 0  
    for batch in dataloader:
        optimizer.zero_grad()  
        input_ids = batch["input_ids"].to(device)   
        a_mask = batch["attention_mask"].to(device)    
        labels = batch["labels"].to(device) 
        logits = model(input_ids=input_ids, attention_mask=a_mask)
        loss = loss_func(logits, labels)   
        loss.backward()
        optimizer.step()
        tot_loss += loss.item() * len(labels) 
        tweet_num += len(labels)
    return tot_loss / tweet_num


def evaluate(model, dataloader, loss_func, device):
    model.eval()
    tot_loss = 0
    true_labels = []
    prediction_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            input = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids=input, attention_mask=mask)
            loss = loss_func(logits, labels)
            tot_loss += loss.item() * len(labels)
            proba = torch.softmax(logits, dim=1)
            true_labels += labels.tolist()
            prediction_labels += proba.argmax(dim=1).tolist()
            all_probs += proba.tolist()

    return {
        "loss": tot_loss / len(true_labels),
        "accuracy": accuracy_score(true_labels, prediction_labels),
        "macro_f1": f1_score(true_labels, prediction_labels, average="macro", zero_division=0),
        "proba": all_probs,
        "true": true_labels,
        "pred": prediction_labels,
    }

def logEvaluation(name, df, result, labels, dossier):
          
    true = result["true"]            
    pred = result["pred"]   
    probs = result["proba"]         
    row_ids = df["row_id"].tolist()
    texts = df["content"].tolist()
    rows = []
    for i in range(len(probs)):
        row = {
            "row_id": row_ids[i],
            "content": texts[i],
            "true": labels[true[i]],         
            "pred": labels[pred[i]],
            "confidence": max(probs[i]),    
        }
        for j in range(len(labels)):
            row["prob_" + labels[j]] = probs[i][j]    
        rows.append(row)
    logs = os.path.join(dossier, "logs")
    pd.DataFrame(rows).to_csv(os.path.join(logs, name + "_predictions.csv"), index=False)
    metrics = {
        "loss": float(result["loss"]),
        "accuracy": float(result["accuracy"]),
        "macro_f1": float(result["macro_f1"]),
    }
    with open(os.path.join(logs, name + "_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(name, metrics)

def train(model, training, valing, lossPf, val_loss,
          optimizer, epochs, device, dossier):
    modPath = os.path.join(dossier, "best_model.pt")
    history= []
    best_f1  = -1 
    for epoch in range(1, epochs + 1):
        train_loss = train_onePath(model, training, optimizer, lossPf, device)
        val = evaluate(model, valing, val_loss, device)

        print(f"epoch {epoch} | train loss {train_loss} | "
                      f"the loss {val['loss']} |  macro-F1 {val['macro_f1']}")
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
        }
        history.append(row)
        table = pd.DataFrame(history)                             
        

        if val["macro_f1"] > best_f1:
            save_model(model, modPath)
            print("better ", val["macro_f1"], " saved")
            best_f1 = val["macro_f1"]
        
    path = os.path.join(dossier, "logs", "history.csv")    
    table.to_csv(path, index=False)   

def save_model(model, path):
    torch.save({"state_dict": model.state_dict(),
                "model_name": model.encoder.name_or_path, 
                "emotions": LABELS}, path)

def Weighted_loss(train, num_class=13, power=0, device="cpu"):
    train_labels = train.labels
    weights = []
    n = len(train_labels)
    for c in range(num_class):
        count = train_labels.count(c)
        weight =  (n/(count*num_class))**power
        weights.append(weight)
    weights = torch.tensor(weights, dtype=torch.float, device=device)
    return nn.CrossEntropyLoss(weight=weights)

def freeze_encoder(model, num_trainable):
    for p in model.encoder.embeddings.parameters():
        p.requires_grad = False
    layers = model.encoder.transformer.layer
    notrain = len(layers) - num_trainable
    i = 0
    for layer in layers:
        if  i < notrain:
            layer.requires_grad_(False)   
        else:
            layer.requires_grad_(True)   
        i += 1

class Tweets:
    def __init__(self, data, tokenizer, max_length=64):
        tokenized = tokenizer(list(data["content"]), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        self.input_ids = tokenized["input_ids"]
        self.attention_mask = tokenized["attention_mask"]
        self.labels = data["label_id"].tolist()

    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }


def grouping(df, groups):
    ndf = df.copy()              
    group_names = list(groups.keys())
    emotion = ndf["sentiment"]
    label_id =  []

    for em in emotion:
        for id in range(len(group_names)):
            if em in groups[group_names[id]]:
                label_id.append(id)
    ndf["label_id"] = label_id
    return ndf

def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = EmotionClassifier(num_labels=len(ckpt["emotions"]), model_name=ckpt["model_name"],dropout=0.2)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device)

if __name__ == "__main__":
    CONFIG = {
    "name": "full_p1_e5",
    "power": 1,
    "trainable_layers": 6,
    "lr": 2e-5,
    "epochs": 5,
    "seed": 42,
    "run_test": False,
    "groups": None,
}
    torch.manual_seed(CONFIG["seed"])

   # Make the folder for the logs and model

    dossier = os.path.join("runs", CONFIG["name"])
    os.makedirs(os.path.join(dossier, "logs"), exist_ok=True)
    with open(os.path.join(dossier, "logs", "config.json"), "w") as f:
            json.dump(CONFIG, f, indent=2)

    # get the data split
   
    df = pd.read_csv("tweets_clean.csv")
    training = df[df["split"] == "train"]
    val = df[df["split"] == "validation"]
    test = df[df["split"] == "test"]
    
    #grouping for simpler label

    if CONFIG["groups"] is not None:
        training = grouping(training, CONFIG["groups"])
        val = grouping(val, CONFIG["groups"])
        test = grouping(test, CONFIG["groups"])
        LABELS = list(CONFIG["groups"].keys())
    else:
        LABELS = EMOTIONS    

    # Data creation and  loader 
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    training_loader = DataLoader(Tweets(training, tokenizer), batch_size=32, shuffle=True)
    val_loader   = DataLoader(Tweets(val, tokenizer),   batch_size=128)
    test_loader  = DataLoader(Tweets(test, tokenizer),  batch_size=128)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    #model creation and training 
    model = EmotionClassifier(num_labels=len(LABELS), dropout=0.2).to(device)
    freeze_encoder(model, CONFIG["trainable_layers"])     
    training_loss = Weighted_loss(training_loader.dataset, num_class=len(LABELS), power=CONFIG["power"], device=device)
    validation_bigL = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=0.01)
    train(model, training_loader, val_loader, training_loss, validation_bigL, optimizer, CONFIG["epochs"], device, dossier)
    best_path = os.path.join(dossier, "best_model.pt")
    model = load_model(best_path, device)
    evaluation = evaluate(model, val_loader, validation_bigL, device)
    logEvaluation("val", val, evaluation, LABELS, dossier)
    if CONFIG["run_test"]== True:
        tester = evaluate(model, test_loader, validation_bigL, device)
        logEvaluation("test", test, tester, LABELS, dossier)