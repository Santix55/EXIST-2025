import json
import pandas as pd
from collections import Counter
from torch.utils.data import Dataset
import torch
from transformers import XLMRobertaForSequenceClassification, RobertaForSequenceClassification, XLMRobertaTokenizer, RobertaTokenizer, TrainingArguments, Trainer
from torch.utils.data import Dataset, random_split
import torch
import evaluate
import optuna



def compute_metrics(eval_pred):
    metric = evaluate.load("accuracy")
    logits, labels = eval_pred

    # Convertir logits a un tensor
    logits = torch.tensor(logits)

    predictions = torch.argmax(logits, dim=-1)
    accuracy = metric.compute(predictions=predictions, references=labels)
    return {"accuracy": accuracy["accuracy"]}

class MyDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.texts = df[input_field].values
        self.labels = df['label'].values
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            add_special_tokens=True,
            max_length=256,  # Reducir el tamaño máximo de secuencia
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }
    
    
def main(train_file, time_min, lang, model_name, target_label, input_field):

    # Cargar datos de entreamiento
    with open(train_file, 'r', encoding='utf-8') as f:
        trainingJSON = json.load(f)

    # La predicción de la etiqueta debe de ser lo que dice la mayoría
    for element in trainingJSON.values():
        element['label'] = Counter(element[target_label])["YES"] > Counter(element[target_label])["NO"]

    # Convertir a DataFrame
    training = pd.DataFrame.from_dict(trainingJSON, orient='index')

    # SOLO USAR DATOS EN LA LENGUA ELEGIDA
    training = training[training['lang'] == lang]

    tokenizer = XLMRobertaTokenizer.from_pretrained(model_name) if model_name=="xlm-roberta-base" else RobertaTokenizer.from_pretrained(model_name)
    dataset = MyDataset(training, tokenizer)
   
    train_ratio = 0.75
    train_size =  int(train_ratio * len(dataset))
    eval_size = len(dataset) - train_size
    train_dataset, eval_dataset = random_split(dataset, [train_size, eval_size])

    # Liberar memoria no utilizada antes de entrenar
    torch.cuda.empty_cache()
    
    def objective(trial):
        model = XLMRobertaForSequenceClassification.from_pretrained(model_name, num_labels=2) if model_name=="xlm-roberta-base" else RobertaForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
        # Sugerir hiperparámetros
        batch_size = trial.suggest_categorical('batch_size', [4])  # Ajustar tamaños de batch
        learning_rate = trial.suggest_float('learning_rate', 1e-5, 5e-5, log=True)
        num_train_epochs = trial.suggest_int('num_train_epochs', 1, 5)

        training_args = TrainingArguments(
            output_dir= f'./results/trial/trial_{trial.number}',
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
            learning_rate=learning_rate,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            gradient_accumulation_steps=2,  # Acumular gradientes para reducir el uso de memoria
            fp16=True,  # Usar entrenamiento de precisión mixta
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics  # Añadir la función de cálculo de métricas
        )

        trainer.train()
        eval_result = trainer.evaluate()
        return eval_result['eval_loss']
    
    # Run the study
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, timeout=time_min*60)

    # Show the best hyperparameters
    print("Best hyperparameters: ", study.best_params)
    print("Best trial: ", study.best_trial)
    print("Best trial value: ", study.best_trial.value)

    # Save the JSON
    study.best_params["model"] = model_name
    with open(model_name+"-"+lang+"task11".json, 'w') as f:
        json.dump(study.best_params, f, indent=4)

if __name__ == '__main__':
    train_file = "EXIST 2025 Dataset V0.3/EXIST 2025 Tweets Dataset/training/EXIST2025_training.json"
    time_min = 30

    lang = "en"
    model_name = "xlm-roberta-base" if lang == "es" else "roberta-large"

    target_label = "labels_task1_1"
    input_field = "tweet"
    main(train_file=train_file, time_min=time_min, lang=lang, model_name=model_name, target_label=target_label, input_field=input_field)