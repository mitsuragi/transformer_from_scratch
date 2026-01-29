import json
import os
import argparse
import matplotlib.pyplot as plt

def load_history(path):
    with open(path, 'r') as f:
        data = json.load(f)
    return data['train_history'], data['val_history']
 
def plot_loss(train_history, val_history, output_dir):
    epochs_train = [e['epoch'] for e in train_history]
    train_loss = [e['loss'] for e in train_history]

    epochs_val = [e['epoch'] for e in val_history]
    val_loss = [e['loss'] for e in val_history]

    plt.figure(figsize=(8,5))
    plt.plot(epochs_train, train_loss, label='Train loss')
    plt.plot(epochs_val, val_loss, label='Val loss')

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Сравнение loss по train и val')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, 'loss.png'), dpi=300)
    plt.close()

def plot_metrics(val_history, output_dir):
    epochs = [e['epoch'] for e in val_history]

    precision = [e["precision"] for e in val_history]
    recall = [e["recall"] for e in val_history]
    f1 = [e["f1"] for e in val_history]
    roc_auc = [e["roc_auc"] for e in val_history]

    plt.figure(figsize=(8,5))
    
    plt.plot(epochs, precision, label="Precision")
    plt.plot(epochs, recall, label="Recall")
    plt.plot(epochs, f1, label="F1-score")
    plt.plot(epochs, roc_auc, label="ROC-AUC")

    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.title('Метрики на валидационной выборке')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, 'metrics.png'), dpi=300)
    plt.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-j', type=str)
    parser.add_argument('-o', type=str, default='plots')

    args = parser.parse_args()

    os.makedirs(args.o, exist_ok=True)

    train_history, val_history = load_history(args.j)
    
    plot_loss(train_history, val_history, args.o)
    plot_metrics(val_history, args.o)
