from dataset import get_dataloaders
from transformer import TransformerClassifier
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score
from tqdm import tqdm
import argparse
import os
import json

def train(model, dataloader, optimizer, criterion, epoch, device):
    model.train()

    total_loss = 0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc=f'Train epoch {epoch}')
    for batch in pbar:
        x = batch['input_ids'].to(device)
        y = batch['label'].to(device)

        optimizer.zero_grad()

        pred = model(x)
        loss = criterion(pred, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = pred.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    return avg_loss, accuracy, precision, recall, f1

def eval(model, dataloader, criterion, device):
    model.eval()

    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluation'):
            x = batch['input_ids'].to(device)
            y = batch['label'].to(device)

            pred = model(x)
            loss = criterion(pred, y)

            probs = torch.softmax(pred, dim=1)[:,1]
            total_loss += loss.item()
            preds = pred.argmax(dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    return avg_loss, accuracy, precision, recall, f1, roc_auc

def test(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Testing'):
            x = batch['input_ids'].to(device)
            y = batch['label'].to(device)

            pred = model(x)

            probs = torch.softmax(pred, dim=1)[:,1]
            preds = pred.argmax(dim=1)
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    roc_auc = roc_auc_score(all_labels, all_probs)

    return precision, recall, f1, roc_auc


def main():
    parser = argparse.ArgumentParser(description='Learnin transformer from scratch')
    parser.add_argument('--data_dir', type=str, default='input', help='Директория с исходными данными')
    parser.add_argument('--batch_size', type=int, default=16, help='Размер батча')
    parser.add_argument('--epochs', type=int, default=10, help='Количество эпох')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='models', help='Директория для сохранения моделей и результатов')
    parser.add_argument('--max_len', type=int, default=256, help='Максимальная длина текста')
    parser.add_argument('--dropout', type=float, default=0.1, help='Коэффициент dropout')
    parser.add_argument('--num_workers', type=int, default=0, help='Количество workers для даталоадера')

    args = parser.parse_args()

    device = torch.device('cude' if torch.cuda.is_available() else 'cpu')
    print(f'Используется {device}')

    os.makedirs(args.save_dir, exist_ok=True)

    print('Загрузка данных...')
    dataloaders = get_dataloaders(args.data_dir, args.batch_size, args.max_len, args.num_workers)
    train_dataloader = dataloaders['train']
    eval_dataloader = dataloaders['eval']
    test_dataloader = dataloaders['test']
    vocab = dataloaders['vocab']

    model = TransformerClassifier(
        vocab_size=len(vocab),
        pad_idx=vocab.get('<PAD>'),
        max_length=args.max_len,
        dropout=args.dropout,
        device=str(device),
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=2
    )

    print('Начало обучения')

    model_name = ""
    best_val_acc = 0
    train_history = []
    val_history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_prec, train_rec, train_f1 = train(
            model, train_dataloader, optimizer, criterion, epoch, device
        )

        val_loss, val_acc, val_prec, val_rec, val_f1, val_roc = eval(
            model, eval_dataloader, criterion, device
        )

        train_history.append({
            'epoch': epoch,
            'loss': train_loss,
            'accuracy': train_acc,
            'precision': train_prec,
            'recall': train_rec,
            'f1': train_f1
        })

        val_history.append({
            'epoch': epoch,
            'loss': val_loss,
            'accuracy': val_acc,
            'precision': val_prec,
            'recall': val_rec,
            'f1': val_f1,
            'roc_auc': val_roc 
        })

        scheduler.step(val_f1)

        print(f'Epoch {epoch}/{args.epochs}:')
        print(f'Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, '
            f'Precision: {train_prec:.4f}, Recall: {train_rec:.4f}, F1: {train_f1:.4f}')
        print(f'Eval - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, Precision: {val_prec:.4f}, '
            f'Recall: {val_rec:.4f}, F1: {val_f1:.4f}, ROC-AUC: {val_roc:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_name = 'transformer_from_scratch.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_precision': val_prec,
                'val_recall': val_rec,
            }, os.path.join(args.save_dir, model_name))

    print('Тестирование лучшей модели')
    checkpoint = torch.load(os.path.join(args.save_dir, model_name), map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    test_prec, test_rec, test_f1, test_roc = test(model, test_dataloader, device)

    print('Результаты на тестовой выборке:')
    print(f'Precision:  {test_prec:.4f}')
    print(f'Recall:     {test_rec:.4f}')
    print(f'F1-Score:   {test_f1:.4f}')
    print(f'ROC-AUC:    {test_roc:.4f}')

    results = {
        'train_history': train_history,
        'val_history': val_history,
        'test_result': {
            'precision': test_prec,
            'recall': test_rec,
            'f1': test_f1,
            'roc_auc': test_roc
        }
    }

    result_name = 'transformer_from_scratch.json'
    with open(os.path.join(args.save_dir, result_name), 'w') as f:
        json.dump(results, f, indent=4)

    print(f'Результаты сохранены в {os.path.join(args.save_dir, result_name)}')

if __name__ == '__main__':
    main()
