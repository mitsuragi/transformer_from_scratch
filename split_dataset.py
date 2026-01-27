import os
import random
import shutil
import argparse
import csv
from pathlib import Path


def split_class(files, train_ratio, eval_ratio, test_ratio):
    random.shuffle(files)
    n = len(files)

    n_train = int(n * train_ratio)
    n_eval = int(n * eval_ratio)

    train_files = files[:n_train]
    eval_files = files[n_train:n_train + n_eval]
    test_files = files[n_train + n_eval:]

    return train_files, eval_files, test_files


def copy_files(files, src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for file in files:
        shutil.copy2(
            src_dir / file,
            dst_dir / file
        )


def add_to_csv(rows, files, src_dir, label_id):
    for file in files:
        text = (src_dir / file).read_text(encoding="utf-8")
        rows.append({
            "text": text,
            "label": label_id
        })


def save_csv(rows, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    random.seed(args.seed)

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    train_ratio, eval_ratio, test_ratio = args.train, args.eval, args.test

    if not abs(train_ratio + eval_ratio + test_ratio - 1.0) < 1e-6:
        raise ValueError("Сумма пропорций должна быть равна 1.0")

    # CSV-контейнеры
    csv_data = {
        "train": [],
        "eval": [],
        "test": []
    }

    for label_name, label_id in [("fake", 0), ('real' if os.path.exists(os.path.join(input_dir, 'real')) else 'legit', 1)]:
        src_dir = input_dir / label_name
        files = os.listdir(src_dir)

        train_f, eval_f, test_f = split_class(
            files,
            train_ratio,
            eval_ratio,
            test_ratio
        )

        # Копирование файлов
        copy_files(train_f, src_dir, output_dir / "train" / label_name)
        copy_files(eval_f, src_dir, output_dir / "eval" / label_name)
        copy_files(test_f, src_dir, output_dir / "test" / label_name)

        # CSV
        add_to_csv(csv_data["train"], train_f, src_dir, label_id)
        add_to_csv(csv_data["eval"], eval_f, src_dir, label_id)
        add_to_csv(csv_data["test"], test_f, src_dir, label_id)

        print(
            f"{label_name}: "
            f"train={len(train_f)}, "
            f"eval={len(eval_f)}, "
            f"test={len(test_f)}"
        )

    # Сохранение CSV
    os.makedirs(output_dir, exist_ok=True)
    save_csv(csv_data["train"], output_dir / "train.csv")
    save_csv(csv_data["eval"], output_dir / "eval.csv")
    save_csv(csv_data["test"], output_dir / "test.csv")

    print("\nCSV файлы сохранены:")
    print(output_dir / "train.csv")
    print(output_dir / "eval.csv")
    print(output_dir / "test.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split fake/real news dataset and generate CSV files"
    )

    parser.add_argument("--input", required=True, help="Путь к исходному датасету")
    parser.add_argument("--output", default="input", help="Папка для результата")

    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--eval", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    main(args)
