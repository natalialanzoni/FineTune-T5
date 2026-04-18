# NLP HW4

Coursework for NLP HW4, covering two tasks:

- **Part 1** — Text classification with data augmentation (`release/part-1/`)
- **Part 2** — Natural language to SQL with a fine-tuned T5 model (`release/part-2/`)

## Layout

```
release/
  part-1/   # sentiment classification + augmentation (synonyms, keyboard typos)
  part-2/   # T5 fine-tuning for text-to-SQL
hw4_report_template/   # LaTeX report
```

Dataset files and trained checkpoints are intentionally excluded from version control. See each subdirectory's `README.md` for setup and run instructions.

## Part 2 quickstart

```bash
cd release/part-2
pip install -r requirements.txt

python train_t5.py \
  --finetune \
  --learning_rate 3e-4 \
  --scheduler_type linear \
  --num_warmup_epochs 1 \
  --max_n_epochs 15 \
  --patience_epochs 4 \
  --batch_size 16 \
  --test_batch_size 16 \
  --weight_decay 0.01 \
  --experiment_name label_smooth
```
