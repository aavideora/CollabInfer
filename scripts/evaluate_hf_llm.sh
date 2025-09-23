# sets necessary environment variables
source scripts/env.sh


# run models
for MODEL in Llama-3.1-8B-Instruct; do
    python3 task_eval/evaluate_qa.py \
        --data-file $DATA_FILE_PATH --out-file $OUT_DIR/$QA_OUTPUT_FILE \
        --model $MODEL --use-4bit --batch-size 1
done
