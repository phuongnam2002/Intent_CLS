timestamp=`date "+%Y%0m%0d_%T"`
model_dir="bge-m3-v2"
data_dir="/home/namdp/intent_cls/data"
wandb_run_name="namdp_intent_cls_bge_M9"
s="123"
lr="1e-6"

CUDA_VISIBLE_DEVICES=0 python train.py \
        --model_dir $model_dir \
        --data_dir $data_dir\
        --model_type bge-m3 \
        --logging_steps 23 \
        --save_steps 23 \
        --wandb_run_name $wandb_run_name \
        --seed $s \
        --num_train_epochs 30 \
        --train_batch_size 245 \
        --eval_batch_size 32 \
        --learning_rate $lr \
        --early_stopping 50 \
        --pooling_type cls \
        --gradient_checkpointing \
        --tuning_metric accuracy_bm_m8_full \
        --do_train